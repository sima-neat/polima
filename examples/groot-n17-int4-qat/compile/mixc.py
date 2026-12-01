"""Compile a quantized graph (from mixq.py) to an ELF, with overlays applied inside the back end
(hook: mlc.compiler.model_graph.l1_based.convert_model_graph_to_list; see overlays.py).

  mixc.py <quantized dir> <name> <output dir> [options]

--dump-grid NPZ           write the INT8 codes, shifts and bias of every static conv to NPZ, then stop (no ELF)
--gelu-table              replace each INT8 GELU op chain by one 256-entry table ...
--gelu-ideal              ... holding the exact function (needs SHARD_ONNX = the graph's ONNX, set by graphs.sh)
--int4 NPZ --roles R      static convs of roles R (default f1,f2,q,k,v,o): INT4 codes b<b>.<r>.q4 / .j on the dumped grid
--dyn-int4 NPZ|rtn --dyn-roles R   dynamic convs of roles R: INT4 codes q4 + per-row step s4 (or round-to-nearest)
--int8-static NPZ --roles R / --int8-dyn NPZ --dyn-roles R   the same with INT8 codes (INT8-weight variant)
--eval NPZ --export NPZ [--eval-n N] [--export-only]   run the final graph on eval samples and export its parameters
"""
import json, os, re, sys, traceback
from pathlib import Path
import numpy as np

qdir, name, out = sys.argv[1:4]
flags = sys.argv[4:]
def opt(flag):
    return flags[flags.index(flag) + 1] if flag in flags else None


GELU = "--gelu-table" in flags
GRID = opt("--dump-grid")            # path of an npz to write (INT8 codes, shifts, bias per conv), then stop
INT4 = opt("--int4")                 # npz with INT4 codes per conv (b<block>.<role>.q4 / .j)
IDEAL = (os.environ.get("SHARD_ONNX") if "--gelu-ideal" in flags else None)          # path of the shard ONNX: build the GELU table from the exact function
DYN4 = opt("--dyn-int4")              # "rtn" or an npz with q4/s4 per conv: dynamic convs to INT4 (ungrouped)
EVAL = opt("--eval")                 # eval npz (make_cal.py); the final graph is run on its first samples ...
EXPORT = opt("--export")             # ... and parameters + reference outputs are written here
ROLES4 = set((opt("--roles") or "f1,f2,q,k,v,o").split(","))
qjson = Path(qdir) / (name + ".sima.json")
layers = json.loads(qjson.read_text())["modelTopology"]["model_config"]["config"]["layers"]
role = {}
for l in layers:
    for s in l["config"].get("Source names", []):
        m = re.search(r"/blocks\.(\d+)/(ff/f1|ff/f2|attn/q|attn/k|attn/v|attn/o)/Conv$", s)
        if m: role[l["name"]] = (int(m[1]), m[2].split("/")[1])
print("[mixc] conv roles:", {k: v for k, v in role.items()}, flush=True)

from mlc.compiler.model_graph import l1_based as lb
log = open(Path(out).parent / "overlay.log", "a")


def say(*a):
    print(*a, file=log, flush=True); print("[mixc]", *a, flush=True)


native = lb.convert_model_graph_to_list
state = {"done": False}


def hook(model, *a, **kw):
    if state["done"]:
        return native(model, *a, **kw)
    state["done"] = True
    todo, vs = list(model.outputs), {}
    while todo:
        v = todo.pop()
        if v.name in vs: continue
        vs[v.name] = v; todo.extend(v.inputs)
    say("graph has", len(vs), "vertices")
    import collections
    say("vertex types/dtypes:", dict(collections.Counter((type(v.operator).__name__, str(v.tensor_shape.dtype)) for v in vs.values())))
    import overlays
    if GRID:
        overlays.dump_grid(vs, role, GRID, say)
        raise SystemExit(0)
    if GELU:
        ideal = None
        if IDEAL:
            import onnx
            from onnx import numpy_helper
            m = onnx.load(IDEAL)
            wts = {i.name: numpy_helper.to_array(i)[:, :, 0, 0] for i in m.graph.initializer if i.name.endswith("ff.f2.weight")}
            oq = {l["name"]: (float(l["config"]["scale"]), float(l["config"]["zero_point"])) for l in layers if l["name"] in role}
            ideal = (oq, wts)
        overlays.gelu_table(vs, role, say, ideal)
    if INT4:
        overlays.int4(vs, role, INT4, ROLES4, say)
    if opt("--int8-static") or opt("--int8-dyn"):
        if opt("--int8-static"):
            overlays.int8_codes(vs, role, opt("--int8-static"), set((opt("--roles") or "f1,q,k,v").split(",")), set(), say)
        if opt("--int8-dyn"):
            overlays.int8_codes(vs, role, opt("--int8-dyn"), set(), set((opt("--dyn-roles") or "o,f2").split(",")), say)
    if DYN4:
        overlays.dyn_int4(vs, role, set((opt("--dyn-roles") or "f1,f2,q,k,v,o").split(",")), say, None if DYN4 == "rtn" else DYN4)
    if EVAL and EXPORT:
        overlays.export_now(model, role, EVAL, EXPORT, int(opt("--eval-n") or 2), say)
        if "--export-only" in flags:
            raise SystemExit(0)
    return native(model, *a, **kw)


def guarded(*a, **kw):
    try:
        return hook(*a, **kw)
    except SystemExit:
        raise
    except BaseException:
        say("ERROR", traceback.format_exc()); raise


lb.convert_model_graph_to_list = guarded
from afe.apis.error_handling_variables import enable_verbose_error_messages
enable_verbose_error_messages()
from polima.compile import tensor as t
sys.exit(t.persistent_main(["--source", qdir, "--name", name, "--output", out, "--onnx-outputs", *os.environ.get("ONNX_OUT", "output").split(",")]))
