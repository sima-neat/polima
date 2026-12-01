"""Quantize one graph with per-node precision (ModelSDK front end, through PoLiMa's tensor compile driver).

  mixq.py <recipe> <graph.onnx> <cal.npz> <build dir> <reference .sima.json | none>

The reference JSON (an all-INT8 quantization of the same graph, see compile/reference.sh) only supplies the node
names; they are assigned before quantization and do not depend on precision. BF16 is the default precision;
the recipes force these nodes to static INT8 (every other weight layer stays a dynamic conv: BF16 in and out,
INT8 MAC with a per-token 8-bit input):
  int8   everything INT8 (no overrides): makes the reference JSON (pass "none" as reference)
  R0     nothing static: every weight layer dynamic (VL-prep and K/V producers; no reference needed)
  R6     FF1 and the GELU chain static; q, k, v, o, FF2 dynamic (DiT shard 0)
  R7     q, k, v, FF1 and the GELU chain static; o and FF2 (the convs that write into the residual) dynamic
Environment: MIXQ_SMOOTH=1 front-end equalization (with_smooth_quant), MIXQ_CALIB=<method> (default mse).
"""
import json, os, re, sys
from pathlib import Path

recipe, onnx_path, cal, out, ref = sys.argv[1:6]
layers = [] if ref == "none" else json.loads(Path(ref).read_text())["modelTopology"]["model_config"]["config"]["layers"]
names = [l["name"] for l in layers if l["name"].startswith("MLA_0/")]
src = {l["name"]: l["config"].get("Source names", []) for l in layers}
kind = lambda n: re.sub(r"_\d+$", "", n.split("/")[-1])
gelu, inside = set(), False
for n in names:
    if any("/ff/f1/Conv" in x for x in src[n]): inside = True; continue
    if any("/ff/f2/Conv" in x for x in src[n]): inside = False; continue
    if inside: gelu.add(n)
assert len(gelu) in (0, 32), len(gelu)   # 0 for graphs without a feed-forward (K/V producers, VL-prep)
if recipe not in ("int8", "R0", "R6", "R7"):
    raise SystemExit(f"unknown recipe {recipe}")
if recipe in ("R6", "R7") and not names:
    raise SystemExit(f"recipe {recipe} needs the reference .sima.json of this graph (compile/reference.sh)")
has = lambda n, *convs: any(f"/{c}/Conv" in x for x in src[n] for c in convs)
int8 = []
if recipe == "R6":
    int8 = [n for n in names if (kind(n) == "conv2d_add" and has(n, "ff/f1")) or n in gelu]
if recipe == "R7":
    int8 = [n for n in names if (kind(n) == "conv2d_add" and not has(n, "attn/o", "ff/f2")) or n in gelu]
print(f"[mixq] recipe {recipe}: {len(int8)} of {len(names)} MLA nodes forced to INT8", flush=True)

from afe.core.configs import QuantizationPrecision
import afe.apis.loaded_net as ln
custom = {n: {"quantization_precision": QuantizationPrecision.INT_8} for n in int8}
ACT = "int8" if recipe == "int8" else "bf16"
_load = ln.load_model


def load_model(*a, **kw):
    net = _load(*a, **kw)
    q = net.quantize

    def quantize(*qa, **qkw):
        if custom:
            qkw["quantization_config"] = qkw["quantization_config"].with_custom_quantization_configs(custom)
        if os.environ.get("MIXQ_SMOOTH"):
            qkw["quantization_config"] = qkw["quantization_config"].with_smooth_quant(os.environ["MIXQ_SMOOTH"] == "1")
            print(f"[mixq] with_smooth_quant({os.environ['MIXQ_SMOOTH'] == '1'})", flush=True)
        return q(*qa, **qkw)
    net.quantize = quantize
    return net


ln.load_model = load_model
from polima.compile import tensor
rc = tensor.main(["--model-path", onnx_path, "--build-dir", out, "--model-layout", "NCHW",
                  "--activation-precision", ACT, "--weight-precision", "int8",
                  "--calibration-npz", cal, "--no-compile", "--calib-method", os.environ.get("MIXQ_CALIB", "mse")])
stem = Path(onnx_path).stem
ty = {1: "int8", 2: "uint8", 3: "int16", 5: "int32", 6: "float32", 13: "bfloat16"}


def scalars(v):
    if isinstance(v, list):
        for x in v: yield from scalars(x)
    elif isinstance(v, dict):
        if v.get("__decode_key__") == "TensorType": yield v["scalar"]["value"]
        else:
            for x in v.values(): yield from scalars(x)


got = json.loads((Path(out) / stem / (stem + ".sima.json")).read_text())["modelTopology"]["model_config"]["config"]["layers"]
print("[mixq] nodes after quantization:")
for l in got:
    t = sorted({ty.get(x, x) for x in scalars(l["config"].get("_output_types", []))})
    print("   ", l["name"], t)
raise SystemExit(rc)
