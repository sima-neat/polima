"""Catalog for the BF16 persistent runner from a set of compiled graphs.

  make_catalog.py <elf root> <delivered catalog.json> <out catalog.json>

<elf root> holds <relpath>.elf plus <relpath>.contract.json (and .output_map.json for multi-output graphs) for
every graph that is not taken from the delivered package; graphs absent there are copied from the delivered
catalog unchanged (their ELF must sit at the same relative path under <elf root>)."""
import hashlib, json, math, re, subprocess, sys
from pathlib import Path

root, dcat, out = Path(sys.argv[1]), json.loads(Path(sys.argv[2]).read_text()), Path(sys.argv[3])
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
G = ["vl_prep", "state_enc", "action_in", "action_out"] + [f"dit_{i:02d}_{i + 3:02d}_{k}" for i in range(0, 32, 4) for k in ("text", "image", "core")]


def logical(n):
    if n in ("kv_a", "kv_b"):
        return ["features"], None
    sup = {"vl_prep": (["backbone_features"], ["features"]), "state_enc": (["state"], ["state_features"]),
           "action_in": (["actions", "tau"], ["tokens"]), "action_out": (["hidden", "out"], ["velocity"])}
    if n in sup:
        return sup[n]
    i = int(n[4:6]) // 4
    if n.endswith("_core"):
        return ["hidden", f"ada{i}", f"tk{i}", f"tv{i}", f"ik{i}", f"iv{i}"], ["result"]
    p = "t" if n.endswith("_text") else "i"
    return ["features"], {f"/blocks.{0 if p == 't' else 2}/attn/{x}/Conv_output_0": f"{p}{x}{i}" for x in "kv"}


graphs = {}
for extra in ("kv_a", "kv_b"):
    if (root / f"kv_elf/{extra}.elf").exists():
        G.append(extra)
for n in G:
    kind = "core" if n.endswith("_core") else "kv" if n.endswith(("_text", "_image")) or n in ("kv_a", "kv_b") else "support"
    rel = f"{'support_elf' if kind == 'support' else 'kv_elf'}/{n}.elf"
    elf = root / rel
    cfile = elf.with_suffix(".contract.json")
    if not cfile.exists():
        e = dict(dcat["graphs"][n]); assert e["elf_name"] == rel, (n, e["elf_name"])
        assert sha(elf) == e["elf_sha256"], (n, "delivered ELF hash differs")
        graphs[n] = e; continue
    c = json.loads(cfile.read_text())
    li, lo = logical(n)
    if isinstance(lo, dict) or lo is None:
        omap = json.loads(elf.with_suffix(".output_map.json").read_text())
        lo = [omap[x["name"]] if lo is None else lo[omap[x["name"]]] for x in c["outputs"]]
    rows = [s.split() for s in subprocess.check_output(["readelf", "-sW", str(elf)], text=True).splitlines() if re.search(r"\s[io]fm\..+$", s)]
    e = dict(elf_name=rel, elf_sha256=sha(elf), contract_sha=sha(cfile))
    for pr, dr, names in (("ifm", "inputs", li), ("ofm", "outputs", lo)):
        rs = sorted([r for r in rows if r[-1].startswith(pr + ".")], key=lambda x: int(x[-2]))
        assert len(rs) == len(c[dr]) == len(names), (n, pr, len(rs), len(c[dr]), names)
        ps = []
        for i, (r, a, nm) in enumerate(zip(rs, c[dr], names)):
            el, cap, sh = a["elements"], int(r[2], 0), a["shape"]
            assert a["binding"] == ("input_" if pr == "ifm" else "output_") + str(i) + "/" + a["name"] and r[-1] == pr + ".persistent." + a["binding"] + ".b0", (n, r[-1], a)
            assert a["layout"] == "HWC" and a["dtype"] == "bfloat16" and math.prod(sh) == el and cap == ((2 * el + 15) // 16) * 16, (n, a, cap)
            ps.append(dict(slot=i, name=nm, byte_offset=0, allocation_bytes=cap, storage_shape=sh, logical_elements=el, section=r[-1],
                           section_index=int(r[-2]), dtype="bfloat16", layout="HWC", padding="none" if cap == 2 * el else "trailing-only"))
        e[pr] = ps
    graphs[n] = e
    print(f"{n:18s} new  in {[(q['name'], q['storage_shape']) for q in e['ifm']]} out {[(q['name'], q['storage_shape']) for q in e['ofm']]}")
out.write_text(json.dumps(dict(format="xarm6.bf16.persistent.v1", release_sha=dcat["release_sha"], assembly_rechecked_sha=dcat["assembly_rechecked_sha"], graphs=graphs), indent=2) + "\n")
print("catalog", sha(out), "graphs", len(graphs))
