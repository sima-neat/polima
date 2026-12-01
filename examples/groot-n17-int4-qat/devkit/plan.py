"""Write bfrun's plan and data files from a runner catalog and the delivered fixture.

  plan.py <catalog.json> <elf dir> <delivered data dir> <out dir>

Preprocessing is exactly the delivered BF16 Python runner's: NCHW [1,C,1,L] -> [1,L,C], tables per step."""
import json, sys
from pathlib import Path
import numpy as np

cat, elfdir, data, out = json.loads(Path(sys.argv[1]).read_text()), Path(sys.argv[2]).resolve(), Path(sys.argv[3]), Path(sys.argv[4])
out.mkdir(parents=True, exist_ok=True)
G = cat["graphs"]
order = ["vl_prep", "state_enc", "action_in", "action_out"] + [f"dit_{i:02d}_{i + 3:02d}_{k}" for i in range(0, 32, 4) for k in ("text", "image", "core")]
L = []
slot = lambda n, side, name: next(q["slot"] for q in G[n][side] if q["name"] == name)
for n in order:
    g = G[n]
    ins = [q["allocation_bytes"] for q in sorted(g["ifm"], key=lambda q: q["slot"])]
    outs = [q["allocation_bytes"] for q in sorted(g["ofm"], key=lambda q: q["slot"])]
    L.append(f"G {n} {elfdir / g['elf_name']} {len(ins)} {' '.join(map(str, ins))} {len(outs)} {' '.join(map(str, outs))}")
for i in range(8):
    p = f"dit_{4 * i:02d}_{4 * i + 3:02d}"
    L.append(f"core {i} " + " ".join(str(slot(p + "_core", "ifm", nm)) for nm in ("hidden", f"ada{i}", f"tk{i}", f"tv{i}", f"ik{i}", f"iv{i}")))
    L.append(f"text {i} {slot(p + '_text', 'ofm', f'tk{i}')} {slot(p + '_text', 'ofm', f'tv{i}')}")
    L.append(f"image {i} {slot(p + '_image', 'ofm', f'ik{i}')} {slot(p + '_image', 'ofm', f'iv{i}')}")
merged = [k for k in ("kv_a", "kv_b") if k in G and "--separate-kv" not in sys.argv]
for k, n in enumerate(merged):
    g = G[n]
    ins = [q["allocation_bytes"] for q in sorted(g["ifm"], key=lambda q: q["slot"])]
    outs = [q["allocation_bytes"] for q in sorted(g["ofm"], key=lambda q: q["slot"])]
    L.append(f"KVG {n} {elfdir / g['elf_name']} {len(ins)} {' '.join(map(str, ins))} {len(outs)} {' '.join(map(str, outs))}")
    for q in g["ofm"]:
        L.append(f"kvsrc {int(q['name'][2:])} {q['name'][:2]} {k} {q['slot']}")
L.append(f"action_in {slot('action_in', 'ifm', 'actions')} {slot('action_in', 'ifm', 'tau')}")
L.append(f"action_out {slot('action_out', 'ifm', 'hidden')} {slot('action_out', 'ifm', 'out')}")
assert G["state_enc"]["ofm"][0]["allocation_bytes"] == 3072 and G["action_in"]["ofm"][0]["allocation_bytes"] == 122880
(out / "plan.txt").write_text("\n".join(L) + "\n")

lc = lambda x: np.ascontiguousarray(x[:, :, 0, :].transpose(0, 2, 1), dtype=np.float32)
with np.load(data / "fixtures/chain.npz", allow_pickle=False) as z:
    lc(z["backbone_features"]).tofile(out / "features.f32")
    z["image_mask"].astype(np.uint8).reshape(-1).tofile(out / "mask.u8")
    np.ascontiguousarray(z["state"].reshape(-1), dtype=np.float32).tofile(out / "state.f32")
    lc(z["noise"]).tofile(out / "noise.f32")
    np.save(out / "expected_actions.npy", z["expected_actions"])
t = lambda n, s: np.load(data / f"tables/{n}_{s}.npy", allow_pickle=False)
np.concatenate([lc(t("tau", s)).reshape(-1) for s in range(4)]).astype(np.float32).tofile(out / "tau.f32")
np.concatenate([t("out", s).reshape(-1) for s in range(4)]).astype(np.float32).tofile(out / "out.f32")
np.concatenate([t("ada", s).reshape(-1) for s in range(4)]).astype(np.float32).tofile(out / "ada.f32")
print("plan + data written to", out)
