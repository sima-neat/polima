"""compare_request.py <bfrun out dir> <plan dir> [python-runner out dir]: the fixture request vs its FP32 expectation, timing
summary, and (optionally) identity with the delivered Python runner."""
import json, sys
from pathlib import Path
import numpy as np
o, p = Path(sys.argv[1]), Path(sys.argv[2])
a = np.fromfile(o / "actions_last.f32", dtype=np.float32).reshape(1, 40, 132)
e = np.load(p / "expected_actions.npy").astype(np.float32)
def m(x, y):
    x, y = x.astype(np.float64).ravel(), y.astype(np.float64).ravel()
    return dict(cos=round(float(x @ y / np.linalg.norm(x) / np.linalg.norm(y)), 6), mae=round(float(np.abs(x - y).mean()), 5), max=round(float(np.abs(x - y).max()), 4))
print("vs FP32 expected, active 16x7:", m(a[:, :16, :7], e[:, :16, :7]), "| full 40x132:", m(a, e))
if len(sys.argv) > 3:
    py = np.load(Path(sys.argv[3]) / "actions_all.npy")[-1].reshape(1, 40, 132)
    print("identical to the Python runner's actions:", bool(np.array_equal(a, py)), "max diff", float(np.abs(a - py).max()))
j = json.loads((o / "bfrun.json").read_text()); names = j["names"]; w = j["warm"]
req = j["requests"][w:]
full = sorted((r["t_ns"][-1] - r["t_ns"][0]) / 1e6 for r in req)
tile = np.mean([sum(x[1] for x in r["jobs"]) for r in req]) / 1000
vl = np.median([(r["t_ns"][1] - r["t_ns"][0]) / 1e6 for r in req])
import collections
agg = collections.defaultdict(float)
for r in req:
    for g, hw, span in r["jobs"]:
        agg[names[g].replace(names[g][:10], "dit_") if names[g].startswith("dit_") else names[g]] += hw / 1000 / len(req)
print(f"full p50 {full[len(full)//2]:.3f} ms (min {full[0]:.3f}, max {full[-1]:.3f}), tile {tile:.3f} ms, host+gaps {full[len(full)//2]-tile:.3f} ms, "
      f"window {j['window']} max outstanding {j['max_outstanding']}, first step incl. VL/KV/state {vl:.3f} ms")
h = np.median([[r["host_ns"][0] - r["t_ns"][0]] + [r["t_ns"][k + 1] - r["host_ns"][k + 1] for k in range(4)] for r in req], axis=0) / 1e6
print("host: VL pack %.3f ms; per step after drain (velocity read + Euler + next pack): %s ms" % (h[0], [round(x, 3) for x in h[1:]]))
print("tile per job type (ms per request):", {k: round(v, 3) for k, v in agg.items()})
