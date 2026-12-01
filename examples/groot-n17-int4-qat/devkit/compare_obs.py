"""compare_obs.py <bfrun out dir> <board_obs dir> [other out dir]: board actions on the 64 observations x seeds vs the
float model, active 16x7; split calibration/QAT observations (0-47) and held-out (48-63)."""
import sys
from pathlib import Path
import numpy as np
d = Path(sys.argv[2]); t = np.load(d / "teacher_obs.npy"); n = t.shape[0]; seeds = n // 64
obs = np.repeat(np.arange(64), seeds)
def load(o): return np.fromfile(Path(o) / "actions_multi.f32", dtype=np.float32).reshape(n, 40, 132)
def stats(a, sel):
    x, y = a[sel, :16, :7].reshape(sel.sum(), -1).astype(np.float64), t[sel, :16, :7].reshape(sel.sum(), -1).astype(np.float64)
    c = (x * y).sum(1) / np.linalg.norm(x, axis=1) / np.linalg.norm(y, axis=1); e = np.abs(a[sel, :16, :7] - t[sel, :16, :7])
    return c, e
for o in sys.argv[1:2] + sys.argv[3:]:
    a = load(o)
    for label, sel in (("all 64 obs", obs >= 0), ("obs 0-47", obs < 48), ("held-out 48-63", obs >= 48)):
        c, e = stats(a, sel)
        print(f"{Path(o).name:14s} {label:15s} cos mean {c.mean():.5f} min {c.min():.5f} | joints mae {e[..., :6].mean():.4f} (median sample {np.median(e[..., :6].mean((1, 2))):.4f}) max {e[..., :6].max():.3f} | gripper mae {e[..., 6].mean():.4f} max {e[..., 6].max():.3f}")
if len(sys.argv) > 3:
    a, b = load(sys.argv[1]), load(sys.argv[3])
    ja, jb = np.abs(a[:, :16, :6] - t[:, :16, :6]).mean((1, 2)), np.abs(b[:, :16, :6] - t[:, :16, :6]).mean((1, 2))
    po = [(ja[obs == k].mean(), jb[obs == k].mean()) for k in range(64)]
    print(f"per observation: first set better on {sum(x < y for x, y in po)} of 64; worst observations for the first set:",
          [(k, round(po[k][0], 4), round(po[k][1], 4)) for k in np.argsort([-x for x, _ in po])[:5]])
