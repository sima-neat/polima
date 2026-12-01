"""compare_fixture.py <bfrun out dir> <board32 dir>: board actions for the 32 seeded inputs vs the float model, active 16x7."""
import sys
from pathlib import Path
import numpy as np
o, d = Path(sys.argv[1]), Path(sys.argv[2])
t = np.load(d / "teacher.npy"); n = t.shape[0]
b = np.fromfile(o / "actions_multi.f32", dtype=np.float32).reshape(n, 40, 132)
def score(a, r):
    x, y = a[:, :16, :7].reshape(n, -1).astype(np.float64), r[:, :16, :7].reshape(n, -1).astype(np.float64)
    cos = (x * y).sum(1) / np.linalg.norm(x, axis=1) / np.linalg.norm(y, axis=1); e = np.abs(a[:, :16, :7] - r[:, :16, :7])
    return f"cos mean {cos.mean():.5f} min {cos.min():.5f} | mae {e.mean():.4f} | joints mae {e[..., :6].mean():.4f} max {e[..., :6].max():.3f} | gripper mae {e[..., 6].mean():.4f} max {e[..., 6].max():.3f}"
print(f"{o.name:14s} board vs float model ({n} seeds): {score(b, t)}")
if (d / "w8bf16.npy").exists():
    print(f"{'':14s} (harness W8+BF16 emulation vs float: {score(np.load(d / 'w8bf16.npy'), t)})")
