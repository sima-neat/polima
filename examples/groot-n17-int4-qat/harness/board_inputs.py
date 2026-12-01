"""Seeded inputs for the board accuracy run and their reference actions (fixture observation).

  board_inputs.py <out dir> [n=32]
Writes multi.f32 (n x [132 state | 40x132 noise], FP32, board layout), teacher.npy (float model actions [n,40,132])
and w8bf16.npy (harness emulation of the delivered W8 + BF16 build). Same seeds as eval_real/eval_vl (base 777)."""
import sys
from pathlib import Path
import numpy as np, torch
import groot_head as G
from groot_head import CTX
import taps as C5
import real

out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True); n = int(sys.argv[2]) if len(sys.argv) > 2 else 32
head = G.Head(verbose=False).to(C5.dev)
fx = torch.from_numpy(np.load(f"{G.PKG}/sima_onnx/fixtures/vl_prep.npz")["expected.features"]).float().to(C5.dev)
st, nz = G.make_inputs(1, n, base_seed=777)
rows = [np.concatenate([st[i, :, 0, 0].numpy().astype(np.float32), nz[i, :, 0, :].numpy().T.astype(np.float32).reshape(-1)]) for i in range(n)]
np.concatenate(rows).tofile(out / "multi.f32")
run = lambda: torch.cat([head(fx.expand(8, -1, -1, -1), st[i:i + 8].to(C5.dev), nz[i:i + 8].to(C5.dev)) for i in range(0, n, 8)])
with torch.no_grad():
    CTX.reset(); np.save(out / "teacher.npy", run().cpu().numpy())
    CTX.frozen_w = {}; CTX.wgt = {}; CTX.wgt_default = {"bits": 8}; real.bf16_everywhere(); np.save(out / "w8bf16.npy", run().cpu().numpy())
print("BOARD_INPUTS_DONE", n)
