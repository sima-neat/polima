"""board_obs.py <out dir> [seeds=4]: inputs for a board run on the 64 real observations (post-VL features injected,
VL-prep skipped) plus float-model reference actions.
Writes feats_raw.f32 (64 x 144 x 2048, token-major as the VL output buffer; devkit/run.sh divides it by the ELF set's
SmoothQuant factors), multi_obs.f32 (n x [obs, 132 state, 40x132 noise]) and teacher_obs.npy."""
import sys
from pathlib import Path
import numpy as np, torch
import groot_head as G
from groot_head import CTX
import taps as C5
out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True); seeds = int(sys.argv[2]) if len(sys.argv) > 2 else 4
head = G.Head(verbose=False).to(C5.dev); obs = G.load_observations()                     # [64, 2048, 1, 144]
F = obs[:, :, 0, :].permute(0, 2, 1).contiguous().numpy().astype(np.float32)               # [64, 144, 2048]
F.tofile(out / "feats_raw.f32")
st, nz = G.make_inputs(64, seeds, base_seed=4242)
rows = [np.concatenate([[np.float32(i // seeds)], st[i, :, 0, 0].numpy().astype(np.float32), nz[i, :, 0, :].numpy().T.astype(np.float32).reshape(-1)]) for i in range(64 * seeds)]
np.concatenate(rows).astype(np.float32).tofile(out / "multi_obs.f32")
CTX.reset()
with torch.no_grad():
    f = obs.repeat_interleave(seeds, dim=0)
    t = torch.cat([head(f[i:i + 16].to(C5.dev), st[i:i + 16].to(C5.dev), nz[i:i + 16].to(C5.dev)) for i in range(0, len(f), 16)])
np.save(out / "teacher_obs.npy", t.cpu().numpy()); print("BOARD_OBS_DONE", 64 * seeds)
