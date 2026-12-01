"""Calibration (and a held-out check set) for the 8 DiT core graphs, from the real observations.

  make_cal.py <out dir> [n_obs=16] [weights.pt]

For every graph g and every denoising step: the graph inputs as the float teacher sees them (or with the
frozen weights given): hidden at graph entry, the AdaLN table slice, and the headed cross-attention K/V.
Writes <out>/dit_XX_YY_core.cal.npz with arrays shaped (N, 1, *input_shape) and <out>/..._core.eval.npz
(held-out observations, with the float graph output as 'output' for later comparison).
Also writes <out>/vl_prep.cal.npz from the package's VL-prep fixture (the only VL-prep input the package holds).
"""
import os, sys
import numpy as np
import torch
import groot_head as G
from groot_head import CTX
import taps as C5

out = sys.argv[1]; n_obs = int(sys.argv[2]) if len(sys.argv) > 2 else 16
os.makedirs(out, exist_ok=True)
B = C5.Bench()
if len(sys.argv) > 3:
    CTX.frozen_w = {k: v.float().to(C5.dev) for k, v in torch.load(sys.argv[3]).items()}
head = B.head
width = 2 * head.C


def collect(idx, base_seed, seeds):
    names = ["hidden0"] + [f"g{g}.b3.res2" for g in range(8)] + [f"g{g}.b{b}.{t}" for g in range(8) for b in (0, 2) for t in ("k", "v")]
    CTX.capture = {n: [] for n in names}
    CTX.mode = "float" if not CTX.frozen_w else "quant"
    B.run(idx, base_seed, seeds)
    cap, CTX.capture = CTX.capture, None
    # each tap fires once per step per batch: regroup as [step][batch] -> [N*steps]
    nb = (len(idx) * seeds + B.BS - 1) // B.BS
    res = {}
    for n, lst in cap.items():
        assert len(lst) == nb * G.STEPS, (n, len(lst))
        res[n] = torch.cat(lst).numpy()           # order: batch0 step0..3, batch1 step0..3, ...
    steps = np.concatenate([np.repeat(np.arange(G.STEPS), lst_b) for lst_b in
                            [[cap["hidden0"][i].shape[0] for i in range(b * G.STEPS, (b + 1) * G.STEPS)] for b in range(nb)]])
    return res, steps


def write(tag, idx, base_seed, seeds):
    res, steps = collect(idx, base_seed, seeds)
    for g in range(8):
        name = f"dit_{4 * g:02d}_{4 * g + 3:02d}"
        hid = res["hidden0"] if g == 0 else res[f"g{g - 1}.b3.res2"]
        ada = np.stack([getattr(head, f"ada_{k}")[0, 4 * g * width:(4 * g + 4) * width].cpu().numpy() for k in steps])
        d = {"hidden": hid[:, None], f"ada_{4 * g:02d}_{4 * g + 3:02d}": ada[:, None]}
        for b in (0, 2):
            for t in ("k", "v"):
                d[f"/blocks.{b}/attn/{t}/Conv_output_0"] = res[f"g{g}.b{b}.{t}"][:, None]
        if tag == "eval":
            d["output"] = res[f"g{g}.b3.res2"][:, None]
        np.savez(f"{out}/{name}_core.{tag}.npz", **{k: v.astype(np.float32) for k, v in d.items()})
        if g == 1:
            print(tag, name, {k: v.shape for k, v in d.items()}, flush=True)


fx = np.load(f"{G.PKG}/sima_onnx/fixtures/vl_prep.npz")
np.savez(f"{out}/vl_prep.cal.npz", backbone_features=fx["backbone_features"].astype(np.float32)[None])
write("cal", B.CAL[::max(1, len(B.CAL) // n_obs)][:n_obs], 100, 1)
write("eval", B.EVA[:4], 5000, 1)
print("MAKE_CAL_DONE", out)
