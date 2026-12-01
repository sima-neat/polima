"""free_gptq.py <out dir>: INT4 GPTQ of every DiT conv on a free grid (symmetric, one step per output channel).

These codes are the QAT start point for the dynamic convs (o and FF2 in R7 graphs; q, k, v, o and FF2 in R6
graphs), whose INT4 step is free to choose. Hessians are collected graph by graph on the calibration
observations with float activations and INT8 weights elsewhere; later graphs see the already-quantized earlier ones.
Writes <out>/dit_XX_YY.npz with b<block>.<role>.q4 (int8 codes in -7..7) and .s4 (float32 step per row).
"""
import collections
import sys
from pathlib import Path

import numpy as np

import gptq
import taps as C5
from groot_head import CTX

out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
B = C5.Bench()
names = [n for n in B.head.conv_names(("f1", "f2", "q", "k", "v", "o")) if n.startswith("dit.")]
CTX.frozen_w = {}; CTX.wgt = {}; CTX.wgt_default = {"bits": 8}
CTX.mode = "quant"; CTX.act = {}; CTX.act_default = None
gptq.apply_gptq(B.head, names, lambda: B.run(B.CAL, 100, 4), bits=4, log=lambda *a: None)

per, worst = collections.defaultdict(dict), 0.0
for k, v in CTX.frozen_w.items():
    p = k.split(".")                     # dit.<g>.blocks.<b>.<ff|attn>.<role>
    g, b, r = int(p[1]), int(p[3]), p[5]
    Q = v.detach().float().cpu().numpy()[:, :, 0, 0].astype(np.float64)
    s4 = np.maximum(np.abs(Q).max(1), 1e-30) / 7.0
    q4 = np.rint(Q / s4[:, None])
    worst = max(worst, float(np.abs(q4 * s4[:, None] - Q).max() / s4.max()))
    per[g][f"b{b}.{r}.q4"] = np.clip(q4, -7, 7).astype(np.int8)
    per[g][f"b{b}.{r}.s4"] = s4.astype(np.float32)
for g, d in per.items():
    np.savez(out / f"dit_{4 * g:02d}_{4 * g + 3:02d}.npz", **d)
print("FREE_GPTQ_DONE groups", sorted(per), "convs", sum(len(d) // 2 for d in per.values()),
      "worst |q4*s4-Q|/s4", round(worst, 4))
