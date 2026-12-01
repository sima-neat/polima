"""GPTQ to INT4 on the exact grid of a compiled shard.

  grid_gptq.py <graph index 0..7> <grid.npz from mixc --dump-grid> <out.npz> [roles, default f1,f2,q,k,v,o]

The static INT8 conv has per-output-channel weight step  s8 = (s_out / s_in) * 2^-shift.  An INT4 code can only
use a step s8 * 2^j.  For every conv: recover s8 from the float weights and the INT8 codes, choose j per row
(3, 4 or 5, by Hessian-weighted error), run GPTQ, save the codes (b<block>.<role>.q4, .j) and, for the accuracy
harness, the dequantized weights (<out>.pt).
"""
import sys, time
import numpy as np
import torch
from groot_head import CTX
import taps as C5
import gptq

g, grid_path, out_path = int(sys.argv[1]), sys.argv[2], sys.argv[3]
roles = (sys.argv[4] if len(sys.argv) > 4 else "f1,f2,q,k,v,o").split(",")
z = np.load(grid_path)
B = C5.Bench()
mods = dict(B.head.named_modules())
keys = sorted({k.rsplit(".", 1)[0] for k in z.files})
todo = {}
for key in keys:
    b, r = key.split(".")
    if r not in roles: continue
    todo[f"dit.{g}.blocks.{b[1:]}.{'ff' if r in ('f1', 'f2') else 'attn'}.{r}"] = key
CTX.reset(); CTX.mode = "quant"
H = gptq.collect_hessians(B.head, list(todo), lambda: B.run(B.CAL, 100, 4))
out, frozen = {}, {}
for name, key in todo.items():
    W = mods[name].weight[:, :, 0, 0].double()
    q8 = torch.from_numpy(z[key + ".q8"]).to(W.device).double()
    shift = torch.from_numpy(z[key + ".shift"]).to(W.device).double()
    assert q8.shape == W.shape, (name, q8.shape, W.shape)
    s8 = (W * q8).sum(1) / (q8 * q8).sum(1).clamp_min(1e-9)
    base = (s8 * 2 ** shift)
    med = base.median()
    spread = float(((base / med) - 1).abs().max())
    s8 = (med * 2 ** -shift)[:, None]                                   # exact grid: one base per conv
    fit8 = float(((torch.round(W / s8).clamp(-128, 127) - q8).abs() > 0.5).double().mean())
    Hd = torch.diag(H[name])
    best = None
    for j in (2, 3, 4, 5, 6):
        ok = (shift - j >= 0)[:, None]
        s = s8 * 2 ** j
        e = (((torch.clamp(torch.round(W / s), -7, 7) * s - W) ** 2) * Hd[None]).sum(1, keepdim=True)
        e = torch.where(ok, e, torch.full_like(e, float("inf")))
        if best is None: best = (e, torch.full_like(e, j))
        else:
            m = e < best[0]
            best = (torch.where(m, e, best[0]), torch.where(m, torch.full_like(e, j), best[1]))
    j = best[1]
    s4 = s8 * 2 ** j
    gptq.row_scales = lambda W_, Hd_, bits, _s=s4: _s.to(W_.dtype)
    t = time.time()
    Q = gptq.gptq(W.float(), H[name], bits=4).double()
    q4 = torch.round(Q / s4)
    assert float(q4.abs().max()) <= 7 and float((q4 * s4 - Q).abs().max()) < 1e-6 * float(s4.max())
    rtn = torch.clamp(torch.round(W / s4), -7, 7) * s4
    d, dr = W - Q, W - rtn
    e_g, e_r = float(((d @ H[name]) * d).sum()), float(((dr @ H[name]) * dr).sum())
    out[key + ".q4"] = q4.cpu().numpy().astype(np.int8)
    out[key + ".j"] = j[:, 0].cpu().numpy().astype(np.int32)
    frozen[name] = Q.float()[:, :, None, None].half().cpu()
    hist = {int(v): int((j == v).sum()) for v in j.unique()}
    print(f"{name:26s} grid spread {spread:.1e}, INT8 codes differing {fit8:.4f}, j {hist}, GPTQ/RTN output error {e_g / max(e_r, 1e-30):.3f}, {time.time() - t:.0f}s", flush=True)
np.savez(out_path, **out)
torch.save(frozen, out_path.replace(".npz", ".pt"))
print("GRID_GPTQ_DONE", out_path)
