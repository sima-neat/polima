"""GPTQ for 1x1 convs on the accelerator's grid: symmetric, ONE scale per output channel, no groups."""
import torch
import groot_head as G
from groot_head import CTX


def row_scales(W, Hdiag, bits, clips=(1.0, 0.95, 0.9, 0.85, 0.8, 0.75, 0.7, 0.65, 0.6, 0.55, 0.5)):
    """Per-row scale with a clip search minimising the Hessian-diagonal-weighted rounding error."""
    qm = 2 ** (bits - 1) - 1
    amax = W.abs().amax(dim=1, keepdim=True).clamp_min(1e-12)
    best_s, best_e = None, None
    for c in clips:
        s = amax * c / qm
        e = (((torch.clamp(torch.round(W / s), -qm, qm) * s - W) ** 2) * Hdiag[None]).sum(dim=1, keepdim=True)
        if best_e is None:
            best_s, best_e = s, e
        else:
            m = e < best_e
            best_s, best_e = torch.where(m, s, best_s), torch.where(m, e, best_e)
    return best_s


@torch.no_grad()
def gptq(W, H, bits=4, percdamp=0.01, blocksize=128, clip_search=True):
    """W [out,in] float, H [in,in] float64 (X^T X). Returns the quantized weight (dequantized values)."""
    W = W.double().clone()
    H = H.clone()
    qm = 2 ** (bits - 1) - 1
    dead = torch.diag(H) == 0
    H[dead, dead] = 1
    W[:, dead] = 0
    s = row_scales(W, torch.diag(H), bits) if clip_search else W.abs().amax(dim=1, keepdim=True).clamp_min(1e-12) / qm
    H += torch.eye(H.shape[0], device=H.device, dtype=H.dtype) * percdamp * torch.mean(torch.diag(H))
    Hinv = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(H)), upper=True)
    Q = torch.zeros_like(W)
    n = W.shape[1]
    for i1 in range(0, n, blocksize):
        i2 = min(i1 + blocksize, n)
        W1, Err, Hi = W[:, i1:i2].clone(), torch.zeros_like(W[:, i1:i2]), Hinv[i1:i2, i1:i2]
        for i in range(i2 - i1):
            w = W1[:, i]
            q = torch.clamp(torch.round(w / s[:, 0]), -qm, qm) * s[:, 0]
            Q[:, i1 + i] = q
            err = (w - q) / Hi[i, i]
            W1[:, i:] -= err[:, None] * Hi[i, i:][None]
            Err[:, i] = err
        W[:, i2:] -= Err @ Hinv[i1:i2, i2:]
    return Q.float()


@torch.no_grad()
def collect_hessians(head, names, run_calib):
    dev = next(head.parameters()).device
    CTX.hess = {n: torch.zeros(dict(head.named_modules())[n].weight.shape[1], dict(head.named_modules())[n].weight.shape[1],
                               dtype=torch.float64, device=dev) for n in names}
    CTX.hess_n.clear()
    run_calib()
    H, CTX.hess = CTX.hess, None
    return H


@torch.no_grad()
def apply_gptq(head, names, run_calib, bits=4, sequential_groups=True, log=print):
    """Quantize `names` (conv module names). With sequential_groups, later DiT graphs see the already
    quantized earlier graphs when their Hessians are collected."""
    mods = dict(head.named_modules())
    groups = {}
    for n in names:
        groups.setdefault(n.split(".")[1] if n.startswith("dit.") else "x", []).append(n)
    order = sorted(groups, key=lambda g: (g == "x", int(g) if g != "x" else 0))
    if not sequential_groups:
        order = [None]
    for g in order:
        todo = names if g is None else groups[g]
        H = collect_hessians(head, todo, run_calib)
        for n in todo:
            W = mods[n].weight[:, :, 0, 0]
            Q = gptq(W, H[n], bits=bits)
            rtn = G.quant_weight(mods[n].weight, bits)[:, :, 0, 0]
            d = (W - Q).double(); dr = (W - rtn).double()
            e_g = float(((d @ H[n]) * d).sum()); e_r = float(((dr @ H[n]) * dr).sum())
            CTX.frozen_w[n] = Q[:, :, None, None].contiguous()
            log(f"  gptq {n:28s} output-err vs RTN: {e_g / max(e_r, 1e-30):.3f}")
        del H
        torch.cuda.empty_cache()
