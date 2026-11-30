"""Replay a real build inside the torch harness.

`load(g, export.npz)` reads what mixc.py --export wrote for DiT graph g: per conv the integer weight codes
(INT8 or INT4), bias, per-channel shifts, zero points, the BF16<->INT8 cast constants around it, and the GELU
table. The weight layers then run in exact integer arithmetic (float64 on the GPU); everything else is float32
rounded to BF16 at every tap. Integer formulas are not assumed: they are fitted against the codes the back end's
own reference produced for a real input (stored in the export) and must reproduce them.
"""
import numpy as np
import torch
import torch.nn.functional as F
import groot_head as G
from groot_head import CTX, tap

REAL, TABLE, KV = {}, {}, {}
dev = "cuda"


def _conv_codes(P, q, uzi=None, uzo=None):
    """q: codes [N, Cin, 1, L] (double). Returns output codes."""
    uzi = P["uzi"] if uzi is None else uzi
    uzo = P["uzo"] if uzo is None else uzo
    acc = F.conv2d(q - uzi * P["zi"], P["w"][:, :, None, None]) + P["bias"][None, :, None, None]
    y = torch.round(acc / P["pow"][None, :, None, None]) + uzo * P["zo"]
    return torch.clamp(y, -P["omax"] - 1, P["omax"])


def _dyn_conv(P, x):
    xd = x.double()
    m = xd.abs().amax(dim=(1, 2), keepdim=True) if P["mode"] == "token" else xd.abs().amax(dim=(1, 2, 3), keepdim=True)
    s = (m / P["qm"]).clamp_min(1e-30)
    q = torch.clamp(torch.round(xd / s), -128, 127)
    acc = F.conv2d(q, P["w"][:, :, None, None])
    return acc * s * P["sc"][None, :, None, None] + P["bias"][None, :, None, None]


def _codes_in(P, x):
    sc, zp = P["in_cast"]
    return torch.clamp(torch.round(x.double() * sc + zp), -128, 127)


def _dequant(P, y):
    sc, zp = P["out_cast"][:2]
    return ((y - zp) / sc).float()


def load(g, path, verbose=True):
    z = np.load(path)
    keys = sorted({k.rsplit(".", 1)[0] for k in z.files if k.endswith(".w")})
    worst = 1.0
    for key in keys:
        b, r = key.split("."); b = int(b[1:])
        name = f"dit.{g}.blocks.{b}.{'ff' if r in ('f1', 'f2') else 'attn'}.{r}"
        t = lambda a: torch.from_numpy(np.asarray(a)).double().to(dev)
        if key + ".dyn" in z.files:          # dynamic conv: BF16 in/out, input scale taken at run time
            P = dict(dyn=True, role=r, w=t(z[key + ".w"]), sc=t(z[key + ".sc"]), bias=t(z[key + ".fbias"]))
            xf = t(z[key + ".xf"]).T[None, :, None, :]; yf = t(z[key + ".yf"]).T[None, :, None, :]
            fits = {}
            for mode in ("tensor", "token"):
                for qm in (127.0, 128.0):
                    P["mode"], P["qm"] = mode, qm
                    fits[(mode, qm)] = float((_dyn_conv(P, xf) - yf).norm() / yf.norm())
            (P["mode"], P["qm"]), m = min(fits.items(), key=lambda kv: kv[1])
            if verbose: print(f"  {name:26s} dynamic conv: input scale per {P['mode']} (absmax/{P['qm']:.0f}) reproduces the reference output to rel {m:.2e}; others {fits}", flush=True)
            worst = min(worst, 1.0 - m)
            REAL[name] = P
            continue
        P = dict(w=t(z[key + ".w"]), bias=t(z[key + ".bias"]), pow=2.0 ** t(z[key + ".shift"]),
                 zi=float(z[key + ".zp"][0]), zo=float(z[key + ".zp"][1]), role=r,
                 omax=float(2 ** (int(z[key + ".obits"][0]) - 1) - 1) if key + ".obits" in z.files else 127.0,
                 in_cast=[float(v) for v in z[key + ".in_cast"]] if key + ".in_cast" in z.files else None,
                 out_cast=[float(v) for v in z[key + ".out_cast"]] if key + ".out_cast" in z.files else None)
        x = t(z[key + ".x"]).T[None, :, None, :]                    # [1, Cin, 1, T]
        y = t(z[key + ".y"]).T[None, :, None, :]
        fits = {(a, c): float((_conv_codes(P, x, a, c) == y).double().mean()) for a in (0, 1) for c in (0, 1)}
        (P["uzi"], P["uzo"]), m = max(fits.items(), key=lambda kv: kv[1])
        msg = f"{name:26s} int{'4' if float(P['w'].abs().max()) <= 8 else '8'} conv formula (zi used {P['uzi']}, zo used {P['uzo']}) reproduces {m:.6f} of the reference codes"
        if P["in_cast"] is not None:
            xi = torch.from_numpy(z[key + ".in_x"]).to(dev).T[None, :, None, :]
            mi = float((_codes_in(P, xi) == x).double().mean()); msg += f"; input cast {mi:.6f}"; m = min(m, mi)
        if P["out_cast"] is not None:
            yo = torch.from_numpy(z[key + ".out_y"]).to(dev).T[None, :, None, :]
            d = _dequant(P, y)
            mo = float(((d - yo).abs() <= 0.01 * yo.abs() + 1e-6).double().mean()); msg += f"; output cast {mo:.6f}"; m = min(m, mo)
        worst = min(worst, m)
        if verbose: print("  " + msg, flush=True)
        REAL[name] = P
    for b in range(G.BLOCKS_PER_GRAPH):
        if f"b{b}.gelu" in z.files:
            TABLE[(g, b)] = torch.from_numpy(z[f"b{b}.gelu"].astype(np.float64)).to(dev)
    return worst


_qconv, _ff, _att = G.QConv.forward, G.FeedForward.forward, G.Attention.forward


def qconv_forward(self, x):
    P = REAL.get(self.name)
    if P is not None and P.get("dyn"):
        return _dyn_conv(P, x).float()
    if P is None or P["role"] in ("f1", "f2"):
        return _qconv(self, x)
    return _dequant(P, _conv_codes(P, _codes_in(P, x)))


def ff_forward(self, x, p):
    P1 = REAL.get(self.f1.name)
    if P1 is None or P1.get("dyn"):
        return _ff(self, x, p)
    g, b = int(p.split(".")[0][1:]), int(p.split(".")[1][1:])
    P2 = REAL[self.f2.name]
    c1 = _conv_codes(P1, _codes_in(P1, x))
    c2 = TABLE[(g, b)][(c1 + 128).long()]
    return tap(p + "f2", _dequant(P2, _conv_codes(P2, c2)))


def att_forward(self, h, context, p):
    q = tap(p + "q", self.heads(self.q(h)) * self.scale)
    if p in KV:
        k, v = KV[p]
    else:
        src = context if self.cross else h
        k, v = tap(p + "k", self.heads(self.k(src))), tap(p + "v", self.heads(self.v(src)))
    s = tap(p + "logits", torch.einsum("nchw,nchq->nqhw", q, k))
    pr = tap(p + "probs", torch.softmax(s, dim=1))
    o = tap(p + "av", torch.einsum("nchw,nqhc->nqhw", pr, v))
    return tap(p + "o", self.o(torch.cat(torch.split(o, 1, dim=2), dim=1)))


G.QConv.forward, G.FeedForward.forward, G.Attention.forward = qconv_forward, ff_forward, att_forward


def bf16_everywhere():
    CTX.mode = "quant"; CTX.only = None; CTX.act = {}; CTX.act_default = {"kind": "bf16"}
