"""GR00T N1.7 xArm6 action head (post-VL part) in PyTorch with quantization taps.

Mirrors the action-head package's ONNX graphs (state_enc, action_in, 8 x dit_XX_YY, action_out)
and loads the float weights straight from their ONNX initializers. Every activation passes through
`tap(name, x)` and every conv weight through `wq(name, w)`, both driven by the module-level `CTX`.

Tensors are NCHW: [N, C, 1, L].
"""
import collections
import json
import os

import numpy as np
import onnx
import torch
import torch.nn as nn
import torch.nn.functional as F
from onnx import numpy_helper

PKG = os.environ.get("GROOT_PKG", "")  # action-head package: sima_onnx/{onnx,tables,fixtures}, sima_calib (README "Inputs")
IMAGE_TOKENS, BLOCKS_PER_GRAPH, STEPS = 128, 4, 4
HORIZON, DIMS = 16, 7  # the actions the xArm6 uses
GELU_MODE = "tanh"      # the exported graphs use the tanh form; "none" = exact (erf) GELU, as a lookup table would hold


# ----------------------------------------------------------------------------- quantization context
class Ctx:
    """mode: 'float' | 'observe' | 'quant'.  act[name] / wgt[name] hold per-tensor schemes."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.mode = "float"
        self.step = 0                      # denoising step, set by the chain
        self.act = {}                      # name -> dict(kind=..., bits=...)
        self.act_default = None            # scheme for taps not in self.act (None = float)
        self.wgt = {}                      # name -> dict(bits=..., ...)
        self.wgt_default = None
        self.stats = collections.defaultdict(dict)   # name -> step -> [min, max, absmax_p]
        self.frozen_w = {}                 # name -> pre-quantized weight tensor (e.g. GPTQ result)
        self.capture = None                # optional dict: name -> list of tensors (for GPTQ inputs)
        self.only = None                   # optional set: if given, only these taps are quantized
        self.learn = {}                    # name -> Parameter [STEPS, 2]: log-scale factors on the per-step (lo, hi)
        self.chstats = {}                  # name -> [min_c, max_c] per-channel tensors (observe mode, names in ch_names)
        self.ch_names = set()
        self.shrink = 1.0                  # multiply static ranges by this factor (crude clipping)
        self.hess = None                   # optional dict: conv name -> [in,in] float64 X^T X accumulator
        self.hess_n = collections.Counter()


CTX = Ctx()


def _ste(x, xq):
    return x + (xq - x).detach()


def fq_static(x, lo, hi, bits):
    """Affine per-tensor quantization on a fixed [lo, hi] range."""
    n = 2 ** bits - 1
    lo, hi = min(lo, 0.0), max(hi, 0.0)
    s = max((hi - lo) / n, 1e-12)
    zp = round(-lo / s)
    return _ste(x, (torch.clamp(torch.round(x / s) + zp, 0, n) - zp) * s)


def fq_dynamic(x, bits, per_token):
    """Symmetric quantization with a scale computed at run time (per token = per position of dim 3)."""
    qm = 2 ** (bits - 1) - 1
    if per_token:
        m = x.abs().amax(dim=(1, 2), keepdim=True)
    else:
        m = x.abs().amax(dim=(1, 2, 3), keepdim=True)
    s = (m / qm).clamp_min(1e-12)
    return _ste(x, torch.clamp(torch.round(x / s), -qm - 1, qm) * s)


def tap(name, x):
    c = CTX
    if c.capture is not None and name in c.capture:
        c.capture[name].append(x.detach().float().cpu())
    if c.mode == "float":
        return x
    if c.mode == "observe":
        st = c.stats[name].setdefault(c.step, [float("inf"), float("-inf")])
        st[0], st[1] = min(st[0], float(x.min())), max(st[1], float(x.max()))
        if name in c.ch_names:
            lo, hi = x.amin(dim=(0, 2, 3)), x.amax(dim=(0, 2, 3))
            if name in c.chstats:
                c.chstats[name] = [torch.minimum(c.chstats[name][0], lo), torch.maximum(c.chstats[name][1], hi)]
            else:
                c.chstats[name] = [lo, hi]
        return x
    sch = c.act.get(name, c.act_default)
    if sch is None or (c.only is not None and name not in c.only):
        return x
    kind, bits = sch["kind"], sch.get("bits", 8)
    if kind == "static":            # one range for all steps
        los = [v[0] for v in c.stats[name].values()]
        his = [v[1] for v in c.stats[name].values()]
        return fq_static(x, min(los) * c.shrink, max(his) * c.shrink, bits)
    if kind == "bf16":
        return _ste(x, x.to(torch.bfloat16).to(x.dtype))
    if kind == "learn":             # per-step range with learnable log-scale factors (STE on the rounding)
        k = c.step if c.step in c.stats[name] else next(iter(c.stats[name]))
        lo0, hi0 = c.stats[name][k]
        p = c.learn[name][k]
        lo, hi = min(lo0, 0.0) * torch.exp(p[0]), max(hi0, 0.0) * torch.exp(p[1])
        n = 2 ** bits - 1
        sc = ((hi - lo) / n).clamp_min(1e-12)
        xc = torch.minimum(torch.maximum(x, lo), hi)
        u = (xc - lo) / sc
        return (u + (torch.round(u) - u).detach()) * sc + lo
    if kind == "static_ch":         # one range per channel
        lo, hi = [t[None, :, None, None] for t in c.chstats[name]]
        n = 2 ** bits - 1
        lo, hi = lo.clamp(max=0.0), hi.clamp(min=0.0)
        sc = ((hi - lo) / n).clamp_min(1e-12)
        zp = torch.round(-lo / sc)
        return _ste(x, (torch.clamp(torch.round(x / sc) + zp, torch.zeros_like(zp), torch.full_like(zp, n)) - zp) * sc)
    if kind == "static_excl":       # global range over all but the K widest channels; those K stay float
        lo, hi = c.chstats[name]
        width = torch.maximum(hi.abs(), lo.abs())
        top = torch.topk(width, sch["k"]).indices
        keep = torch.ones_like(width, dtype=torch.bool); keep[top] = False
        xq = fq_static(x, float(lo[keep].min()), float(hi[keep].max()), bits)
        m = keep[None, :, None, None]
        return torch.where(m, xq, x)
    if kind == "static_step":       # one range per denoising step
        lo, hi = c.stats[name][c.step if c.step in c.stats[name] else next(iter(c.stats[name]))]
        return fq_static(x, lo, hi, bits)
    if kind == "dyn_token":
        return fq_dynamic(x, bits, True)
    if kind == "dyn_tensor":
        return fq_dynamic(x, bits, False)
    raise ValueError(kind)


def quant_weight(w, bits, clip=1.0):
    """Symmetric, one scale per output channel. w: [out, in, 1, 1]."""
    qm = 2 ** (bits - 1) - 1
    s = (w.abs().amax(dim=(1, 2, 3), keepdim=True) * clip / qm).clamp_min(1e-12)
    return torch.clamp(torch.round(w / s), -qm, qm) * s


QMAX = [7]          # largest weight code of the QAT grid: 7 for INT4, 127 for INT8


def wq(name, w):
    c = CTX
    if name in c.frozen_w:
        return c.frozen_w[name]
    q = getattr(c, "qat", None)
    if q and name in q and c.mode == "quant":      # INT4 on a fixed per-row step, straight-through gradient
        s = q[name]
        if isinstance(s, torch.Tensor) and s.requires_grad:        # learnable step (LSQ-style): gradient reaches s
            u = w / s
            return torch.clamp(u + (torch.round(u) - u).detach(), -QMAX[0], QMAX[0]) * s
        return w + (torch.clamp(torch.round(w / s), -QMAX[0], QMAX[0]) * s - w).detach()
    if c.mode != "quant":
        return w
    sch = c.wgt.get(name, c.wgt_default)
    if sch is None:
        return w
    return _ste(w, quant_weight(w, sch["bits"], sch.get("clip", 1.0)))


# ----------------------------------------------------------------------------- modules
class QConv(nn.Module):
    def __init__(self, cin, cout, bias=True):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(cout, cin, 1, 1))
        self.bias = nn.Parameter(torch.zeros(cout)) if bias else None
        self.name = ""

    def forward(self, x):
        if CTX.capture is not None and ("in:" + self.name) in CTX.capture:
            CTX.capture["in:" + self.name].append(x.detach().float().cpu())
        if CTX.hess is not None and self.name in CTX.hess:
            X = x.detach().permute(0, 2, 3, 1).reshape(-1, x.shape[1]).double()
            CTX.hess[self.name] += X.T @ X
            CTX.hess_n[self.name] += X.shape[0]
        return F.conv2d(x, wq(self.name, self.weight), self.bias)


def layer_norm(x, eps):
    d = x - x.mean(dim=1, keepdim=True)
    return d / torch.sqrt((d * d).mean(dim=1, keepdim=True) + eps)


class Attention(nn.Module):
    def __init__(self, C, D, cross, ctx_dim):
        super().__init__()
        self.D, self.scale, self.cross = D, D ** -0.5, cross
        src = ctx_dim if cross else C
        self.q, self.o = QConv(C, C), QConv(C, C)
        self.k, self.v = QConv(src, C), QConv(src, C)

    def heads(self, t):
        return torch.cat(torch.split(t, self.D, dim=1), dim=2)

    def forward(self, h, context, p):
        q = tap(p + "q", self.heads(self.q(h)) * self.scale)
        src = context if self.cross else h
        k, v = tap(p + "k", self.heads(self.k(src))), tap(p + "v", self.heads(self.v(src)))
        s = tap(p + "logits", torch.einsum("nchw,nchq->nqhw", q, k))
        pr = tap(p + "probs", torch.softmax(s, dim=1))
        o = tap(p + "av", torch.einsum("nchw,nqhc->nqhw", pr, v))
        return tap(p + "o", self.o(torch.cat(torch.split(o, 1, dim=2), dim=1)))


class FeedForward(nn.Module):
    def __init__(self, C, mult=4):
        super().__init__()
        self.f1, self.f2 = QConv(C, C * mult), QConv(C * mult, C)

    def forward(self, x, p):
        h = tap(p + "f1", self.f1(x))
        h = tap(p + "gelu", F.gelu(h, approximate=GELU_MODE))
        h = tap(p + "gelu_dyn", h)          # FF2 input requantization of a dynamic FF2 (no-op unless a scheme is set)
        return tap(p + "f2", self.f2(h))


class DitBlock(nn.Module):
    def __init__(self, C, D, cross, ctx_dim, eps):
        super().__init__()
        self.C, self.eps = C, eps
        self.attn, self.ff = Attention(C, D, cross, ctx_dim), FeedForward(C)

    def forward(self, x, ada, context, p):
        scale, shift = ada[:, :self.C], ada[:, self.C:]
        h = tap(p + "adaln", tap(p + "n1", layer_norm(x, self.eps)) * (1 + scale) + shift)
        x = tap(p + "res1", self.attn(h, context, p) + x)
        h = tap(p + "n3", layer_norm(x, self.eps))
        return tap(p + "res2", self.ff(h, p) + x)


class DitGraph(nn.Module):
    def __init__(self, C, D, ctx_dim, eps):
        super().__init__()
        self.blocks = nn.ModuleList(DitBlock(C, D, b % 2 == 0, ctx_dim, eps) for b in range(BLOCKS_PER_GRAPH))
        self.A = 2 * C

    def forward(self, hidden, features, ada, p):
        contexts = [features[:, :, :, IMAGE_TOKENS:], None, features[:, :, :, :IMAGE_TOKENS], None]
        for i, block in enumerate(self.blocks):
            hidden = block(hidden, ada[:, i * self.A:(i + 1) * self.A], contexts[i], f"{p}b{i}.")
        return hidden


class StateEncoder(nn.Module):
    def __init__(self, sd, hid, C):
        super().__init__()
        self.l1, self.l2 = QConv(sd, hid), QConv(hid, C)

    def forward(self, state):
        return tap("state.out", self.l2(tap("state.h", F.relu(self.l1(state)))))


class ActionIn(nn.Module):
    def __init__(self, ad, C, horizon):
        super().__init__()
        self.w1, self.w3, self.w2a = QConv(ad, C), QConv(C, C), QConv(C, C, bias=False)
        self.register_buffer("pos", torch.zeros(1, C, 1, horizon))

    def forward(self, actions, tau):
        x = tap("ain.x", self.w2a(tap("ain.w1", self.w1(actions))) + tau)
        return tap("ain.out", self.w3(tap("ain.swish", x * torch.sigmoid(x))) + self.pos)


class ActionOut(nn.Module):
    def __init__(self, C, hid, ad, eps):
        super().__init__()
        self.C, self.eps = C, eps
        self.proj, self.l1, self.l2 = QConv(C, hid), QConv(hid, hid), QConv(hid, ad)

    def forward(self, hidden, out):
        shift, scale = out[:, :self.C], out[:, self.C:]
        x = tap("aout.ln", layer_norm(hidden[:, :, :, 1:], self.eps) * (1 + scale) + shift)
        x = tap("aout.proj", self.proj(x))
        return tap("aout.vel", self.l2(tap("aout.h", F.relu(self.l1(x)))))


# ----------------------------------------------------------------------------- loading
def _inits(path):
    m = onnx.load(path)
    return {i.name: numpy_helper.to_array(i) for i in m.graph.initializer}, m


def _load(module, path, verbose=False):
    arrs, _ = _inits(path)
    sd = module.state_dict()
    missing = [k for k in sd if k not in arrs]
    if missing:
        raise RuntimeError(f"{path}: initializers missing for {missing[:6]} (have e.g. {list(arrs)[:8]})")
    for k in sd:
        a = torch.from_numpy(np.array(arrs[k]))
        if a.shape != sd[k].shape:
            raise RuntimeError(f"{path}: {k} shape {tuple(a.shape)} != {tuple(sd[k].shape)}")
        sd[k] = a
    module.load_state_dict(sd)
    if verbose:
        print(f"  loaded {os.path.basename(path)}: {len(sd)} tensors")


class Head(nn.Module):
    """state_enc + action_in + 8 DiT graphs + action_out, with the per-step tables."""

    def __init__(self, eps_dit=1e-5, eps_out=1e-6, verbose=True):
        super().__init__()
        if not PKG:
            raise SystemExit("GROOT_PKG is not set: source config.sh (see config.example.sh)")
        o = f"{PKG}/sima_onnx/onnx"
        a_dit, _ = _inits(f"{o}/dit_00_03.onnx")
        C = a_dit["blocks.0.attn.q.weight"].shape[0]
        ctx_dim = a_dit["blocks.0.attn.k.weight"].shape[1]
        a_st, _ = _inits(f"{o}/state_enc.onnx")
        a_in, _ = _inits(f"{o}/action_in.onnx")
        a_out, _ = _inits(f"{o}/action_out.onnx")
        self.C, self.D = C, 48
        self.state_enc = StateEncoder(a_st["l1.weight"].shape[1], a_st["l1.weight"].shape[0], C)
        self.action_in = ActionIn(a_in["w1.weight"].shape[1], C, a_in["pos"].shape[-1])
        self.action_out = ActionOut(C, a_out["proj.weight"].shape[0], a_out["l2.weight"].shape[0], eps_out)
        self.dit = nn.ModuleList(DitGraph(C, self.D, ctx_dim, eps_dit) for _ in range(8))
        _load(self.state_enc, f"{o}/state_enc.onnx", verbose)
        _load(self.action_in, f"{o}/action_in.onnx", verbose)
        _load(self.action_out, f"{o}/action_out.onnx", verbose)
        for g in range(8):
            _load(self.dit[g], f"{o}/dit_{4 * g:02d}_{4 * g + 3:02d}.onnx", verbose)
        for n, m in self.named_modules():
            if isinstance(m, QConv):
                m.name = n
        t = f"{PKG}/sima_onnx/tables"
        for k in range(STEPS):
            for nm in ("tau", "ada", "out"):
                self.register_buffer(f"{nm}_{k}", torch.from_numpy(np.load(f"{t}/{nm}_{k}.npy")).float())
        self.requires_grad_(False)

    def conv_names(self, kinds=("f1", "f2")):
        return [n for n, m in self.named_modules() if isinstance(m, QConv) and n.split(".")[-1] in kinds]

    def step(self, k, actions, state_features, feats):
        """One denoising step: returns the velocity [N, 132, 1, 40]."""
        CTX.step = k
        N = actions.shape[0]
        tau, ada, out = getattr(self, f"tau_{k}"), getattr(self, f"ada_{k}"), getattr(self, f"out_{k}")
        tok = self.action_in(actions, tau.expand(N, -1, -1, -1))
        hidden = tap("hidden0", torch.cat([state_features, tok], dim=3))
        width = ada.shape[1] // 32
        for g in range(8):
            a = ada[:, 4 * g * width:(4 * g + 4) * width].expand(N, -1, -1, -1)
            hidden = self.dit[g](hidden, feats, a, f"g{g}.")
        return self.action_out(hidden, out.expand(N, -1, -1, -1))

    def forward(self, feats, state, noise, return_traj=False):
        """feats [N,2048,1,144] (post vl_prep), state [N,132,1,1], noise [N,132,1,40] -> actions [N,40,132]."""
        CTX.step = 0
        sf = self.state_enc(state)
        actions, traj = noise, []
        for k in range(STEPS):
            if return_traj:
                traj.append(actions)
            actions = actions + self.step(k, actions, sf, feats) / STEPS
        res = actions[:, :, 0, :].permute(0, 2, 1)
        return (res, traj) if return_traj else res


def active(a):
    return a[:, :HORIZON, :DIMS].reshape(a.shape[0], -1)


def score(a, ref):
    """Per-sample cosine and mean-abs error on the active 16x7 actions."""
    x, y = active(a.float()), active(ref.float())
    return F.cosine_similarity(x, y, dim=1), (x - y).abs().mean(dim=1), (x - y).abs().amax(dim=1)


def load_observations():
    """Post-VL features of the package's 64 calibration observations: [64, 2048, 1, 144]."""
    z = np.load(f"{PKG}/sima_calib/dit_00_03.npz")
    return torch.from_numpy(z["features"][:, 0]).float()


def make_inputs(n_obs, seeds, gen_device="cpu", base_seed=1000):
    """Seeded state/noise per (observation, seed): state uses the 16 real state dims in [-1,1], rest 0."""
    states, noises = [], []
    for i in range(n_obs):
        for s in range(seeds):
            g = torch.Generator().manual_seed(base_seed + 97 * i + s)
            st = torch.zeros(132, 1, 1)
            st[:16, 0, 0] = torch.rand(16, generator=g) * 2 - 1
            states.append(st)
            noises.append(torch.randn(132, 1, 40, generator=g))
    return torch.stack(states), torch.stack(noises)


if __name__ == "__main__":
    print(json.dumps({"pkg": PKG}))
