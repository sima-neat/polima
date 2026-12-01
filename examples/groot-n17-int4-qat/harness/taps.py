"""Activation quantizer models on top of groot_head.tap, plus the calibration/evaluation bench.

Design modelled ("BF16 glue"): every tensor is BF16 except the inputs of the weight-bearing 1x1 convs
(adaln -> q/k/v, av -> o, n3 -> f1, gelu -> f2), which are 8-bit for the INT8 MAC.

Extra kinds (per-channel statistics are taken per denoising step and merged on demand):
  ch          per-channel affine range (min/max over calibration), all steps merged
  ch_step     the same, one set per denoising step
  ch_dyn      divide by the per-channel absmax, then a symmetric scale per token computed at run time
  chrms_dyn   divide by the per-channel RMS, then a symmetric scale per token computed at run time
  dyn_asym    affine range per token computed at run time (min and max of that token)
  ch_sym      per-channel symmetric scale (absmax), all steps merged   [foldable into weights, no offsets]
  fixed       a deployed INT8 quantizer: code = clamp(round(x * sc + zp)), read from the quantized graph (qat.py --exact)
"""
import torch
import groot_head as G
from groot_head import CTX

dev = "cuda"
RES = ["res1", "res2", "hidden0", "ain.out"]
CONV_IN = ["adaln", "n3", "gelu", "av"]
CH = {}          # (name, step) -> dict(lo, hi, s2, n)
CHN = set()      # tap names for which per-channel statistics are collected
_orig_tap = G.tap


def _merged(name, step=None):
    keys = [k for k in CH if k[0] == name and (step is None or k[1] == step)]
    if not keys:  # tap not seen at this step (state encoder runs once)
        keys = [k for k in CH if k[0] == name]
    lo = torch.stack([CH[k]["lo"] for k in keys]).amin(0)
    hi = torch.stack([CH[k]["hi"] for k in keys]).amax(0)
    s2 = sum(CH[k]["s2"] for k in keys)
    n = sum(CH[k]["n"] for k in keys)
    return lo, hi, torch.sqrt(s2 / n)


def _affine(x, lo, hi, bits):
    n = 2 ** bits - 1
    lo, hi = lo.clamp(max=0.0), hi.clamp(min=0.0)
    sc = ((hi - lo) / n).clamp_min(1e-12)
    zp = torch.round(-lo / sc)
    q = torch.minimum(torch.maximum(torch.round(x / sc) + zp, torch.zeros_like(zp)), torch.full_like(zp, n))
    return G._ste(x, (q - zp) * sc)


def tap(name, x):
    c = CTX
    if c.mode == "observe" and name in CHN:
        d = CH.get((name, c.step))
        lo, hi = x.amin(dim=(0, 2, 3)), x.amax(dim=(0, 2, 3))
        s2, n = (x.double() ** 2).sum(dim=(0, 2, 3)), x.shape[0] * x.shape[2] * x.shape[3]
        if d is None:
            CH[(name, c.step)] = dict(lo=lo, hi=hi, s2=s2, n=n)
        else:
            d["lo"], d["hi"] = torch.minimum(d["lo"], lo), torch.maximum(d["hi"], hi)
            d["s2"] += s2; d["n"] += n
        return _orig_tap(name, x)
    if c.mode != "quant":
        return _orig_tap(name, x)
    sch = c.act.get(name, c.act_default)
    if sch is None:
        return x
    kind, bits = sch["kind"], sch.get("bits", 8)
    v = lambda t: t[None, :, None, None].float()
    if kind in ("ch", "ch_step"):
        lo, hi, _ = _merged(name, c.step if kind == "ch_step" else None)
        e = sch.get("expand", 1.0)          # safety margin on the calibrated per-channel range
        if "floor" in sch:                  # no channel range narrower than floor x the widest channel
            w = (hi - lo).amax() * sch["floor"]
            grow = ((w - (hi - lo)).clamp_min(0) / 2)
            lo, hi = lo - grow, hi + grow
        return _affine(x, v(lo) * e, v(hi) * e, bits)
    if kind == "ch_sym":
        lo, hi, _ = _merged(name)
        m = torch.maximum(lo.abs(), hi.abs()).clamp_min(1e-9)
        qm = 2 ** (bits - 1) - 1
        s = v(m) / qm
        return G._ste(x, torch.clamp(torch.round(x / s), -qm - 1, qm) * s)
    if kind in ("ch_dyn", "chrms_dyn"):
        lo, hi, rms = _merged(name)
        w = v((torch.maximum(lo.abs(), hi.abs()) if kind == "ch_dyn" else rms.float()).clamp_min(1e-9))
        return G.fq_dynamic(x / w, bits, True) * w
    if kind == "fixed":                 # deployed INT8 quantizer: code = clamp(round(x * sc + zp)), value = (code - zp) / sc
        sc, zp = sch["sc"], sch["zp"]
        q = torch.clamp(torch.round(x * sc + zp), -128, 127)
        return G._ste(x, (q - zp) / sc)
    if kind == "dyn_asym":
        lo, hi = x.amin(dim=(1, 2), keepdim=True), x.amax(dim=(1, 2), keepdim=True)
        return _affine(x, lo, hi, bits)
    return _orig_tap(name, x)


G.tap = tap


class Bench:
    def __init__(self, cal=range(48), eva=range(48, 64), bs=16):
        self.head = G.Head(verbose=False).to(dev)
        self.obs = G.load_observations()
        self.CAL, self.EVA, self.BS = list(cal), list(eva), bs
        self.res = []
        CTX.reset()
        self.ref = self.run(self.EVA, 5000)

    def batches(self, idx, base_seed, seeds):
        st, nz = G.make_inputs(len(idx), seeds, base_seed=base_seed)
        f = self.obs[idx].repeat_interleave(seeds, dim=0)
        for i in range(0, len(f), self.BS):
            yield f[i:i + self.BS].to(dev), st[i:i + self.BS].to(dev), nz[i:i + self.BS].to(dev)

    @torch.no_grad()
    def run(self, idx, base_seed, seeds=4):
        return torch.cat([self.head(f, s, n) for f, s, n in self.batches(idx, base_seed, seeds)])

    def observe(self, seeds=4, ch_names=()):
        """Collect ranges with the CURRENT weights and with the taps in CTX.act that are 'bf16' applied."""
        CHN.clear(); CHN.update(ch_names); CH.clear()
        CTX.mode = "observe"; CTX.stats.clear()
        self.run(self.CAL, 100, seeds)
        self.ALL = list(CTX.stats)
        CHN.clear()

    @torch.no_grad()
    def evaluate(self, label):
        a = self.run(self.EVA, 5000)
        cos, mae, mx = G.score(a, self.ref)
        e = (a - self.ref)[:, :G.HORIZON, :G.DIMS].abs()
        r = dict(label=label, cos_mean=float(cos.mean()), cos_min=float(cos.min()), mae=float(mae.mean()),
                 joint_mae=float(e[..., :6].mean()), joint_max=float(e[..., :6].max()),
                 grip_mae=float(e[..., 6].mean()), grip_max=float(e[..., 6].max()))
        print(f"{label:60s} cos {r['cos_mean']:.5f} min {r['cos_min']:.5f} | mae {r['mae']:.4f} | joints {r['joint_mae']:.4f} "
              f"max {r['joint_max']:.3f} | gripper {r['grip_mae']:.4f} max {r['grip_max']:.3f}", flush=True)
        self.res.append(r)
        return r

    def names(self, kinds):
        return [n for n in self.ALL if n.split(".")[-1] in kinds or n in kinds]

    def scheme(self, conv_in=None, other="bf16", per_kind=None, overrides=None):
        """conv_in: scheme for the four conv-input tap types; other: 'bf16' | None (float) | dict scheme;
        per_kind: {tap kind: scheme}; overrides: {full tap name: scheme}."""
        CTX.mode = "quant"; CTX.only = None; CTX.shrink = 1.0
        CTX.act_default = {"kind": "bf16"} if other == "bf16" else other
        CTX.act = {n: {"kind": "bf16"} for n in self.names(RES)}
        if conv_in:
            for n in self.names(CONV_IN): CTX.act[n] = conv_in
        for k, s in (per_kind or {}).items():
            for n in self.names([k]): CTX.act[n] = s
        CTX.act.update(overrides or {})
