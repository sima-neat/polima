"""INT4-aware QAT of the GR00T DiT for the R7 board build, graph by graph.

  qat.py <out dir> [--iters 600] [--lr 1e-5] [--seeds 8] [--bs 32] [--bias]

Deployment grids are taken from the current R7 build and kept fixed, so the trained codes deploy exactly:
  static convs (q, k, v, FF1):  step s4 = s8 * 2^j per output row (s8 from the build's INT8 grid, j from its GPTQ codes)
  dynamic convs (o, FF2):       step s4 per output row from the free-grid GPTQ codes
Activation model (R7): static 8-bit at the inputs and outputs of q/k/v/FF1 and at the GELU table output, per-token
dynamic 8-bit at the inputs of o and FF2, BF16 everywhere else (residual, norms, attention core). Ranges: min/max of
the float model on the calibration set (the front end calibrated on the float model as well).
Training: graph g sees the quantized model's own input (graphs < g already trained) and is pulled towards the float
model's output of graph g; loss = squared error divided by the teacher token's std (what the next LayerNorm sees).
Writes per group: <out>/<group>.static.npz (b<b>.<r>.q4 / .j) and <out>/<group>.dyn.npz (b<b>.<r>.q4 / .s4 [/ .bias]).
"""
import argparse, json, os, time
from pathlib import Path
import numpy as np, torch
import groot_head as G
from groot_head import CTX
import taps as C5

ap = argparse.ArgumentParser()
ap.add_argument("out"); ap.add_argument("--iters", type=int, default=600); ap.add_argument("--lr", type=float, default=1e-5)
ap.add_argument("--seeds", type=int, default=8); ap.add_argument("--bs", type=int, default=32); ap.add_argument("--bias", action="store_true")
ap.add_argument("--groups", default="0,1,2,3,4,5,6,7")
ap.add_argument("--r6-groups", default="", help="DiT groups deployed with recipe R6 (dynamic q/k/v/o/FF2, static FF1)")
ap.add_argument("--exact", action="store_true", help="static quantizers = the deployed build's parameters (from its .sima.json)")
ap.add_argument("--board32", default="", help="only evaluate: QAT dir whose codes to load; scored on the 32 board seeds")
ap.add_argument("--bits", type=int, default=4, choices=(4, 8), help="weight grid: INT4 (codes +-7) or INT8 (codes +-127)")
ap.add_argument("--learn-scales", action="store_true", help="per-row INT4 steps of the dynamic convs are trained too")
ap.add_argument("--init", default="", help="start from the codes of this QAT dir instead of GPTQ")
ap.add_argument("--diag", default="", help="only evaluate: QAT dir; held-out error with one quantization point at a time removed")
ap.add_argument("--sens", default="", help="only evaluate: QAT dir; held-out gain from INT8 weights per (graph, role) group and per conv")
ap.add_argument("--vl-export", default="", help="with --board32: VL-prep export npz (real VL features) instead of float features")
ap.add_argument("--target", choices=("local", "teacher"), default="local",
                help="local: float graph on the SAME (quantized-model) input = remove only this graph's own error")
a = ap.parse_args()
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
R = os.environ["GROOT_WORK"]          # build work dir (config.sh): r6_/r7_<group>/{grid,q4}.npz, gptq_free/
dev = C5.dev
torch.manual_seed(0)
B = C5.Bench()
head = B.head
mods = dict(head.named_modules())
GROUPS = [f"dit_{4 * g:02d}_{4 * g + 3:02d}" for g in range(8)]
STATIC, DYN = ("q", "k", "v", "f1"), ("o", "f2")

# ------------------------------------------------------------------ deployment grids and initial (GPTQ) weights
orig = {n: m.weight.detach().clone() for n, m in mods.items() if isinstance(m, G.QConv)}
qat_s, W0, kinds = {}, {}, {}
R6G = [int(x) for x in a.r6_groups.split(",") if x != ""]
for g, grp in enumerate(GROUPS):
    rc = "r6" if g in R6G else "r7"
    zg, zq, zd = np.load(f"{R}/{rc}_{grp}/grid.npz"), np.load(f"{R}/{rc}_{grp}/q4.npz"), np.load(f"{R}/gptq_free/{grp}.npz")
    static_g = ("f1",) if g in R6G else STATIC
    for b in range(4):
        for r in STATIC + DYN:
            name = f"dit.{g}.blocks.{b}.{'ff' if r in ('f1', 'f2') else 'attn'}.{r}"
            key = f"b{b}.{r}"
            if r in ("k", "v") and b in (0, 2): continue             # cross-attention k/v live in the K/V graphs
            if a.bits == 8:
                W = orig[name][:, :, 0, 0].double()
                if r in static_g:
                    q8 = torch.from_numpy(zg[key + ".q8"]).to(dev).double(); sh = torch.from_numpy(zg[key + ".shift"]).to(dev).double()
                    med = ((W * q8).sum(1) / (q8 * q8).sum(1).clamp_min(1e-9) * 2 ** sh).median()
                    s4 = (med * 2 ** -sh).float(); q4 = q8.float()
                else:
                    s4 = (W.abs().amax(1) / 127).float(); q4 = torch.clamp(torch.round(W / s4[:, None].double()), -127, 127).float()
                qat_s[name] = s4[:, None, None, None]; W0[name] = (q4 * s4[:, None])[:, :, None, None]
                kinds[name] = "static" if r in static_g else "dyn"; continue
            if r in static_g:
                if key + ".q8" not in zg.files: continue            # cross-attention k/v live in the K/V graphs
                W = orig[name][:, :, 0, 0].double()
                q8 = torch.from_numpy(zg[key + ".q8"]).to(dev).double(); sh = torch.from_numpy(zg[key + ".shift"]).to(dev).double()
                s8 = (W * q8).sum(1) / (q8 * q8).sum(1).clamp_min(1e-9)
                med = (s8 * 2 ** sh).median()
                j = torch.from_numpy(zq[key + ".j"]).to(dev).double()
                s4 = (med * 2 ** (j - sh)).float()
                q4 = torch.from_numpy(zq[key + ".q4"]).to(dev).float()
            else:
                s4 = torch.from_numpy(zd[key + ".s4"]).to(dev).float(); q4 = torch.from_numpy(zd[key + ".q4"]).to(dev).float()
            qat_s[name] = s4[:, None, None, None]
            W0[name] = (q4 * s4[:, None])[:, :, None, None]
            kinds[name] = "static" if r in static_g else "dyn"
G.QMAX[0] = 127 if a.bits == 8 else 7
print(f"grids ({a.bits}-bit): {sum(v == 'static' for v in kinds.values())} static convs, {sum(v == 'dyn' for v in kinds.values())} dynamic convs", flush=True)

# ------------------------------------------------------------------ activation scheme (R7) and ranges from the float model
S8 = lambda kind: {"kind": kind, "bits": 8}
R7 = {"adaln": S8("static"), "q": S8("static"), "k": S8("static"), "v": S8("static"),
      "n3": S8("static"), "f1": S8("static"), "gelu": S8("static"), "av": S8("dyn_token"), "gelu_dyn": S8("dyn_token")}
CTX.frozen_w = {}; CTX.wgt = {}; CTX.wgt_default = {"bits": 8}; CTX.act = {}; CTX.act_default = None; CTX.qat = {}
if a.exact:   # board uses the delivered BF16 support graphs: no weight quantization there
    for n, m in mods.items():
        if isinstance(m, G.QConv) and n.split(".")[0] in ("state_enc", "action_in", "action_out"): CTX.wgt[n] = None
B.observe(4)                                   # float weights, float activations: ranges as the front end saw them


# deployed quantizer parameters of the static path, from each group's quantized graph description
FIXED = {}
if a.exact:
    import re
    for g, grp in enumerate(GROUPS):
        rc = "r6" if g in R6G else "r7"
        L = {l["name"]: l for l in json.load(open(f"{R}/{rc}_{grp}/quantized/{grp}_core/{grp}_core.sima.json"))["modelTopology"]["model_config"]["config"]["layers"]}
        inb = lambda n: L[n]["inbound_nodes"][0][0][0]
        for n, l in L.items():
            m = [re.search(r"/blocks\.(\d+)/(attn/q|attn/k|attn/v|ff/f1|ff/f2)/Conv$", x) for x in l["config"].get("Source names", [])]
            m = [x for x in m if x]
            if not m or not n.startswith("MLA_0/conv2d_add"): continue
            b, r = int(m[0][1]), m[0][2].split("/")[1]; c = l["config"]; pre = f"g{g}.b{b}."
            src = L[inb(n)]["config"]
            if r in ("q", "k", "v", "f1") and not c.get("per_token_quant", False):     # static conv
                sc_in, zp_in = src["channel_params"][0]
                FIXED[pre + ("n3" if r == "f1" else "adaln")] = {"kind": "fixed", "sc": float(sc_in), "zp": float(zp_in)}
                mult = 48 ** 0.5 if r == "q" else 1.0                          # tap 'q' is taken after the 48^-0.5 factor
                FIXED[pre + r] = {"kind": "fixed", "sc": float(c["scale"]) * mult, "zp": float(c["zero_point"])}
            if r == "f2" and "channel_params" in src:                             # GELU table output domain
                sc_g, zp_g = src["channel_params"][0]
                FIXED[pre + "gelu"] = {"kind": "fixed", "sc": float(sc_g), "zp": float(zp_g)}
    print(f"exact quantizers: {len(FIXED)} taps from the deployed graphs", flush=True)


def scheme():
    B.scheme(per_kind=R7)
    CTX.act.update(FIXED)
    for n in B.names(["k", "v"]):              # cross-attention K/V come from the separate K/V graphs: BF16 out
        blk = int(n.split(".")[1][1:])
        if blk in (0, 2): CTX.act[n] = {"kind": "bf16"}
    for n in list(CTX.act):                    # R6 graphs: q/k/v dynamic (per-token input, BF16 out)
        g_, kind_ = int(n.split(".")[0][1:]) if n.startswith("g") and n[1].isdigit() else -1, n.split(".")[-1]
        if g_ in R6G and kind_ == "adaln": CTX.act[n] = S8("dyn_token")
        if g_ in R6G and kind_ in ("q", "k", "v"): CTX.act[n] = {"kind": "bf16"}


def set_weights(W):
    with torch.no_grad():
        for n, w in W.items(): mods[n].weight.copy_(w)


if a.init:
    for g, grp in enumerate(GROUPS):
        zs, zd = np.load(f"{a.init}/{grp}.static.npz"), np.load(f"{a.init}/{grp}.dyn.npz")
        for n in [n for n in kinds if n.startswith(f"dit.{g}.")]:
            b, r = int(n.split(".")[3]), n.split(".")[-1]; z = zs if kinds[n] == "static" else zd
            if kinds[n] == "dyn": qat_s[n] = torch.from_numpy(z[f"b{b}.{r}.s4"]).to(dev).float()[:, None, None, None]
            W0[n] = (torch.from_numpy(z[f"b{b}.{r}.q4"]).to(dev).float() * qat_s[n][:, :, 0, 0])[:, :, None, None]
set_weights(W0); CTX.qat = qat_s
if a.diag:
    for g, grp in enumerate(GROUPS):
        zs, zd = np.load(f"{a.diag}/{grp}.static.npz"), np.load(f"{a.diag}/{grp}.dyn.npz")
        with torch.no_grad():
            for n in [n for n in kinds if n.startswith(f"dit.{g}.")]:
                b, r = int(n.split(".")[3]), n.split(".")[-1]; z = zs if kinds[n] == "static" else zd
                mods[n].weight.copy_((torch.from_numpy(z[f"b{b}.{r}.q4"]).to(dev).float() * qat_s[n][:, :, 0, 0])[:, :, None, None])
    Wd = {n: mods[n].weight.detach().clone() for n in kinds}
    def ev(label, off=(), weights="qat"):
        set_weights(Wd if weights == "qat" else {n: orig[n] for n in kinds}); CTX.qat = qat_s if weights == "qat" else {}
        scheme()
        for n in list(CTX.act):
            if n.split(".")[-1] in off: CTX.act[n] = {"kind": "bf16"}
        B.evaluate(label)
    ev("deployed model (QAT INT4 codes, deployed quantizers)")
    ev("  float weights, deployed activation quantizers", weights="float")
    ev("  QAT INT4 codes, all activations BF16", off=("adaln", "q", "k", "v", "n3", "f1", "gelu", "av", "gelu_dyn"))
    for off in (("adaln",), ("q",), ("k", "v"), ("n3",), ("f1",), ("gelu",), ("av",), ("gelu_dyn",), ("q", "k", "v"), ("f1", "gelu")):
        ev(f"  BF16 at {','.join(off)} (all graphs)", off=off)
    CTX.wgt_default = {"bits": 8}; CTX.qat = {}; set_weights({n: orig[n] for n in kinds}); B.scheme(); B.evaluate("  reference model: W8 RTN weights, BF16 activations")
    raise SystemExit(0)
if a.sens:
    for g, grp in enumerate(GROUPS):
        zs, zd = np.load(f"{a.sens}/{grp}.static.npz"), np.load(f"{a.sens}/{grp}.dyn.npz")
        with torch.no_grad():
            for n in [n for n in kinds if n.startswith(f"dit.{g}.")]:
                b, r = int(n.split(".")[3]), n.split(".")[-1]; z = zs if kinds[n] == "static" else zd
                mods[n].weight.copy_((torch.from_numpy(z[f"b{b}.{r}.q4"]).to(dev).float() * qat_s[n][:, :, 0, 0])[:, :, None, None])
    Wd = {n: mods[n].weight.detach().clone() for n in kinds}
    def w8(n):      # deployable INT8 weights: static conv -> the build's INT8 codes x step; dynamic -> per-row symmetric RTN
        g, b, r = int(n.split(".")[1]), int(n.split(".")[3]), n.split(".")[-1]
        rc = "r6" if g in R6G else "r7"; zg = np.load(f"{R}/{rc}_{GROUPS[g]}/grid.npz"); key = f"b{b}.{r}"
        W = orig[n][:, :, 0, 0].double()
        if kinds[n] == "static":
            q8 = torch.from_numpy(zg[key + ".q8"]).to(dev).double(); sh = torch.from_numpy(zg[key + ".shift"]).to(dev).double()
            med = ((W * q8).sum(1) / (q8 * q8).sum(1).clamp_min(1e-9) * 2 ** sh).median()
            return (q8 * (med * 2 ** -sh)[:, None]).float()[:, :, None, None]
        sc = W.abs().amax(1, keepdim=True) / 127
        return (torch.clamp(torch.round(W / sc), -127, 127) * sc).float()[:, :, None, None]
    scheme(); CTX.qat = {}
    set_weights(Wd); base = B.evaluate("deployed model")["joint_mae"]
    res = []
    for g in range(8):
        for r in ("q", "k", "v", "o", "f1", "f2"):
            names = [n for n in kinds if n.startswith(f"dit.{g}.") and n.split(".")[-1] == r]
            if not names: continue
            set_weights({**Wd, **{n: w8(n) for n in names}})
            j = B.evaluate(f"  INT8 weights for graph {g} {r} ({len(names)} convs)")["joint_mae"]
            extra_mb = sum(orig[n].numel() for n in names) / 2 / 1e6
            res.append((base - j, g, r, extra_mb))
    res.sort(reverse=True)
    print("SENS ranking (gain in held-out joint MAE, extra weight MB per shard call):")
    for gain, g, r, mb in res[:16]: print(f"   graph {g} {r:3s} gain {gain:+.5f}  +{mb:.1f} MB")
    json.dump([dict(gain=x[0], g=x[1], r=x[2], mb=x[3]) for x in res], open(out / "sens.json", "w"), indent=1)
    raise SystemExit(0)
if a.board32:      # evaluation only: load trained codes, score on the board seeds
    for g, grp in enumerate(GROUPS):
        zs, zd = np.load(f"{a.board32}/{grp}.static.npz"), np.load(f"{a.board32}/{grp}.dyn.npz")
        with torch.no_grad():
            for n in [n for n in kinds if n.startswith(f"dit.{g}.")]:
                b, r = int(n.split(".")[3]), n.split(".")[-1]; z = zs if kinds[n] == "static" else zd
                mods[n].weight.copy_((torch.from_numpy(z[f"b{b}.{r}.q4"]).to(dev).float() * qat_s[n][:, :, 0, 0])[:, :, None, None])
    fx = torch.from_numpy(np.load(f"{G.PKG}/sima_onnx/fixtures/vl_prep.npz")["expected.features"]).float().to(dev)
    if a.vl_export:
        z = np.load(a.vl_export); fx = torch.from_numpy(z["out"][0].astype(np.float32).reshape(144, 2048).T.copy()).to(dev)[None, :, None, :]
    st, nz = G.make_inputs(1, 32, base_seed=777)
    t = torch.from_numpy(np.load(f"{R}/board32/teacher.npy")).to(dev)
    scheme()
    with torch.no_grad():
        act = torch.cat([head(fx.expand(8, -1, -1, -1), st[i:i + 8].to(dev), nz[i:i + 8].to(dev)) for i in range(0, 32, 8)])
    e = (act - t)[:, :16, :7].abs(); c, _, _ = G.score(act, t)
    print(f"BOARD32 harness ({'real' if a.vl_export else 'float'} VL features): cos mean {float(c.mean()):.5f} min {float(c.min()):.5f} | joints mae {float(e[..., :6].mean()):.4f} max {float(e[..., :6].max()):.3f} | gripper mae {float(e[..., 6].mean()):.4f} max {float(e[..., 6].max()):.3f}")
    raise SystemExit(0)
scheme(); base = B.evaluate("R7 model, GPTQ start (held-out)")


# ------------------------------------------------------------------ data: per (sample, step) inputs/outputs of each graph
def chain_capture(teacher, idx, seeds, base_seed):
    """Returns ins[g] / outs[g] tensors [N*4, 1536, 1, 41] (N = len(idx)*seeds, step-major per sample) and feats/ada indices."""
    st, nz = G.make_inputs(len(idx), seeds, base_seed=base_seed)
    feats = B.obs[idx].repeat_interleave(seeds, dim=0)
    ins, outs = [[] for _ in range(8)], [[] for _ in range(8)]
    if teacher:
        CTX.mode = "float"
    else:
        scheme()
    with torch.no_grad():
        for i in range(0, len(feats), a.bs):
            f, s, n = feats[i:i + a.bs].to(dev), st[i:i + a.bs].to(dev), nz[i:i + a.bs].to(dev)
            N = f.shape[0]; CTX.step = 0
            sf = head.state_enc(s); actions = n
            for k in range(G.STEPS):
                CTX.step = k
                tau, ada, om = getattr(head, f"tau_{k}"), getattr(head, f"ada_{k}"), getattr(head, f"out_{k}")
                tok = head.action_in(actions, tau.expand(N, -1, -1, -1))
                h = G.tap("hidden0", torch.cat([sf, tok], dim=3)); width = ada.shape[1] // 32
                for g in range(8):
                    ins[g].append((h.half().cpu(), i, k))
                    h = head.dit[g](h, f, ada[:, 4 * g * width:(4 * g + 4) * width].expand(N, -1, -1, -1), f"g{g}.")
                    outs[g].append(h.half().cpu())
                actions = actions + head.action_out(h, om.expand(N, -1, -1, -1)) / G.STEPS
    return ins, outs, feats


def rel_loss(s, t):
    sd = t.float().std(dim=1, keepdim=True).clamp_min(1e-3)
    return (((s.float() - t.float()) / sd) ** 2).mean()


CAL = B.CAL
print("teacher capture ...", flush=True)
set_weights(orig_sub := {n: orig[n] for n in W0}); CTX.qat = {}
_, t_outs, feats = chain_capture(True, CAL, a.seeds, 100)
set_weights(W0); CTX.qat = qat_s
log = {"base": base, "graphs": []}
groups = [int(x) for x in a.groups.split(",")]
W = dict(W0)
for g in groups:
    t0 = time.time()
    CTX.qat = qat_s; set_weights(W)
    s_ins, _, _ = chain_capture(False, CAL, a.seeds, 100)          # student inputs with graphs < g already trained
    X = torch.cat([x for x, _, _ in s_ins[g]]); Y = torch.cat(t_outs[g])
    stp_all = torch.tensor([k for x, _, k in s_ins[g] for _ in range(x.shape[0])])
    smp_all = torch.tensor([i + r for x, i, _ in s_ins[g] for r in range(x.shape[0])])
    if a.target == "local":     # targets = float graph g (original weights, float activations) on the quantized-model input
        names_g = [n for n in kinds if n.startswith(f"dit.{g}.")]
        set_weights({n: orig[n] for n in names_g}); CTX.mode = "float"; Ys = []
        with torch.no_grad():
            for c0 in range(0, len(X), a.bs):
                ii = torch.arange(c0, min(c0 + a.bs, len(X)))
                ada = torch.cat([getattr(head, f"ada_{int(k)}") for k in stp_all[ii]]); width = ada.shape[1] // 32
                Ys.append(head.dit[g](X[ii].float().to(dev), feats[smp_all[ii]].to(dev), ada[:, 4 * g * width:(4 * g + 4) * width], f"g{g}.").half().cpu())
        Y = torch.cat(Ys); set_weights({n: W[n] for n in names_g})
    # per-row bookkeeping: batch i started at sample offset i, holds min(bs, total-i) samples, step k
    smp, stp = [], []
    for x, i, k in s_ins[g]:
        n = x.shape[0]; smp += list(range(i, i + n)); stp += [k] * n
    smp, stp = torch.tensor(smp), torch.tensor(stp)
    names = [n for n in kinds if n.startswith(f"dit.{g}.")]
    params = [mods[n].weight for n in names]
    if a.bias: params += [mods[n].bias for n in names if kinds[n] == "dyn"]
    sparams = []
    if a.learn_scales:
        for n in names:
            if kinds[n] == "dyn":
                qat_s[n] = torch.nn.Parameter(qat_s[n].detach().clone()); sparams.append(qat_s[n])
    for p in params: p.requires_grad_(True)
    opt = torch.optim.Adam([{"params": params, "lr": a.lr}] + ([{"params": sparams, "lr": a.lr * 0.1}] if sparams else []))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.iters)
    scheme(); CTX.qat = qat_s
    with torch.no_grad():
        idx = torch.randperm(len(X))[:256]
        def eval_loss():
            tot = 0.0
            for c in range(0, len(idx), a.bs):
                ii = idx[c:c + a.bs]; k_ = stp[ii]
                xs = X[ii].float().to(dev); f = feats[smp[ii]].to(dev)
                ada = torch.cat([getattr(head, f"ada_{int(k)}") for k in k_])
                width = ada.shape[1] // 32
                y = head.dit[g](xs, f, ada[:, 4 * g * width:(4 * g + 4) * width], f"g{g}.")
                tot += float(rel_loss(y, Y[ii].to(dev))) * len(ii)
            return tot / len(idx)
        l0 = eval_loss()
    for it in range(a.iters):
        ii = torch.randint(0, len(X), (a.bs,)); k_ = stp[ii]
        xs = X[ii].float().to(dev); f = feats[smp[ii]].to(dev)
        ada = torch.cat([getattr(head, f"ada_{int(k)}") for k in k_]); width = ada.shape[1] // 32
        y = head.dit[g](xs, f, ada[:, 4 * g * width:(4 * g + 4) * width], f"g{g}.")
        loss = rel_loss(y, Y[ii].to(dev))
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
    for p in params: p.requires_grad_(False)
    for n in names:
        if isinstance(qat_s[n], torch.nn.Parameter): qat_s[n] = qat_s[n].detach().abs().clamp_min(1e-12)
    with torch.no_grad():
        l1 = eval_loss()
        flips = {n: int((torch.round(mods[n].weight / qat_s[n]).clamp(-G.QMAX[0], G.QMAX[0]) != torch.round(W0[n] / qat_s[n]).clamp(-G.QMAX[0], G.QMAX[0])).sum()) for n in names}
        W.update({n: mods[n].weight.detach().clone() for n in names})
    print(f"graph {g}: loss {l0:.5f} -> {l1:.5f}  ({time.time() - t0:.0f}s, codes changed {sum(flips.values())} of "
          f"{sum(W0[n].numel() for n in names)})", flush=True)
    log["graphs"].append(dict(g=g, loss0=l0, loss1=l1, flips=sum(flips.values())))

CTX.qat = qat_s; set_weights(W); scheme()
after = B.evaluate("R7 model, after QAT (held-out)")
CTX.qat = {}; CTX.frozen_w = {}; CTX.act = {}; CTX.act_default = None
set_weights(W0); CTX.qat = qat_s; B.scheme(); B.evaluate("  GPTQ weights, BF16 activations (held-out)")
set_weights(W); B.scheme(); B.evaluate("  QAT weights, BF16 activations (held-out)")
log["after"] = after
json.dump(log, open(out / "qat_log.json", "w"), indent=1)

# ------------------------------------------------------------------ deployment codes
for g, grp in enumerate(GROUPS):
    st, dy = {}, {}
    zq = np.load(f"{R}/{'r6' if g in R6G else 'r7'}_{grp}/q4.npz")
    for n in [n for n in kinds if n.startswith(f"dit.{g}.")]:
        b, r = int(n.split(".")[3]), n.split(".")[-1]
        q4 = torch.round(W[n][:, :, 0, 0] / qat_s[n][:, :, 0, 0]).clamp(-G.QMAX[0], G.QMAX[0]).to(torch.int8).cpu().numpy()
        if kinds[n] == "static":
            st[f"b{b}.{r}.q4"] = q4; st[f"b{b}.{r}.j"] = zq[f"b{b}.{r}.j"] if a.bits == 4 else np.zeros(q4.shape[0], np.int32)
        else:
            dy[f"b{b}.{r}.q4"] = q4; dy[f"b{b}.{r}.s4"] = qat_s[n][:, 0, 0, 0].cpu().numpy().astype(np.float32)
            if a.bias: dy[f"b{b}.{r}.bias"] = mods[n].bias.detach().cpu().numpy().astype(np.float32)
    np.savez(out / f"{grp}.static.npz", **st); np.savez(out / f"{grp}.dyn.npz", **dy)
print("QAT_DONE", out, flush=True)
