"""shard_check.py <qat dir> <graph> <export.npz> <eval.npz> [r6]: one deployed shard vs the harness model of it.

Compares, on the eval inputs (teacher's graph input + K/V of the float model): the back-end's bit-exact reference
output of the compiled shard, the harness model of that shard (same INT4 codes, deployed quantizer parameters), and
the float graph. Error = |a - b| / std of the teacher token (what the next LayerNorm sees), RMS over tokens and channels."""
import json, os, re, sys
import numpy as np, torch
from groot_head import CTX
import taps as C5
import real

Q, g, exp, ev = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4]; r6 = len(sys.argv) > 5
R = os.environ["GROOT_WORK"]; dev = C5.dev
grp = f"dit_{4 * g:02d}_{4 * g + 3:02d}"; rc = "r6" if r6 else "r7"
B = C5.Bench(); head = B.head; mods = dict(head.named_modules())
zg, zs, zd = np.load(f"{R}/{rc}_{grp}/grid.npz"), np.load(f"{Q}/{grp}.static.npz"), np.load(f"{Q}/{grp}.dyn.npz")
with torch.no_grad():
    for b in range(4):
        for r in ("q", "k", "v", "f1", "o", "f2"):
            name = f"dit.{g}.blocks.{b}.{'ff' if r in ('f1', 'f2') else 'attn'}.{r}"; key = f"b{b}.{r}"
            if key + ".s4" in zd.files:
                w = torch.from_numpy(zd[key + ".q4"]).float() * torch.from_numpy(zd[key + ".s4"]).float()[:, None]
            elif key + ".q4" in zs.files:
                W = mods[name].weight[:, :, 0, 0].double()
                q8 = torch.from_numpy(zg[key + ".q8"]).to(dev).double(); sh = torch.from_numpy(zg[key + ".shift"]).to(dev).double()
                med = ((W * q8).sum(1) / (q8 * q8).sum(1).clamp_min(1e-9) * 2 ** sh).median()
                s4 = (med * 2 ** (torch.from_numpy(zs[key + ".j"]).to(dev).double() - sh)).float()
                w = torch.from_numpy(zs[key + ".q4"]).to(dev).float() * s4[:, None]
            else:
                continue
            mods[name].weight.copy_(w.to(dev)[:, :, None, None])
CTX.frozen_w = {}; CTX.wgt = {}; CTX.wgt_default = None; CTX.act = {}; CTX.act_default = None
B.observe(1)
L = {l["name"]: l for l in json.load(open(f"{R}/{rc}_{grp}/quantized/{grp}_core/{grp}_core.sima.json"))["modelTopology"]["model_config"]["config"]["layers"]}
FIX = {}
for n, l in L.items():
    m = [re.search(r"/blocks\.(\d+)/(attn/q|attn/k|attn/v|ff/f1|ff/f2)/Conv$", x) for x in l["config"].get("Source names", [])]; m = [x for x in m if x]
    if not m or not n.startswith("MLA_0/conv2d_add"): continue
    b, r = int(m[0][1]), m[0][2].split("/")[1]; c = l["config"]; pre = f"g{g}.b{b}."; src = L[l["inbound_nodes"][0][0][0]]["config"]
    if r in ("q", "k", "v", "f1") and not c.get("per_token_quant", False):
        FIX[pre + ("n3" if r == "f1" else "adaln")] = {"kind": "fixed", "sc": float(src["channel_params"][0][0]), "zp": float(src["channel_params"][0][1])}
        FIX[pre + r] = {"kind": "fixed", "sc": float(c["scale"]) * (48 ** 0.5 if r == "q" else 1.0), "zp": float(c["zero_point"])}
    if r == "f2" and "channel_params" in src:
        FIX[pre + "gelu"] = {"kind": "fixed", "sc": float(src["channel_params"][0][0]), "zp": float(src["channel_params"][0][1])}
    if c.get("per_token_quant", False):
        FIX[pre + {"q": "adaln", "k": "adaln", "v": "adaln", "o": "av", "f2": "gelu_dyn", "f1": "n3"}[r]] = {"kind": "dyn_token", "bits": 8}
print("quantizers:", {k: (v["kind"], round(v.get("sc", 0), 3), v.get("zp")) for k, v in sorted(FIX.items())})
z, e = np.load(exp), np.load(ev); n = z["out"].shape[0]
t = lambda x: torch.from_numpy(np.asarray(x)).float().to(dev)
name = f"{4 * g:02d}_{4 * g + 3:02d}"; dummy = torch.zeros(1, 2048, 1, 144, device=dev)


def err(a, b, ref):
    sd = ref.std(dim=1, keepdim=True).clamp_min(1e-3); return float((((a - b) / sd) ** 2).mean().sqrt())


rows = []
for i in range(n):
    hid, ada = t(e["hidden"][i]), t(e[f"ada_{name}"][i])
    for b in (0, 2):
        real.KV[f"g{g}.b{b}."] = (t(e[f"/blocks.{b}/attn/k/Conv_output_0"][i]), t(e[f"/blocks.{b}/attn/v/Conv_output_0"][i]))
    with torch.no_grad():
        CTX.mode = "float"; flt = head.dit[g](hid, dummy, ada, f"g{g}.")
        CTX.mode = "quant"; CTX.act_default = {"kind": "bf16"}; CTX.act = dict(FIX)
        for nm in B.names(["res1", "res2"]): CTX.act[nm] = {"kind": "bf16"}
        mdl = head.dit[g](hid, dummy, ada, f"g{g}.")
    be = t(z["out"][i].reshape(41, 1536).T.copy())[None, :, None, :]
    teacher = t(e["output"][i]); branch = teacher - hid
    rows.append([err(be, teacher, teacher), err(mdl, teacher, teacher), err(be, mdl, teacher), err(flt, teacher, teacher),
                 float((be - teacher).norm() / branch.norm()), float((mdl - teacher).norm() / branch.norm())])
r_ = np.mean(rows, axis=0)
print(f"graph {g}: normalized RMS error  board-reference vs float {r_[0]:.4f} | harness model vs float {r_[1]:.4f} | board-reference vs harness model {r_[2]:.4f} | float check {r_[3]:.1e}")
print(f"           error relative to the graph's own update (output - input): board-reference {r_[4]:.3f}, harness model {r_[5]:.3f}")
print("SHARD_CHECK_DONE")
