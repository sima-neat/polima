"""smooth_kv.py <out dir> [alpha=0.5]: SmoothQuant between VL-prep and the 16 K/V producers.
VL-prep gets a final per-channel multiply by 1/s; every K/V conv gets its input columns multiplied by s, so the float
model is unchanged while the K/V graphs' per-token 8-bit input quantization sees balanced channels.
s_c = max|X_c|^a / max|W_c|^(1-a) over the 64 calibration observations' features and all 32 K/V convs.
Reads $GROOT_GRAPHS/{vl_prep,dit_XX_YY_text,dit_XX_YY_image}.onnx, $GROOT_PKG/sima_calib/dit_00_03.npz and
$GROOT_WORK/cal/vl_prep.cal.npz (harness/make_cal.py); writes the modified ONNX, cal/{kv,vl_prep}.cal.npz and smooth_s.npy."""
import os
import shutil
import sys
from pathlib import Path
import numpy as np, onnx
from onnx import numpy_helper, helper
out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True); alpha = float(sys.argv[2]) if len(sys.argv) > 2 else 0.5
GRAPHS, PKG, WORK = (Path(os.environ[k]) for k in ("GROOT_GRAPHS", "GROOT_PKG", "GROOT_WORK"))
paths = {f"dit_{4 * i:02d}_{4 * i + 3:02d}_{kind}": GRAPHS / f"dit_{4 * i:02d}_{4 * i + 3:02d}_{kind}.onnx"
         for i in range(8) for kind in ("text", "image")}
F = np.load(PKG / "sima_calib/dit_00_03.npz")["features"].astype(np.float32)   # [64,1,2048,1,144]
xmax = np.abs(F).max(axis=(0, 1, 3, 4))
wmax = np.zeros(2048, np.float32)
models = {}
for n, p in paths.items():
    m = onnx.load(p); models[n] = m
    for init in m.graph.initializer:
        a = numpy_helper.to_array(init)
        if a.ndim == 4 and a.shape[1] == 2048: wmax = np.maximum(wmax, np.abs(a).max(axis=(0, 2, 3)))
s = (np.maximum(xmax, 1e-5) ** alpha) / (np.maximum(wmax, 1e-8) ** (1 - alpha))
s = s / np.exp(np.mean(np.log(s)))                     # geometric mean 1: keeps magnitudes in a familiar range
print(f"features max {xmax.max():.1f} (median {np.median(xmax):.2f}); after smoothing max {np.max(xmax / s):.2f} median {np.median(xmax / s):.2f}; s range {s.min():.3f}..{s.max():.3f}")
for n, m in models.items():
    k = 0
    for init in m.graph.initializer:
        a = numpy_helper.to_array(init)
        if a.ndim == 4 and a.shape[1] == 2048:
            init.CopyFrom(numpy_helper.from_array((a * s[None, :, None, None]).astype(a.dtype), init.name)); k += 1
    assert k == 2, (n, k)
    onnx.save(m, out / f"{n}.onnx")
vl = onnx.load(GRAPHS / "vl_prep.onnx"); g = vl.graph
o = g.output[0].name; pre = o + ".unsmoothed"
for nd in g.node:
    nd.output[:] = [pre if t == o else t for t in nd.output]
g.initializer.append(numpy_helper.from_array((1.0 / s).astype(np.float32).reshape(1, 2048, 1, 1), "vl_smooth_inv_s"))
g.node.append(helper.make_node("Mul", [pre, "vl_smooth_inv_s"], [o], name="vl_smooth_mul"))
onnx.checker.check_model(vl); onnx.save(vl, out / "vl_prep.onnx")
cal = out / "cal"; cal.mkdir(exist_ok=True)
np.savez(cal / "kv.cal.npz", features=F[:48] / s[None, None, :, None, None])
shutil.copy(WORK / "cal/vl_prep.cal.npz", cal / "vl_prep.cal.npz")
np.save(out / "smooth_s.npy", s)
print("SMOOTH_DONE", out)
