"""Back-end graph overlays for the mixed GR00T DiT shard (applied to the n2a vertex graph before layout).

gelu_table(vs, role, say, ideal)   each f1 -> [8-op INT8 GELU chain] -> f2 becomes f1 -> one 256-entry table -> f2.
                                   With `ideal`, the table holds GELU of the value each code stands for (exact);
                                   without, the chain evaluated on all 256 codes (inherits its error: up to 6 codes).
dump_grid(vs, role, path, say)     save, per conv, the INT8 codes, per-channel shifts and bias (the INT4 grid source).
int4(vs, role, npz, roles, say)    static convs: swap the weights for INT4 codes on that grid (GPTQ / QAT):
                                   weights q4 (int4 storage), shift -= j, bias redone for the new weights.
dyn_int4(vs, role, roles, say, npz)  dynamic convs (BF16 in/out, per-token 8-bit input): INT4 codes + per-row step.
int8_codes(vs, role, npz, static_roles, dyn_roles, say)  the same for INT8 codes (INT8-weight variant).
export_now(...)                    run the final graph on eval samples; export parameters + reference outputs
                                   (for harness/real.py and harness/shard_check.py).
"""
import numpy as np
from mlc.operator import constructors as cu
from mlc.compiler.model_graph.operator import MLAModelEvaluateInfo

tname = lambda v: type(v.operator).__name__


def consumers(vs, target):
    return [v for v in vs.values() if any(i is target for i in v.inputs)]


def _gelu_tanh(x):
    return 0.5 * x * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (x + 0.044715 * x ** 3)))


def ideal_gelu_codes(x_vertex, f2_vertex, oq, onnx_weights, key_f2, say):
    """The GELU table as it should be: for every f1 output code, GELU of the value it stands for, expressed in
    f2's input quantization.  f1 output step and zero point come from the quantized graph description; f2's input
    step is (f2 output step) / (weight-grid base), the base recovered from float weights vs INT8 codes."""
    sc1, zp1 = oq[x_vertex.name]
    sc2, _ = oq[f2_vertex.name]
    q8 = np.asarray(f2_vertex.inputs[1].operator._tensor)[0, 0, 0].T.astype(np.float64)       # [out, in]
    W = onnx_weights[key_f2].astype(np.float64)
    shift = np.asarray(f2_vertex.operator._requantization.narrowing.shift).astype(np.float64).reshape(-1)
    s8 = (W * q8).sum(1) / np.maximum((q8 * q8).sum(1), 1e-9)
    base = float(np.median(s8 * 2.0 ** shift))                                                 # = s_out / s_in
    s_g = (1.0 / sc2) / base
    zp_g = float(f2_vertex.operator.ifm_zero_point)
    c = np.arange(-128, 128, dtype=np.float64)
    t = np.clip(np.rint(_gelu_tanh((c - zp1) / sc1) / s_g + zp_g), -128, 127).astype(np.int8)
    return t, dict(f1_step=1.0 / sc1, f1_zp=zp1, gelu_step=s_g, gelu_zp=zp_g, x_lo=(-128 - zp1) / sc1, x_hi=(127 - zp1) / sc1)


def gelu_table(vs, role, say, ideal=None):
    """ideal = (oq, onnx_weights): build the table from the exact function instead of the INT8 chain."""
    blocks = sorted({b for b, r in role.values()})
    by = {(b, r): n for n, (b, r) in role.items()}
    info = MLAModelEvaluateInfo()
    for b in blocks:
        x, f2 = vs[by[(b, "f1")]], vs[by[(b, "f2")]]
        last = f2.inputs[0]; cast = None
        if tname(last) == "RequantizationOperator" and last.tensor_shape.dtype.name != "INT8":   # dynamic FF2 (recipe R6)
            cast = last; last = cast.inputs[0]
        assert x.tensor_shape.dtype.name == "INT8" and last.tensor_shape.dtype.name == "INT8", (x.tensor_shape, last.tensor_shape)
        chain, todo = set(), [last]
        while todo:
            v = todo.pop()
            if v is x or v in chain: continue
            chain.add(v); todo.extend(v.inputs)
        outside = [v for v in vs.values() if v not in chain and any(i in chain for i in v.inputs)]
        assert outside == [cast or f2], [v.name for v in outside]
        udf = [v for v in chain if tname(v) == "UDFOperator"]
        assert len(udf) == 1, [v.name for v in udf]
        table_o = udf[0].inputs[1]
        tshape = np.asarray(table_o.operator.compute([], {}, info)).shape      # as the operator publishes it

        def evaluate(codes):
            memo = {x: codes}

            def val(v):
                if v in memo: return memo[v]
                if tname(v) == "ConstantOperator":
                    out = np.asarray(v.operator.compute([], {}, info))
                elif not any(reaches_x(i) for i in v.inputs):       # constant sub-expression (cast / broadcast of a constant)
                    ins = [val(i) for i in v.inputs]
                    if tname(v) == "BroadcastOperator":
                        out = ins[0]
                    else:
                        want = v.operator.operandShape[0].shape
                        full = [np.broadcast_to(a.reshape(-1)[:1].reshape((1,) * len(want)), want)[None].copy()
                                if a.size == 1 or (a.reshape(-1) == a.reshape(-1)[0]).all() else a for a in ins]
                        out = np.asarray(v.operator.compute(full, {}, info))
                    flat = out.reshape(-1)
                    assert flat.size == 1 or (flat == flat[0]).all() or v is table_o, v.name
                    if v is not table_o: out = flat[:1].reshape((1,) * out.ndim)
                else:
                    out = np.asarray(v.operator.compute([val(i) for i in v.inputs], {}, info))
                memo[v] = out
                return out
            return val(last)

        reach = {}

        def reaches_x(v):
            if v not in reach:
                reach[v] = v is x or any(reaches_x(i) for i in v.inputs)
            return reach[v]

        codes = np.arange(-128, 128, dtype=np.int16).astype(np.int8).reshape(1, 1, 1, 256)
        sg = evaluate(codes).ravel()
        assert sg.dtype == np.int8 and sg.size == 256, (sg.dtype, sg.shape)
        rev = evaluate(codes[:, :, :, ::-1].copy()).ravel()[::-1]
        assert np.array_equal(rev, sg)
        fits = []
        for label, arr in (("signed", sg), ("bits", np.roll(sg, 128))):
            tab = cu.constant_vertex(table_o.tensor_shape.tensor_type, arr.reshape(tshape).copy(), name=f"MLA_0/groot_gelu_lut_{b}")
            q = cu.udf_vertex_table(x, tab, name=f"MLA_0/groot_gelu_table_{b}")
            if np.array_equal(np.asarray(q.operator.compute([codes, arr.reshape(tshape)], {}, info)).ravel(), sg):
                fits.append((label, q))
        assert len(fits) == 1, [f[0] for f in fits]
        order, q = fits[0]
        if ideal is not None:
            oq, onnx_w = ideal
            if cast is not None:     # table output = the cast's INT8 domain; recover (step, zero point) by evaluating the cast
                sc1, zp1 = oq[x.name]
                shp = tuple(cast.operator.operandShape[0].shape)
                probe = np.zeros((1,) + shp, dtype=np.int8); flat = probe.reshape(-1); flat[0], flat[1] = 0, 100
                yv = np.asarray(cast.operator.compute([probe], {}, info), dtype=np.float64).reshape(-1)[:2]
                rq = cast.operator.requantization            # FloatRequantization int -> bf16: value = (code - zp) / sc * 2^-shift
                sc_c = float(np.asarray(rq.sc_correction).reshape(-1)[0]); zp_g = float(rq.zp_correction)
                sh = float(np.asarray(getattr(rq, "shift", 0)).reshape(-1)[0]); s_g = 2.0 ** -sh / sc_c
                pred = np.array([(0 - zp_g) * s_g, (100 - zp_g) * s_g])
                assert np.all(np.abs(pred - yv) <= np.abs(yv) * 2.0 ** -7 + 1e-6), ("cast formula mismatch", pred.tolist(), yv.tolist(), sc_c, zp_g, sh)
                cc = np.arange(-128, 128, dtype=np.float64)
                t = np.clip(np.rint(_gelu_tanh((cc - zp1) / sc1) / s_g + zp_g), -128, 127).astype(np.int8)
                info_d = dict(f1_step=1.0 / sc1, f1_zp=zp1, gelu_step=s_g, gelu_zp=zp_g, cast_probe=[float(v) for v in yv])
            else:
                t, info_d = ideal_gelu_codes(x, f2, oq, onnx_w, f"blocks.{b}.ff.f2.weight", say)
            d = np.abs(t.astype(np.int32) - sg.astype(np.int32))
            say(f"gelu block {b}: ideal table vs INT8 chain: mean |diff| {d.mean():.2f} codes, max {d.max()}; {info_d}")
            assert d.mean() < 3.0, "ideal GELU table is far from the chain: scale recovery is wrong"
            arr = t if order == "signed" else np.roll(t, 128)
            tab = cu.constant_vertex(table_o.tensor_shape.tensor_type, arr.reshape(tshape).copy(), name=f"MLA_0/groot_gelu_lut_{b}")
            q = cu.udf_vertex_table(x, tab, name=f"MLA_0/groot_gelu_table_{b}")
            sg = t
        assert q.tensor_shape == last.tensor_shape, (q.tensor_shape, last.tensor_shape)
        (cast or f2).update_inputs([q if k is last else k for k in (cast or f2).inputs])
        for v in chain: vs.pop(v.name, None)
        vs[q.name] = q
        GELU_TABLES[b] = sg.copy()
        say(f"gelu table block {b}: replaced {len(chain)} vertices, table order {order}, codes {sg.min()}..{sg.max()}")


def dump_grid(vs, role, path, say):
    out = {}
    for n, (b, r) in role.items():
        v = vs[n]; op = v.operator
        key = f"b{b}.{r}"
        if type(op._requantization).__name__ != "ArithFoldedRequantization":
            say(f"grid dump: {n} ({key}) is not a static conv ({type(op._requantization).__name__}), skipped"); continue
        out[key + ".q8"] = np.asarray(v.inputs[1].operator._tensor)[0, 0, 0].T.copy()          # [out, in]
        out[key + ".shift"] = np.asarray(op._requantization.narrowing.shift).astype(np.int32).reshape(-1)
        out[key + ".bias"] = np.asarray(v.inputs[2].operator._tensor).reshape(-1).astype(np.int64)
        out[key + ".zp"] = np.array([op.ifm_zero_point, op.ofm_zero_point], dtype=np.int32)
        assert type(op._requantization).__name__ == "ArithFoldedRequantization" and not op._tflite_requant, n
    np.savez(path, **out)
    say(f"grid dump: {len(role)} convs -> {path}")


def int4(vs, role, npz_path, roles, say):
    from ml_kernels.types import int4 as int4_t
    from ml_kernels.requantization import ArithFoldedRequantization, Narrowing
    z = np.load(npz_path)
    n_done = 0
    for n, (b, r) in sorted(role.items()):
        key = f"b{b}.{r}"
        if r not in roles or key + ".q4" not in z.files: continue
        v = vs[n]; op = v.operator
        x, w, bias = v.inputs
        q4, j = z[key + ".q4"], z[key + ".j"].astype(np.int64)                      # [out, in] int8 codes in [-8, 7]; j [out]
        w8 = np.asarray(w.operator._tensor)
        assert q4.shape == w8[0, 0, 0].T.shape and q4.min() >= -8 and q4.max() <= 7, (q4.shape, w8.shape)
        sh8 = np.asarray(op._requantization.narrowing.shift).astype(np.int64).reshape(-1)
        assert (sh8 - j >= 0).all(), (n, int((sh8 - j).min()))
        # consistency: the INT4 codes must describe the same weights as the INT8 codes, up to rounding
        err = np.abs(q4.astype(np.float64) * (2.0 ** j)[:, None] - w8[0, 0, 0].T.astype(np.float64))
        w_new = cu.constant_vertex(w.tensor_shape.tensor_type, q4.T[None, None, None].astype(int4_t), name=w.name)
        # The bias carries the input zero-point correction  -zi * sum(w)  computed from the INT8 weights
        # (the kernel accumulates raw input codes).  Undo it, rescale, and redo it for the INT4 weights.
        zi = int(op.ifm_zero_point)
        b8 = np.asarray(bias.operator._tensor).astype(np.int64).reshape(-1)
        sum8 = w8[0, 0, 0].T.astype(np.int64).sum(axis=1)
        sum4 = q4.astype(np.int64).sum(axis=1)
        b4 = (np.rint((b8 + zi * sum8) / (2.0 ** j)).astype(np.int64) - zi * sum4)
        assert np.abs(b4).max() < 2 ** 31
        b4 = b4.astype(np.int32).reshape(np.asarray(bias.operator._tensor).shape)
        b_new = cu.constant_vertex(bias.tensor_shape.tensor_type, b4, name=bias.name)
        nar = op._requantization.narrowing
        shift = np.asarray(nar.shift)
        rq = ArithFoldedRequantization(narrowing=Narrowing((sh8 - j).astype(shift.dtype).reshape(shift.shape), nar.rounding, nar.out_dtype))
        new = cu.conv2d_vertex(op._parameters, x, w_new, b_new, op.ifm_zero_point, op.ofm_zero_point, rq, name=v.name,
                               activation=op.activation, clip_range=op.clip_range, c_block_size=None, reloc_name=op._reloc_name)
        assert new.tensor_shape == v.tensor_shape and new.operator._is_int4_filter
        for c in consumers(vs, v):
            c.update_inputs([new if k is v else k for k in c.inputs])
        vs[n] = new
        n_done += 1
        say(f"int4 {n} ({key}): j {int(j.min())}..{int(j.max())}, |q4 * 2^j - q8| mean {err.mean():.2f} max {err.max():.0f}, shift {int((sh8 - j).min())}..{int((sh8 - j).max())}")
    say(f"int4: converted {n_done} convs")


def dyn_int4(vs, role, roles, say, npz_path=None):
    """Dynamic convs (BF16 in/out, INT8 weights, per-channel float rescale) -> INT4 weights, ungrouped.
    out = acc(q_in * q_w) * s_token * sc + bias, so the float weights are q8 * sc (per output channel).
    New: q4 = round(W / s4), sc = s4 (per output channel). s4 and q4 from npz (b<b>.<r>.q4 / .s4) or RTN."""
    from ml_kernels.types import int4 as int4_t
    from ml_kernels.requantization import Renormalization
    z = np.load(npz_path) if npz_path else None
    n_done = 0
    for n, (b, r) in sorted(role.items()):
        if r not in roles: continue
        v = vs[n]; op = v.operator
        if not getattr(op, "_is_dynamic_quant", False):
            continue
        x, w, bias = v.inputs[:3]
        q8 = np.asarray(w.operator._tensor)[0, 0, 0].T.astype(np.float64)             # [out, in]
        rq = op._requantization
        sc = np.asarray(rq.sc_correction, dtype=np.float64).reshape(-1)
        assert sc.size == q8.shape[0], (n, sc.shape, q8.shape)
        key = f"b{b}.{r}"
        if z is not None and key + ".q4" in z.files:
            q4 = z[key + ".q4"].astype(np.int8); s4 = z[key + ".s4"].astype(np.float64)
        else:
            W = q8 * sc[:, None]
            s4 = np.maximum(np.abs(W).max(1), 1e-30) / 7.0
            q4 = np.clip(np.rint(W / s4[:, None]), -7, 7).astype(np.int8)
        w_new = cu.constant_vertex(w.tensor_shape.tensor_type, q4.T[None, None, None].astype(int4_t), name=w.name)
        if z is not None and key + ".bias" in z.files:          # trained float bias (QAT)
            old_b = np.asarray(bias.operator._tensor)
            bias = cu.constant_vertex(bias.tensor_shape.tensor_type, z[key + ".bias"].astype(old_b.dtype).reshape(old_b.shape), name=bias.name)
        rq_new = Renormalization(sc_correction=s4.astype(np.asarray(rq.sc_correction).dtype).reshape(np.asarray(rq.sc_correction).shape), narrowing=rq.narrowing)
        new = cu.conv2d_vertex(op._parameters, x, w_new, bias, op.ifm_zero_point, op.ofm_zero_point, rq_new, name=v.name,
                               activation=op.activation, clip_range=op.clip_range, c_block_size=None, reloc_name=op._reloc_name)
        assert new.tensor_shape == v.tensor_shape and new.operator._is_int4_filter and new.operator._is_dynamic_quant
        for c in consumers(vs, v):
            c.update_inputs([new if k is v else k for k in c.inputs])
        vs[n] = new; n_done += 1
    say(f"dyn_int4: converted {n_done} dynamic convs ({'GPTQ codes' if z is not None else 'RTN'})")


def int8_codes(vs, role, npz_path, static_roles, dyn_roles, say):
    """Trained INT8 codes (QAT --bits 8). Static convs: same per-row shift, new codes, bias keeps the -zi*sum(w) term
    consistent. Dynamic convs: new codes and per-row step (Renormalization sc_correction)."""
    from ml_kernels.requantization import Renormalization
    z = np.load(npz_path); n_s = n_d = 0
    for n, (b, r) in sorted(role.items()):
        key = f"b{b}.{r}"
        if key + ".q4" not in z.files: continue
        v = vs[n]; op = v.operator; x, w, bias = v.inputs[:3]
        q = z[key + ".q4"].astype(np.int8)                                      # [out, in]
        w_old = np.asarray(w.operator._tensor)
        assert q.shape == w_old[0, 0, 0].T.shape, (n, q.shape, w_old.shape)
        w_new = cu.constant_vertex(w.tensor_shape.tensor_type, q.T[None, None, None].astype(np.int8).copy(), name=w.name)
        if getattr(op, "_is_dynamic_quant", False):
            if r not in dyn_roles: continue
            rq = op._requantization; sc_old = np.asarray(rq.sc_correction)
            rq_new = Renormalization(sc_correction=z[key + ".s4"].astype(sc_old.dtype).reshape(sc_old.shape), narrowing=rq.narrowing)
            new = cu.conv2d_vertex(op._parameters, x, w_new, bias, op.ifm_zero_point, op.ofm_zero_point, rq_new, name=v.name,
                                   activation=op.activation, clip_range=op.clip_range, c_block_size=op.c_block_size, reloc_name=op._reloc_name)
            n_d += 1
        else:
            if r not in static_roles: continue
            zi = int(op.ifm_zero_point)
            b8 = np.asarray(bias.operator._tensor).astype(np.int64)
            dsum = w_old[0, 0, 0].T.astype(np.int64).sum(axis=1) - q.astype(np.int64).sum(axis=1)
            b_new = cu.constant_vertex(bias.tensor_shape.tensor_type, (b8.reshape(-1) + zi * dsum).astype(np.int32).reshape(b8.shape), name=bias.name)
            new = cu.conv2d_vertex(op._parameters, x, w_new, b_new, op.ifm_zero_point, op.ofm_zero_point, op._requantization, name=v.name,
                                   activation=op.activation, clip_range=op.clip_range, c_block_size=op.c_block_size, reloc_name=op._reloc_name)
            n_s += 1
        assert new.tensor_shape == v.tensor_shape
        for c in consumers(vs, v):
            c.update_inputs([new if k is v else k for k in c.inputs])
        vs[n] = new
    say(f"int8 codes: {n_s} static, {n_d} dynamic convs replaced")


# ----------------------------------------------------------------------------- export for the accuracy harness
GELU_TABLES = {}


def export_now(mgr, role, eval_npz, out_path, n_samples, say):
    """Run real inputs through the final graph with the back end's reference evaluator (the bit-exact model of
    the ELF) and save the output plus every conv's parameters and codes."""
    import re
    import mlc.compiler.model_graph.evaluate as ev
    orig = ev.evaluate_model
    if True:
        try:
            z = np.load(eval_npz)
            ph = [v for v in mgr.inputs]
            def ph_key(v):
                for val in vars(v.operator).values():
                    if type(val).__name__ in ("PlaceholderName", "str") and val: return val
                raise RuntimeError(f"no placeholder name on {v.name}: {vars(v.operator)}")
            ph = sorted(ph, key=lambda v: [int(t) for t in re.findall(r"\d+", v.name)])
            keys = [ph_key(v) for v in ph]
            placeholder_values = {k: np.zeros((1,) + tuple(v.tensor_shape.shape), dtype=v.tensor_shape.dtype.np_dtype) for k, v in zip(keys, ph)}
            say("placeholders:", [(v.name, repr(k), tuple(v.tensor_shape.shape), str(v.tensor_shape.dtype)) for k, v in zip(keys, ph)])
            names = [n for n in z.files if n != "output"]
            if "backbone_features" in names:
                order = ["backbone_features"]
            else:
                order = ["hidden"] + [n for n in names if n.startswith("ada_")] + [f"/blocks.{b}/attn/{t}/Conv_output_0" for b in (0, 2) for t in ("k", "v")]
            assert len(order) == len(keys), (order, keys)
            outs, saved = [], {}
            for i in range(n_samples):
                vals = {}
                for k, nm in zip(keys, order):
                    ref = np.asarray(placeholder_values[k])
                    x = z[nm][i]                                        # (1, C, H, W)
                    x = np.transpose(x, (0, 2, 3, 1)).astype(np.float32)   # NHWC
                    assert x.size == ref.size, (nm, x.shape, ref.shape)
                    vals[k] = x.reshape(ref.shape).astype(ref.dtype)
                vo = {}
                res = orig(mgr, vals, keep_intermediates=True, vertex_outputs=vo)
                out = np.asarray(res[0] if isinstance(res, (list, tuple)) else res).astype(np.float32)
                outs.append(out)
                if i == 0:
                    say("evaluated sample 0: output", out.shape, "captured", len(vo), "vertex outputs")
                    vs = {}
                    todo = list(mgr.outputs)
                    while todo:
                        v = todo.pop()
                        if v.name in vs: continue
                        vs[v.name] = v; todo.extend(v.inputs)
                    for n, (b, r) in role.items():
                        v = vs[n]; op = v.operator; key = f"b{b}.{r}"
                        saved[key + ".w"] = np.asarray(v.inputs[1].operator._tensor)[0, 0, 0].T.astype(np.int8)
                        if getattr(op, "_is_dynamic_quant", False):      # BF16 in/out, run-time input scale, per-channel float rescale
                            saved[key + ".dyn"] = np.array([1], dtype=np.int32)
                            saved[key + ".sc"] = np.asarray(op._requantization.sc_correction, dtype=np.float64).reshape(-1)
                            saved[key + ".fbias"] = np.asarray(v.inputs[2].operator._tensor, dtype=np.float64).reshape(-1)
                            saved[key + ".xf"] = np.asarray(vo[v.inputs[0].name]).astype(np.float32).reshape(-1, saved[key + ".w"].shape[1])
                            saved[key + ".yf"] = np.asarray(vo[n]).astype(np.float32).reshape(-1, saved[key + ".w"].shape[0])
                            continue
                        saved[key + ".bias"] = np.asarray(v.inputs[2].operator._tensor).reshape(-1).astype(np.int64)
                        saved[key + ".shift"] = np.asarray(op._requantization.narrowing.shift).astype(np.int32).reshape(-1)
                        saved[key + ".zp"] = np.array([op.ifm_zero_point, op.ofm_zero_point], dtype=np.int32)
                        saved[key + ".obits"] = np.array([np.dtype(op._requantization.narrowing.out_dtype).itemsize * 8], dtype=np.int32)
                        saved[key + ".x"] = np.asarray(vo[v.inputs[0].name]).reshape(-1, saved[key + ".w"].shape[1]).astype(np.int8)
                        saved[key + ".y"] = np.asarray(vo[n]).reshape(-1, saved[key + ".w"].shape[0]).astype(np.int16)
                        src = v.inputs[0]
                        if tname(src) == "RequantizationOperator":
                            rq = src.operator.requantization
                            saved[key + ".in_cast"] = np.array([float(np.asarray(rq.sc_correction).reshape(-1)[0]), float(rq.zp_correction)])
                            saved[key + ".in_x"] = np.asarray(vo[src.inputs[0].name]).astype(np.float32).reshape(saved[key + ".x"].shape)
                        cons = consumers(vs, v)
                        if len(cons) == 1 and tname(cons[0]) == "RequantizationOperator":
                            rq = cons[0].operator.requantization
                            saved[key + ".out_cast"] = np.array([float(np.asarray(rq.sc_correction).reshape(-1)[0]), float(rq.zp_correction),
                                                                 float(np.asarray(getattr(rq, "shift", 0)).reshape(-1)[0])])
                            saved[key + ".out_y"] = np.asarray(vo[cons[0].name]).astype(np.float32).reshape(saved[key + ".y"].shape)
                    for b, t in GELU_TABLES.items():
                        saved[f"b{b}.gelu"] = t
            saved["out"] = np.stack(outs)
            saved["ref"] = z["output"][:n_samples] if "output" in z.files else np.zeros(0)
            np.savez(out_path, **saved)
            say(f"export: {n_samples} samples, {len(saved)} arrays -> {out_path}")
        except BaseException:
            import traceback
            say("EXPORT ERROR", traceback.format_exc())
