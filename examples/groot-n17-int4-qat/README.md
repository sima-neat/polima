# GR00T N1.7 action head in 59 ms: INT4 weights with quantization-aware training

This recipe compiles the GR00T N1.7 action head (VL-prep, cross-attention K/V producers, state and action
encoders, the 32-block DiT and the action decoder) for one Modalix MLA with **INT4 DiT weights**, and recovers
the accuracy that INT4 costs with **quantization-aware training (QAT) against the deployed quantizers**. On a
Modalix DevKit, a full request (4 denoising steps, 58 MLA jobs) takes **58.96 ms** instead of 99.3 ms for the
INT8-weight / BF16-activation build, with the same accuracy against the float model.

It was developed on a GR00T N1.7 checkpoint fine-tuned for a 6-joint xArm with gripper (16 actions x 7 values
used, 40 x 132 padded). The scripts are specific to that graph split and those sizes; see [Limits](#limits).
Nothing here is wired into `polima compile` yet.

## Results

Modalix DevKit, eLxr platform 3.0.0, Palette SDK 3.0.0.2, native runner `devkit/bfrun` with 2 jobs in flight.
Latency is the full request (VL-prep to the last Euler update), p50 of 20 requests after 2 warm-ups. Accuracy
is measured on the DevKit over 64 real observations x 4 seeded noise/state inputs (post-VL features injected),
against the float PyTorch model, on the 16 x 7 actions the robot uses (6 joints + gripper).

| Build | Latency p50 | Joint error, mean (median) | Gripper error, mean (max) | Cosine, worst sample |
|---|---:|---|---|---:|
| INT8 weights, BF16 activations (reference build) | 99.3 ms | 0.0018 (0.0018) | 0.0025 (0.116) | 0.99903 |
| **INT4 weights + QAT (this recipe)** | **58.96 ms** | 0.0020 (0.0018) | 0.0023 (0.058) | 0.99969 |
| INT8 weights, same design, no QAT | 78.98 ms | 0.0024 (0.0022) | 0.0032 (0.116) | 0.99878 |
| INT8 weights, same design + QAT | 79.02 ms | 0.0019 (0.0018) | 0.0023 (0.061) | 0.99978 |

Errors are mean absolute differences in normalized action units. For the INT4 build, observations used for
calibration and QAT (0-47) score a joint error of 0.0019 and held-out observations (48-63) 0.0021; the reference
build scores 0.0018 on the held-out ones. On the recorded fixture observation with 32 seeds, joint error is
0.0017 (reference 0.0016) and gripper error 0.0060 (reference 0.0054).

Rerunning the INT4 set with this directory's `devkit/run.sh` gave 58.87 ms p50 and actions bit-identical to the
run in the table. Per request: DiT shards 47.4 ms (32 calls), VL-prep 5.5 ms, K/V producers 3.0 ms, state and
action encoders and decoder 1.5 ms, host work 1.4 ms. One DiT shard simulates at 1.40 M cycles (R7) or 1.57 M
(R6, shard 0); with INT8 weights 2.13 M / 2.31 M. Each +0.1 M cycles per shard adds 3.2 ms per request.

Reproducibility: rebuilding with these scripts from the same inputs gives byte-identical calibration sets,
evaluation inputs, SmoothQuant graphs, VL-prep and K/V producer ELFs, and (from the same QAT codes) DiT shard
ELFs. QAT itself is not bit-reproducible on a GPU; a fresh run of steps 1 to 5 measured 58.84 ms, joint error
0.0020 (median 0.0018), gripper error 0.0024 (max 0.076) and worst cosine 0.99955 on the same 64 x 4 inputs.

## Design

The DiT shards are weight-delivery bound: four transformer blocks per MLA call, 32 calls per request.
INT4 weights halve the bytes to deliver; the rest of the design keeps the error INT4 causes small enough
for QAT to remove.

| Graphs | Weights | Activations |
|---|---|---|
| DiT shards 1-7 (recipe R7) | INT4, one step per output channel | q, k, v, FF1: static INT8 in and out; o, FF2: dynamic (per-token 8-bit input, BF16 out); GELU: one exact 256-entry table; LayerNorm/AdaLN, residual, attention core: BF16 |
| DiT shard 0 (recipe R6) | INT4 | as R7, but q, k, v also dynamic (shard 0 carries most of the error) |
| VL-prep | INT8 | all convs dynamic, front-end equalization, output x 1/s (SmoothQuant, alpha 0.95) |
| 16 K/V producers | INT8, input columns x s | all convs dynamic |
| state encoder, action encoder, action decoder | BF16 | BF16 (unchanged) |

What made the difference, in order of effect:

1. **QAT with the deployed quantizers** (`harness/qat.py --exact`). Graph by graph, the INT4 weights are trained
   with straight-through rounding on the grids the compiled graph uses (static convs: the compiler's power-of-two
   steps; dynamic convs: free per-row steps), with the activation quantizers read from the quantized graph
   (`.sima.json`), towards the float graph's output on the same input. Together with recipe R6 for shard 0,
   joint error on the 32 fixture seeds went from 0.0043 (GPTQ only) to 0.0023.
2. **SmoothQuant across the VL-prep to K/V edge** (`compile/smooth_kv.py`). A few outlier channels of the VL
   features take most of the K/V producers' per-token 8-bit input range. Folding s = max|X|^a / max|W|^(1-a) into
   VL-prep's output and the K/V weight columns halves the gripper error. Front-end equalization cannot do this:
   it only folds into an op before the conv, and the K/V producers' input is a graph input.
3. **An exact GELU table** (`compile/overlays.py gelu_table`, `--gelu-ideal`). The compiler's INT8 GELU op chain is
   off by up to 6 codes near x = 0..1.5; one table built from the function replaces the chain.
4. **INT4 codes deployed bit-exactly** (`compile/overlays.py int4 / dyn_int4`). The compiler has no static-INT8-input
   INT4-weight mode, so the INT8 conv's weights are swapped for INT4 codes in the back end; the conv bias holds
   -zi x sum(w) and is redone for the new weights.
5. **A native runner** (`devkit/bfrun.cpp`): graph-to-graph edges stay in device buffers, per-step constants are
   uploaded once, 2 jobs in flight; 1.4 ms of host time per request. Its actions are bit-identical to the
   reference Python runner's.

Limits found on SDK 3.0.0.2: a static INT8 conv cannot write 16-bit or BF16 output; a cast cannot take INT32 input;
dynamic q/k/v makes the attention head split 10x more expensive (layout 3x16 instead of 21x3); merged K/V graphs
are split into two MLA segments. The remaining error is INT4 rounding spread over all layers (INT8 for any single
group of convs gains at most 0.00002). The MLA's BF16 LayerNorm, softmax and per-token quantization add about
0.001 over the harness model for every build, the reference included.

## Inputs

| Variable | Contents |
|---|---|
| `GROOT_PKG` | The action-head package: `sima_onnx/onnx/{state_enc,action_in,action_out,dit_XX_YY}.onnx` (float, one per 4-block shard), `sima_onnx/tables/{tau,ada,out}_<step>.npy` (per-step timestep tables), `sima_onnx/fixtures/vl_prep.npz` (one recorded VL-prep input and output), `sima_calib/dit_00_03.npz` (`features`: post-VL features of 64 real observations, `[64, 1, 2048, 1, 144]`) |
| `GROOT_GRAPHS` | The graphs the MLA build uses: `vl_prep.onnx`; per shard `dit_XX_YY_core.onnx` (the 4 blocks with the cross-attention K/V projections removed; inputs `hidden`, `adaXX_YY`, the four headed K/V tensors) and `dit_XX_YY_text.onnx` / `dit_XX_YY_image.onnx` (the K/V producers of the shard's blocks 0 and 2). Optional `dit_XX_YY_core.sima.json`, else `compile/reference.sh` makes it |
| `GROOT_DELIVERED` | The BF16-boundary runner package of the reference build: `catalog.json` (`xarm6.bf16.persistent.v1`), `support_elf/{vl_prep,state_enc,action_in,action_out}.elf`, `kv_elf/dit_XX_YY_{core,text,image}.elf`, `data/fixtures/chain.npz`, `data/tables/` |

`XX_YY` runs over `00_03, 04_07, ..., 28_31`. The state encoder, action encoder and action decoder ELFs are taken
from the reference package unchanged.

## Requirements

- A Linux x86_64 build host with Palette SDK 3.0.0.2's ModelSDK (`MODEL_COMPILER`) and this PoLiMa checkout
  (the build imports `polima.compile.tensor`).
- A CUDA GPU host with PyTorch, `onnx` and `numpy` (`TORCH_PYTHON`) sharing `GROOT_WORK` with the build host.
  Training takes one to two minutes per shard on one current GPU.
- A Modalix DevKit with `g++`, `python3` + `numpy`, `libMLArt` and the MLArt headers (`<simaai/gst-api.h>`).

## Steps

```bash
cp config.example.sh config.sh       # fill in the paths
source config.sh
H=$PWD/harness C=$PWD/compile

# 1. calibration, evaluation inputs and float references (GPU host)
cd $H
$TORCH_PYTHON make_cal.py $GROOT_WORK/cal 16              # dit_XX_YY_core.{cal,eval}.npz, vl_prep.cal.npz
$TORCH_PYTHON board_inputs.py $GROOT_WORK/board32         # 32 seeded fixture requests + float actions
$TORCH_PYTHON board_obs.py $GROOT_WORK/board_obs          # 64 observations x 4 seeds + float actions

# 2. DiT shards: quantize (R6 for shard 0, R7 for the rest), dump the INT8 grids, GPTQ to INT4 on them
$C/reference.sh                                           # only if GROOT_GRAPHS has no dit_XX_YY_core.sima.json
$C/prepare_shards.sh dit_00_03
$TORCH_PYTHON free_gptq.py $GROOT_WORK/gptq_free          # start codes for the dynamic convs

# 3. QAT (GPU host), then a longer pass from that result with trainable dynamic-conv steps
$TORCH_PYTHON qat.py $GROOT_WORK/qatE --exact --r6-groups 0 --iters 600 --lr 3e-5 --seeds 8
$TORCH_PYTHON qat.py $GROOT_WORK/qatS --exact --r6-groups 0 --iters 1800 --lr 1e-4 --seeds 8 \
    --init $GROOT_WORK/qatE --learn-scales

# 4. compile (build host)
$C/build_shards.sh QS $GROOT_WORK/qatS                    # -> $GROOT_WORK/stage_QS
$C/build_vl_kv.sh 0.95 SM95                               # -> $GROOT_WORK/stage_SM95

# 5. measure on the DevKit
../devkit/run.sh int4-qat $GROOT_WORK/stage_QS $GROOT_WORK/stage_SM95 obs
../devkit/run.sh reference - - obs                        # the reference build, same runner and inputs
```

INT8-weight variant: `qat.py $GROOT_WORK/qat8 --exact --r6-groups 0 --bits 8 --iters 1200 --lr 3e-5 --seeds 8`,
then `build_shards.sh Q8 $GROOT_WORK/qat8 8` (or `build_shards.sh W8 none 8` without QAT).

Checks along the way:

- `qat.py ... --board32 <qat dir>` scores trained codes on the 32 fixture seeds in the harness;
  `--diag <qat dir>` removes one activation quantizer at a time; `--sens <qat dir>` ranks the gain of INT8
  weights per shard and conv role.
- `compile.sh <tag> <ctag> <shard> ... --eval $GROOT_WORK/cal/dit_XX_YY_core.eval.npz --export <npz>` exports
  the compiled shard's integer parameters and reference outputs; `harness/shard_check.py <qat dir> <shard index>
  <export npz> <eval npz> [r6]` compares them with the harness model of that shard.

## Files

| File | Role |
|---|---|
| `harness/groot_head.py` | PyTorch model of the action head built from the package's ONNX initializers, with taps for activation and weight quantization (cosine 1.000000 to the float ONNX) |
| `harness/taps.py` | Activation quantizer models (static, per-token dynamic, deployed `sc`/`zp`), calibration/evaluation bench |
| `harness/gptq.py`, `grid_gptq.py`, `free_gptq.py` | GPTQ on one step per output channel; on the compiled grid (static convs) or a free grid (dynamic convs) |
| `harness/qat.py` | QAT per shard on the deployed grids and quantizers; writes `<shard>.static.npz` / `<shard>.dyn.npz` |
| `harness/make_cal.py`, `board_inputs.py`, `board_obs.py` | Calibration sets and DevKit evaluation inputs with float references |
| `harness/real.py`, `shard_check.py` | Replay of a compiled shard's exported integer parameters in the harness |
| `compile/mixq.py` | Per-node precision through the front end (`with_custom_quantization_configs`), recipes int8, R0, R6, R7 |
| `compile/mixc.py`, `overlays.py` | Back-end compile with graph overlays: GELU table, grid dump, INT4/INT8 code swap, parameter export |
| `compile/smooth_kv.py` | SmoothQuant across the VL-prep to K/V edge |
| `compile/*.sh` | Per-graph quantize/compile and the stage drivers (`prepare_shards`, `build_shards`, `build_vl_kv`) |
| `devkit/bfrun.cpp` | Native runner for the 58-job request |
| `devkit/make_catalog.py`, `plan.py` | Runner catalog and plan from an ELF set and the reference package |
| `devkit/run.sh`, `compare_*.py` | Assemble a set, run it on the DevKit, score latency and accuracy |

## Limits

- The graph split (4-block shards with separate K/V producers) is the one of the reference build. PoLiMa's own
  N1.7 export cuts the DiT into 2-block parts; using this recipe from `polima compile` needs that export to
  produce this split, and the runtime to run the 58-job plan.
- The harness hard-codes the shapes of this checkpoint (32 DiT blocks in 8 shards, 41 tokens, width 1536,
  head dimension 48, 4 denoising steps, actions 40 x 132 of which 16 x 7 are scored).
- VL-prep was calibrated on the single recorded VL-prep input in the package; more VL-prep inputs would make
  that calibration representative.
- Accuracy is measured against the float model on recorded observations, not as task success on a robot.
  Compiled models, calibration data and checkpoints are not part of this repository.
