# Copy to config.sh and fill in. Every script in this recipe sources config.sh (the copy is not committed).

# Inputs (see README "Inputs")
export GROOT_PKG=/path/to/action-head-package   # sima_onnx/{onnx,tables,fixtures}/, sima_calib/dit_00_03.npz
export GROOT_GRAPHS=/path/to/graphs             # per-graph ONNX: vl_prep, dit_XX_YY_{core,text,image}
export GROOT_DELIVERED=/path/to/bf16-package    # catalog.json, support_elf/, kv_elf/, data/{fixtures,tables}/

# Tools
export MODEL_COMPILER=/path/to/sdk-extensions/model-compiler   # Palette SDK 3.0.0.2 ModelSDK (bin/python, mla-msim)
export TORCH_PYTHON=/path/to/venv/bin/python    # PyTorch with CUDA, onnx, numpy: harness/ and smooth_kv.py
export JOBS=4                                   # graphs compiled at once (the build host is shared)

# Outputs
export GROOT_WORK=/path/to/work                 # quantized graphs, grids, QAT codes, staged ELF sets

# DevKit (devkit/run.sh)
export DEVKIT=sima@devkit                       # ssh destination
export DEVKIT_DIR=/home/sima/groot-int4         # work directory on the DevKit
export DEVKIT_SSH_OPTS="-o BatchMode=yes"
