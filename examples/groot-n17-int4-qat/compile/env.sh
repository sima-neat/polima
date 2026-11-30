# Sourced by the build scripts: config.sh + the ModelSDK environment.
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
. "$HERE/../config.sh"
R=${GROOT_WORK:?set GROOT_WORK in config.sh}
# PyTorch steps (harness/, smooth_kv.py) run with the caller's environment: GPU visible, no ModelSDK paths.
_env0=(HOME="$HOME" PATH="$PATH" PYTHONPATH="${PYTHONPATH-}" LD_LIBRARY_PATH="${LD_LIBRARY_PATH-}")
torch_py() { env -u CUDA_VISIBLE_DEVICES -u JAX_PLATFORMS "${_env0[@]}" "$TORCH_PYTHON" "$@"; }
mkdir -p "$R/home" "$R/cache" "$R/tmp"
# The ModelSDK writes caches under HOME; keep them in the work dir on a shared build host.
export HOME="$R/home" XDG_CACHE_HOME="$R/cache" TMPDIR="$R/tmp" MPLCONFIGDIR="$R/cache/mpl" PYTHONDONTWRITEBYTECODE=1 \
  CUDA_VISIBLE_DEVICES='' JAX_PLATFORMS=cpu SIMA_MLA_COMPILE_USE_JAX=0 SIMA_MLA_SIM_PARALLEL=4 OMP_NUM_THREADS=4 \
  OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TF_NUM_INTRAOP_THREADS=4 TF_NUM_INTEROP_THREADS=1
sp="$MODEL_COMPILER/lib/python3.12/site-packages"
# mixq.py / mixc.py import polima.compile.tensor from this checkout.
export PYTHONPATH="$HERE:$HERE/../../../src:$sp" PATH="$MODEL_COMPILER/bin:$PATH" LD_LIBRARY_PATH="$sp/tvm:$sp:$MODEL_COMPILER/lib"
PY="$MODEL_COMPILER/bin/python"
SHARDS="dit_00_03 dit_04_07 dit_08_11 dit_12_15 dit_16_19 dit_20_23 dit_24_27 dit_28_31"
KV_GRAPHS=$(for s in $SHARDS; do printf '%s_text %s_image ' "$s" "$s"; done)
# throttle: wait until fewer than JOBS background jobs run
throttle() { while [ "$(jobs -rp | wc -l)" -ge "${JOBS:-4}" ]; do wait -n; done; }
