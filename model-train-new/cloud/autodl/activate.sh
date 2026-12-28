# Source from anywhere. This file travels inside the restored project.
set -euo pipefail
umask 077
export R
R=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
mountpoint -q /root/autodl-tmp
[[ "$R" = /root/autodl-tmp/* && "$(stat -c %d "$R")" = "$(stat -c %d /root/autodl-tmp)" ]]
cd "$R"
export HOME="$R/home" TMPDIR="$R/tmp" XDG_CACHE_HOME="$R/cache" PYTHONDONTWRITEBYTECODE=1
export WARP_CACHE_PATH="$R/wp" WARP_KERNEL_CACHE_DIR="$R/wp" CUDA_CACHE_PATH="$R/cuda"
export PYTHONHOME="$R/runtime" PY="$R/runtime/bin/python3.12"
export PATH="$R/runtime/bin:/usr/local/cuda/bin:/usr/local/bin:/usr/bin:/bin"
export PYTHONPATH="$R/src:$R/runtime/linux:$R/runtime/pkgs"
export TORCH_HOME="$R/torch" TORCHINDUCTOR_CACHE_DIR="$R/inductor" TRITON_CACHE_DIR="$R/triton"
export MPLCONFIGDIR="$R/mpl" PIP_CACHE_DIR="$R/pip" PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MUJOCO_GL=disable MPLBACKEND=Agg
mkdir -p "$HOME" "$TMPDIR" "$XDG_CACHE_HOME" "$WARP_CACHE_PATH" "$CUDA_CACHE_PATH" "$MPLCONFIGDIR" "$PIP_CACHE_DIR" logs exp reset
[[ -x "$PY" ]]
