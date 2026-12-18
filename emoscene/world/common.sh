#!/usr/bin/env bash
set -euo pipefail
export EMO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export REPO="$(dirname "$EMO")"
export EMOSCENE_ROOT="${EMOSCENE_ROOT:-$(dirname "$REPO")}"
export HY2_BUNDLE_ROOT="${HY2_BUNDLE_ROOT:-$EMOSCENE_ROOT/_bundle_deps}"
export MODEL_ROOT="${MODEL_ROOT:-$EMOSCENE_ROOT/models}"
export HY2_RUN_ROOT="$EMOSCENE_WORK/runs"
export HY2_PIPELINE_ROOT="$REPO" HY2_SCRIPT_ROOT="$REPO/scripts" HY2_PY_ROOT="$REPO/python"
export HY2_VENV="${HY2_VENV:-$HY2_BUNDLE_ROOT/conda-envs/hyworld2}"
export HY2_CODE_ROOT="${HY2_CODE_ROOT:-$HY2_BUNDLE_ROOT/upstream/HY-World-2.0-gh}"
export RUN8_CKPT="${RUN8_CKPT:-$MODEL_ROOT/run8/step5000}"
export COGAFF_ROOT="${COGAFF_ROOT:-$MODEL_ROOT/CogAff_V13.20}"
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
export CUDACXX="${CUDACXX:-$CUDA_HOME/bin/nvcc}"
export CONDA_PREFIX="$HY2_VENV" PATH="$HY2_VENV/bin:$CUDA_HOME/bin:$PATH"
export TORCH_HOME="${TORCH_HOME:-$EMOSCENE_ROOT/runtime/cache/torch}"
export HF_HOME="${HF_HOME:-$EMOSCENE_ROOT/runtime/cache/huggingface}"
export TORCH_EXTENSIONS_DIR="${TORCH_EXTENSIONS_DIR:-$EMOSCENE_ROOT/runtime/torch_extensions}"
export HY2_WORLDSTEREO_MODEL_TYPE=worldstereo-memory-dmd HY2_TRANSFORMER_CPU_OFFLOAD=1 HY2_LAZY_MOGE_SAM3=1
export HY2_LLM_PORT="${EMOSCENE_PORT:-18571}" HY2_LLM_NAME=Qwen/Qwen3-VL-8B-Instruct
export HY2_SH_DEGREE=1 HY2_GS_STEPS=12000 HY2_ALIGN_VIEWER_PLY=1 HY2_USE_MASK_GAUSSIAN=1 HY2_USE_ANCHOR_PROTECTION=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=2
source "$REPO/scripts/env.sh"
export OMP_NUM_THREADS=8
W="$EMOSCENE_WORK"
S="$REPO/stages"
export EMOSCENE_WORLD="$HY2_RUN_ROOT/room"
SC="$EMOSCENE_WORLD/scene"
