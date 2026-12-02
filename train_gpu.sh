#!/usr/bin/env bash
# Unified MARS-Fusion RL Pipeline Runner
# Usage: ./train_gpu.sh [train|eval|test]

set -e
PROJECT_ROOT="/DATA/yogendra_2511ai38/projects/fintech/MARS-RL-Constrained-Regime-Aware-Reinforcement-Learning-for-Margin-FINTECH"
ENV_PYTHON="/DATA/yogendra_2511ai38/mars_gpu_env/bin/python3"
cd "$PROJECT_ROOT"

export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

MODE=${1:-"train"}

case "$MODE" in
  train)
    STEPS=${2:-40000}
    $ENV_PYTHON run_fusion_master.py --steps "$STEPS" --chunk 8000 --seeds 0 1 2
    ;;
  eval)
    $ENV_PYTHON run_fusion_master.py --eval-only --seeds 0 1 2
    ;;
  test)
    /DATA/yogendra_2511ai38/mars_gpu_env/bin/pytest tests/ -v
    ;;
  *)
    echo "Usage: ./train_gpu.sh [train [steps]|eval|test]"
    ;;
esac
