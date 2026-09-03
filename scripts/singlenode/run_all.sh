#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."

NPROC="${NPROC:-8}"
# 硬件检查：默认自动认机型。例：HWCHECK_ARGS='--profile a800 --expect-gpus 8'
python3 scripts/singlenode/01_hwcheck.py ${HWCHECK_ARGS:-}
python3 scripts/singlenode/02_gpu_burn.py
python3 scripts/singlenode/03_gpu_copy.py
python3 scripts/singlenode/04_allreduce.py
torchrun --standalone --nproc_per_node="$NPROC" scripts/singlenode/05_smoke_qwen.py
SEQ="${SEQ:-1024}" torchrun --standalone --nproc_per_node="$NPROC" scripts/singlenode/06_train_qwen7b.py
