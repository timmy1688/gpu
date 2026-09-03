#!/usr/bin/env bash
# 单机验收（模块 1-6）的 docker 跑法。
#
#   bash deploy/docker/run-single.sh                    # 跑 run_all.sh 全套
#   bash deploy/docker/run-single.sh python3 scripts/singlenode/02_gpu_burn.py   # 只跑某一个
#
# 关键参数说明（缺一个都可能让 NCCL 或多进程测试失败）：
#   --gpus all           把全部 GPU 透传进容器
#   --ipc=host           NCCL 用共享内存做卡间通信，默认的 64MB /dev/shm 不够
#   --shm-size=16g       双保险：不加 --ipc=host 时也给足共享内存
#   --ulimit memlock=-1  放开锁页内存上限，pin memory 和 NCCL 都要
#   --ulimit stack       big model 递归构建时防栈溢出
set -euo pipefail
cd "$(dirname "$0")/../.."

IMAGE="${IMAGE:-gpu-acceptance-test:latest}"
# 传给容器的命令，默认跑全套；也可覆盖成单个脚本
CMD=("$@")
if [ ${#CMD[@]} -eq 0 ]; then
  CMD=(bash scripts/singlenode/run_all.sh)
fi

# 透传常用调节变量（存在才传），和 run_all.sh 的约定一致
ENV_ARGS=()
for v in NPROC SEQ BS HWCHECK_ARGS; do
  if [ -n "${!v:-}" ]; then
    ENV_ARGS+=(-e "$v=${!v}")
  fi
done

exec docker run --rm -it \
  --gpus all \
  --ipc=host \
  --shm-size=16g \
  --ulimit memlock=-1 \
  --ulimit stack=67108864 \
  "${ENV_ARGS[@]}" \
  -v "$(pwd)/scripts:/workspace/gpu-test/scripts:ro" \
  -w /workspace/gpu-test \
  "$IMAGE" \
  "${CMD[@]}"
