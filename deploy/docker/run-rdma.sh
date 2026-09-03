#!/usr/bin/env bash
# 多机 RDMA 验收（模块 7-9）的 docker 跑法。每台机器各起一个容器。
#
# 模块 7（每台都跑）：
#   bash deploy/docker/run-rdma.sh python3 scripts/multinode/07_rdma_hwcheck.py
#
# 模块 8（先 server 再 client）：
#   # A 机
#   bash deploy/docker/run-rdma.sh python3 scripts/multinode/08_ib_bw.py --role server
#   # B 机
#   bash deploy/docker/run-rdma.sh python3 scripts/multinode/08_ib_bw.py --role client --peer <A机IP>
#
# 模块 9（每台都跑，node_rank 递增）：
#   # 主节点
#   NNODES=2 NODE_RANK=0 MASTER_ADDR=<主节点IP> \
#     bash deploy/docker/run-rdma.sh nccl
#   # 第二台
#   NNODES=2 NODE_RANK=1 MASTER_ADDR=<主节点IP> \
#     bash deploy/docker/run-rdma.sh nccl
#
# 为什么要 --privileged + --net=host：
#   --net=host              RDMA 建连和 NCCL 跨机通信要走宿主机真实网卡，不能走 bridge NAT
#   --privileged            放开对 /dev/infiniband 和 verbs 的访问（本方案选定的方式）
#   --device=/dev/infiniband  即便不 privileged 也显式透传 RDMA 字符设备
#   -v /sys/class/infiniband  模块 7 从 sysfs 读设备信息
#
# 前提：宿主机已 modprobe nvidia_peermem（GDR 依赖内核模块，容器里装不了）。
set -euo pipefail
cd "$(dirname "$0")/../.."

IMAGE="${IMAGE:-gpu-acceptance-test:latest}"
NPROC="${NPROC:-8}"
MASTER_PORT="${MASTER_PORT:-29500}"

# 特殊子命令 nccl：把多机 torchrun 拼好，省得每台手敲长命令
if [ "${1:-}" = "nccl" ]; then
  : "${NNODES:?需要 NNODES}" "${NODE_RANK:?需要 NODE_RANK}" "${MASTER_ADDR:?需要 MASTER_ADDR}"
  shift
  CMD=(torchrun
       --nnodes="$NNODES" --node_rank="$NODE_RANK"
       --nproc_per_node="$NPROC"
       --master_addr="$MASTER_ADDR" --master_port="$MASTER_PORT"
       scripts/multinode/09_nccl_multinode.py "$@")
else
  CMD=("$@")
fi

if [ ${#CMD[@]} -eq 0 ]; then
  echo "用法见本脚本顶部注释" >&2
  exit 2
fi

DEV_ARGS=()
[ -e /dev/infiniband ] && DEV_ARGS+=(--device=/dev/infiniband)

exec docker run --rm -it \
  --gpus all \
  --privileged \
  --net=host \
  --ipc=host \
  --shm-size=16g \
  --ulimit memlock=-1 \
  --ulimit stack=67108864 \
  "${DEV_ARGS[@]}" \
  -v /sys/class/infiniband:/sys/class/infiniband:ro \
  -v "$(pwd)/scripts:/workspace/gpu-test/scripts:ro" \
  -e NCCL_DEBUG="${NCCL_DEBUG:-INFO}" \
  -w /workspace/gpu-test \
  "$IMAGE" \
  "${CMD[@]}"
