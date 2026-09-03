#!/usr/bin/env bash
# 多机 RDMA 测试的串联入口（模块 7 / 8 / 9）。
#
# 默认不替你连别的机器，只把每台该敲的命令打印出来，你复制到各节点执行。
# 验收场景下这样最可控，也不要求节点间配了免密 SSH。
#
#   NODES=10.0.0.1,10.0.0.2 bash scripts/multinode/run_multinode.sh plan
#
# 配好免密 SSH 的话可以让它代劳：
#
#   NODES=10.0.0.1,10.0.0.2 bash scripts/multinode/run_multinode.sh ssh-all
set -euo pipefail
cd "$(dirname "$0")/../.."

REPO="$(pwd)"
NODES="${NODES:-}"
NPROC="${NPROC:-8}"
MASTER_PORT="${MASTER_PORT:-29500}"
EXPECT_NICS="${EXPECT_NICS:-}"
EXPECT_RATE="${EXPECT_RATE:-}"

IFS=',' read -r -a NODE_ARR <<< "$NODES"
NNODES="${#NODE_ARR[@]}"
MASTER="${NODE_ARR[0]:-}"

hw_args=""
[ -n "$EXPECT_NICS" ] && hw_args="$hw_args --expect-nics $EXPECT_NICS"
[ -n "$EXPECT_RATE" ] && hw_args="$hw_args --expect-rate $EXPECT_RATE"

need_nodes() {
  if [ "$NNODES" -lt 2 ]; then
    echo "需要至少 2 个节点。用法：NODES=<主节点IP>,<第二台IP> bash $0 $1" >&2
    echo "第一个地址会被当作主节点（node_rank=0 和 perftest 的 server 端）。" >&2
    exit 2
  fi
}

bar() { printf '%s\n' "------------------------------------------------------------"; }

cmd_plan() {
  need_nodes plan
  cat <<EOF

多机 RDMA 测试执行计划
  节点数 $NNODES    每节点 $NPROC 卡    主节点 $MASTER
  仓库路径 $REPO（各节点路径需一致）

按顺序做三步，前一步不过就别做下一步。

EOF
  bar
  echo "第 1 步  硬件检查（模块 7）——每台机器都要跑"
  bar
  for n in "${NODE_ARR[@]}"; do
    echo "  # 在 $n 上："
    echo "  cd $REPO && python3 scripts/multinode/07_rdma_hwcheck.py$hw_args"
  done
  echo
  bar
  echo "第 2 步  裸带宽（模块 8）——两台一组，先起 server 再起 client"
  bar
  echo "  # 在 $MASTER 上（server，先起，会等对端接入）："
  echo "  cd $REPO && python3 scripts/multinode/08_ib_bw.py --role server"
  echo
  for n in "${NODE_ARR[@]:1}"; do
    echo "  # 在 $n 上（client，PASS/FAIL 看这一端）："
    echo "  cd $REPO && python3 scripts/multinode/08_ib_bw.py --role client --peer $MASTER"
  done
  echo
  bar
  echo "第 3 步  多机 NCCL AllReduce（模块 9）——所有机器同时跑"
  bar
  local rank=0
  for n in "${NODE_ARR[@]}"; do
    echo "  # 在 $n 上（node_rank=$rank）："
    echo "  cd $REPO && torchrun --nnodes=$NNODES --node_rank=$rank \\"
    echo "      --nproc_per_node=$NPROC --master_addr=$MASTER --master_port=$MASTER_PORT \\"
    echo "      scripts/multinode/09_nccl_multinode.py"
    echo
    rank=$((rank + 1))
  done
  cat <<'EOF'
提示
  · 第 3 步要在各节点几乎同时启动，晚太多会因建连超时而失败
  · 三步都过之后，把数字填进《GPU多机RDMA网络性能测试方案.md》第 5 节的表
EOF
}

cmd_hwcheck() {
  # shellcheck disable=SC2086
  python3 scripts/multinode/07_rdma_hwcheck.py $hw_args
}

cmd_ssh_all() {
  need_nodes ssh-all
  echo "== 第 1 步 硬件检查 =="
  local failed=0
  for n in "${NODE_ARR[@]}"; do
    echo "--- $n ---"
    # shellcheck disable=SC2029
    ssh -o BatchMode=yes "$n" "cd $REPO && python3 scripts/multinode/07_rdma_hwcheck.py$hw_args" \
      || { echo "!! $n 硬件检查未通过"; failed=1; }
  done
  [ "$failed" -eq 0 ] || { echo "硬件检查有节点未通过，停止。"; exit 1; }

  echo
  echo "== 第 2 步 裸带宽 =="
  for n in "${NODE_ARR[@]:1}"; do
    echo "--- $MASTER <-> $n ---"
    ssh -o BatchMode=yes "$MASTER" \
      "cd $REPO && python3 scripts/multinode/08_ib_bw.py --role server" &
    local srv=$!
    sleep 3
    # shellcheck disable=SC2029
    ssh -o BatchMode=yes "$n" \
      "cd $REPO && python3 scripts/multinode/08_ib_bw.py --role client --peer $MASTER" \
      || { echo "!! $n 裸带宽未通过"; failed=1; }
    wait "$srv" 2>/dev/null || true
  done
  [ "$failed" -eq 0 ] || { echo "裸带宽有节点未通过，停止。"; exit 1; }

  echo
  echo "== 第 3 步 多机 NCCL AllReduce =="
  local pids=() rank=0
  for n in "${NODE_ARR[@]}"; do
    # shellcheck disable=SC2029
    ssh -o BatchMode=yes "$n" \
      "cd $REPO && torchrun --nnodes=$NNODES --node_rank=$rank \
       --nproc_per_node=$NPROC --master_addr=$MASTER --master_port=$MASTER_PORT \
       scripts/multinode/09_nccl_multinode.py" &
    pids+=($!)
    rank=$((rank + 1))
  done
  # 只有 node_rank=0 那一路会打印结论，它的退出码就是整体结论
  local rc=0
  for i in "${!pids[@]}"; do
    if ! wait "${pids[$i]}"; then
      [ "$i" -eq 0 ] && rc=1
    fi
  done
  exit "$rc"
}

case "${1:-plan}" in
  plan)     cmd_plan ;;
  hwcheck)  cmd_hwcheck ;;
  ssh-all)  cmd_ssh_all ;;
  *)
    cat <<EOF
用法: bash $0 <子命令>

  plan      打印各节点需要执行的命令（默认，不连任何机器）
  hwcheck   在本机跑模块 7 的硬件检查
  ssh-all   用免密 SSH 依次跑完三步（需要已配好 SSH 互信）

环境变量:
  NODES         逗号分隔的节点地址，第一个是主节点。必填（hwcheck 除外）
  NPROC         每节点卡数，默认 8
  MASTER_PORT   torchrun 端口，默认 29500
  EXPECT_NICS   期望的活动 RDMA 端口数，传给模块 7
  EXPECT_RATE   期望的单口线速 Gb/s，传给模块 7
EOF
    exit 2 ;;
esac
