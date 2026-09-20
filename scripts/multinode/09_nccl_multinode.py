#!/usr/bin/env python3
"""模块 9：多机 NCCL AllReduce（跨机训练通信的真实带宽）。

必须用 torchrun 拉起，且每台机器都要执行，node_rank 各不相同：

  # 主节点（node_rank=0）
  torchrun --nnodes=2 --node_rank=0 --nproc_per_node=8 \\
           --master_addr=<主节点IP> --master_port=29500 \\
           scripts/multinode/09_nccl_multinode.py

  # 第二台（node_rank=1，其余参数完全相同）
  torchrun --nnodes=2 --node_rank=1 --nproc_per_node=8 \\
           --master_addr=<主节点IP> --master_port=29500 \\
           scripts/multinode/09_nccl_multinode.py

和单机版 04_allreduce.py 的区别：那个把 MASTER_ADDR 写死成 127.0.0.1，只能单机；
这里的地址由 torchrun 传入，进程也由 torchrun 拉起，不再自己 spawn。
"""
from __future__ import annotations

import argparse
import glob
import os
import socket
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# NCCL 的调试输出必须在 import torch 之前就设好环境变量，
# 否则 NCCL 初始化时读不到，日志里什么都没有，传输层判定就失效了。
_DEBUG_DIR = os.environ.get("RDMA_NCCL_LOG_DIR") or tempfile.mkdtemp(prefix="nccl_log_")
if "NCCL_DEBUG" not in os.environ:
    os.environ["NCCL_DEBUG"] = "INFO"
if "NCCL_DEBUG_FILE" not in os.environ:
    os.environ["NCCL_DEBUG_FILE"] = os.path.join(_DEBUG_DIR, "nccl.%h.%p.log")

from _rdma import (  # noqa: E402
    active_ports,
    list_rdma_ports,
    print_box,
)

WIDTH = 78

# 用法守卫放在 import torch 之前：跑错方式的人多半也没进对环境，
# 先给指引比甩一段 ImportError 或 KeyError 有用。
_WANT_HELP = any(a in ("-h", "--help") for a in sys.argv[1:])
if not _WANT_HELP and ("RANK" not in os.environ or "WORLD_SIZE" not in os.environ):
    print_box("用法错误", [
        "本模块必须用 torchrun 拉起，不能直接 python3 执行",
        "",
        "torchrun --nnodes=2 --node_rank=0 --nproc_per_node=8 \\",
        "         --master_addr=<主节点IP> --master_port=29500 \\",
        "         scripts/multinode/09_nccl_multinode.py",
        "",
        "每台机器都要跑，node_rank 依次 0、1、2...，其余参数保持一致",
    ], WIDTH)
    raise SystemExit(2)

try:
    import torch  # noqa: E402
    import torch.distributed as dist  # noqa: E402
except ImportError:
    print_box("依赖缺失", [
        "导入 torch 失败。按《GPU单机算力性能测试方案.md》第 1.1 节装环境：",
        "  bash scripts/setup_env.sh",
        "  conda activate gpu-perf    # 环境名以你创建的为准",
        "依赖清单在仓库根目录 requirements.txt（torch 须按卡型单独装）",
    ], WIDTH)
    raise SystemExit(1)
NBYTES = 1 << 30  # 每卡 1GiB
WARMUP, ITERS = 5, 20
# 跨机健康值约为网络出口上限的 70%~85%，及格线取六成留出余量。
# 与单机模块 4 取单向上限 65% 是同一套思路。
PASS_RATIO = 0.60


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="多机 NCCL AllReduce")
    ap.add_argument("--pass-busbw", type=float, default=None,
                    help="手动指定及格线（GB/s），默认按网卡数×速率推算")
    ap.add_argument("--nics", type=int, default=None,
                    help="每节点参与通信的网卡数，默认取本机 ACTIVE 端口数")
    ap.add_argument("--nic-gbps", type=float, default=None,
                    help="单口线速 Gb/s，默认自动读")
    ap.add_argument("--iters", type=int, default=ITERS)
    ap.add_argument("--warmup", type=int, default=WARMUP)
    ap.add_argument("--bytes", type=int, default=NBYTES)
    return ap.parse_args()


def node_egress_gbytes(args: argparse.Namespace) -> tuple[float, str]:
    """每节点网络单向出口能力（GB/s），这是 BusBW 的天花板。

    推导和单机同源：单机 BusBW 受 NVLink 单向出口限制，多机受网卡单向出口限制。
    环形 AllReduce 里每个节点每条 ring 只有一跳跨机，所以节点出口速率就等于
    BusBW 本身，不用再乘系数。
    """
    ports = active_ports(list_rdma_ports())
    n = args.nics if args.nics is not None else len(ports)
    if args.nic_gbps is not None:
        rate = args.nic_gbps
    else:
        # 各口速率不一致时按最低的算，木桶效应
        rates = [p.rate_gbps for p in ports if p.rate_gbps > 0]
        rate = min(rates) if rates else 0.0
    if n <= 0 or rate <= 0:
        return 0.0, "读不到网卡数或速率，无法推算上限"
    total_gbps = n * rate
    return total_gbps / 8.0, (
        f"{n} 口 × {rate:g} Gb/s = {total_gbps:g} Gb/s = {total_gbps / 8:.1f} GB/s"
    )


def detect_transport() -> tuple[str, str]:
    """从 NCCL 日志判断跨机走的是 IB/RoCE 还是悄悄回落到了 TCP。

    这是多机场景最隐蔽的坑：回落不报错，程序照跑，但带宽只有十分之一。
    """
    files = glob.glob(os.path.join(_DEBUG_DIR, "nccl.*.log"))
    if not files:
        return "UNKNOWN", "没找到 NCCL 日志（可能被 NCCL_DEBUG_FILE 改到别处）"
    text = ""
    for f in files:
        try:
            with open(f, encoding="utf-8", errors="replace") as fh:
                text += fh.read()
        except OSError:
            continue
    if not text:
        return "UNKNOWN", "NCCL 日志为空"

    has_ib = "NET/IB" in text
    has_sock = "NET/Socket" in text
    # 摘一行 Using 出来给人看，便于确认绑到了哪张网卡
    using = ""
    for line in text.splitlines():
        if "NET/IB" in line and "Using" in line:
            using = line.strip()[-110:]
            break
    if not using:
        for line in text.splitlines():
            if "NET/Socket" in line and "Using" in line:
                using = line.strip()[-110:]
                break

    if has_ib and not has_sock:
        return "IB", using or "走 NET/IB"
    if has_ib and has_sock:
        return "MIXED", using or "日志里 NET/IB 和 NET/Socket 都出现了"
    if has_sock:
        return "SOCKET", using or "只见 NET/Socket"
    return "UNKNOWN", "日志里没有 NET/IB 也没有 NET/Socket"


def main() -> int:
    args = parse_args()

    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    local_world = int(os.environ.get("LOCAL_WORLD_SIZE", world))
    nnodes = max(1, world // max(1, local_world))

    if not torch.cuda.is_available():
        if rank == 0:
            print_box("环境错误", ["torch.cuda 不可用"], WIDTH)
        return 1

    torch.cuda.set_device(local_rank)
    dist.init_process_group("nccl")

    host = socket.gethostname()
    if rank == 0:
        ceiling, ceil_note = node_egress_gbytes(args)
        need = args.pass_busbw if args.pass_busbw is not None else ceiling * PASS_RATIO
        header = [
            f"主节点 {host}    {nnodes} 节点 × {local_world} 卡 = {world} 卡",
            f"消息 {args.bytes / (1 << 30):.0f} GiB/卡    "
            f"热身 {args.warmup} 次  正式 {args.iters} 次",
            f"节点出口上限  {ceil_note}",
            f"及格线  {need:.1f} GB/s"
            + (f"（上限的 {PASS_RATIO * 100:.0f}%）" if args.pass_busbw is None else "（手动指定）"),
        ]
        print()
        print_box("多机 NCCL AllReduce（模块 9）", header, WIDTH)
        if nnodes < 2:
            print()
            print("  注意：当前只有 1 个节点，这测的还是单机通信（等价于模块 4）。")
            print("  多机验收请用 --nnodes>=2 并在每台机器上分别执行。")

    x = torch.ones(args.bytes // 2, dtype=torch.bfloat16, device="cuda")
    for _ in range(args.warmup):
        dist.all_reduce(x, op=dist.ReduceOp.SUM)
    torch.cuda.synchronize()
    dist.barrier()

    t0 = time.perf_counter()
    for _ in range(args.iters):
        dist.all_reduce(x, op=dist.ReduceOp.SUM)
    torch.cuda.synchronize()
    dist.barrier()
    dt = (time.perf_counter() - t0) / args.iters

    algbw = args.bytes / dt / 1e9
    busbw = algbw * 2 * (world - 1) / world

    # 各 rank 的耗时可能不同，取最慢的那个做判定
    dt_t = torch.tensor([dt], device="cuda")
    dist.all_reduce(dt_t, op=dist.ReduceOp.MAX)
    dt_max = float(dt_t.item())
    algbw_w = args.bytes / dt_max / 1e9
    busbw_w = algbw_w * 2 * (world - 1) / world

    rc = 0
    if rank == 0:
        transport, tnote = detect_transport()
        ceiling, _ = node_egress_gbytes(args)
        need = args.pass_busbw if args.pass_busbw is not None else ceiling * PASS_RATIO

        print()
        print(f"  algbw={algbw_w:.2f} GB/s   busbw={busbw_w:.2f} GB/s   "
              f"ms/iter={dt_max * 1e3:.2f}")
        print(f"  BusBW = AlgBW × 2(n−1)/n，n={world}，系数 "
              f"{2 * (world - 1) / world:.4f}")

        lines = [f"实测 BusBW {busbw_w:.2f} GB/s"]
        if ceiling > 0:
            lines.append(f"占节点出口上限 {busbw_w / ceiling * 100:.1f}%"
                         f"（上限 {ceiling:.1f} GB/s）")

        # 传输层判定：回落 TCP 时带宽再低也「正常」跑完，必须单独点出来
        if transport == "SOCKET":
            lines.append("传输层 [FAIL] 回落到了 TCP（NET/Socket），没走 RDMA")
            lines.append("查 NCCL_IB_HCA 是否指对网卡、RoCE 是否设了 "
                         "NCCL_IB_GID_INDEX、容器是否透传了 /dev/infiniband")
            rc = 1
        elif transport == "MIXED":
            lines.append("传输层 [WARN] 日志里 IB 和 Socket 都有，可能部分链路回落")
            lines.append(tnote)
        elif transport == "IB":
            lines.append(f"传输层 [ OK ] 走 RDMA：{tnote}")
        else:
            lines.append(f"传输层 [SKIP] {tnote}")

        if need <= 0:
            lines.append("SKIP  推不出上限且未指定 --pass-busbw，不判定带宽")
        elif busbw_w >= need:
            lines.append(f"PASS  {busbw_w:.2f} ≥ {need:.1f} GB/s")
        else:
            lines.append(f"FAIL  {busbw_w:.2f} < {need:.1f} GB/s")
            lines.append("先确认模块 8 的裸带宽是否达标：裸带宽正常而这里低，"
                         "问题在 NCCL 配置或 GDR；裸带宽也低则是网络本身")
            rc = 1

        print()
        print_box("结论", lines, WIDTH)
        print(f"  NCCL 日志目录: {_DEBUG_DIR}")
        print()

    dist.destroy_process_group()
    return rc


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\n中断", file=sys.stderr)
        sys.exit(130)
