#!/usr/bin/env python3
"""模块 8：RDMA 裸带宽（perftest 的 ib_write_bw 封装）。

两台机器各跑一端，先起 server 再起 client：

  # A 机（server，先起）
  python3 scripts/multinode/08_ib_bw.py --role server

  # B 机（client，判定在这一端出）
  python3 scripts/multinode/08_ib_bw.py --role client --peer <A机IP>

这一层不经过 GPU，测的是网卡到网卡的裸能力。它和模块 9 的分工是：这里达标而
模块 9 不达标，问题在 NCCL 配置；这里就不达标，问题在硬件或交换机。
"""
from __future__ import annotations

import argparse
import os
import re
import shutil
import socket
import sys
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from _rdma import (  # noqa: E402
    active_ports,
    find_roce_v2_gid,
    line_rate_to_effective,
    list_rdma_ports,
    print_box,
    run,
)

WIDTH = 78
# 裸带宽是点对点直测，软件开销很小，达不到有效带宽的九成就说明链路本身有问题。
# 对比：模块 2 算力取八成、模块 4 单机通信取六五折——越贴近硬件底层，要求越高。
PASS_RATIO = 0.90
DEFAULT_MSG = 65536
DEFAULT_QP = 4
DEFAULT_DURATION = 10
DEFAULT_TCP_PORT = 18515


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="RDMA 裸带宽 ib_write_bw")
    ap.add_argument("--role", choices=["server", "client"], required=True)
    ap.add_argument("--peer", default=None, help="client 必填：server 的 IP")
    ap.add_argument("--device", default=None, help="RDMA 设备，如 mlx5_0，默认自动选")
    ap.add_argument("--ib-port", type=int, default=None, help="端口号，默认自动选")
    ap.add_argument("--gid", type=int, default=None, help="GID index，RoCE 下默认自动找")
    ap.add_argument("--qp", type=int, default=DEFAULT_QP,
                    help=f"QP 数，默认 {DEFAULT_QP}。单 QP 打不满线速")
    ap.add_argument("--size", type=int, default=DEFAULT_MSG,
                    help=f"消息大小字节，默认 {DEFAULT_MSG}")
    ap.add_argument("--duration", type=int, default=DEFAULT_DURATION,
                    help=f"持续秒数，默认 {DEFAULT_DURATION}")
    ap.add_argument("--tcp-port", type=int, default=DEFAULT_TCP_PORT,
                    help=f"建连用的 TCP 端口，默认 {DEFAULT_TCP_PORT}")
    ap.add_argument("--all-sizes", action="store_true",
                    help="跑全消息尺寸扫描（排查小包问题用，不用于验收判定）")
    ap.add_argument("--pass-gbytes", type=float, default=None,
                    help="手动指定及格线（GB/s），默认按协商速率推算")
    ap.add_argument("--tool", default="ib_write_bw",
                    choices=["ib_write_bw", "ib_read_bw", "ib_send_bw"])
    return ap.parse_args()


def pick_port(args: argparse.Namespace):
    """选一个 ACTIVE 的 RDMA 端口。"""
    ports = active_ports(list_rdma_ports())
    if not ports:
        return None
    if args.device:
        cand = [p for p in ports if p.device == args.device]
        if args.ib_port:
            cand = [p for p in cand if p.port == args.ib_port]
        return cand[0] if cand else None
    return ports[0]


def parse_bw(text: str) -> tuple[float, float, list[tuple[int, float]]]:
    """从 perftest 输出里取带宽。

    数据行形如：
      65536      5000        196.85           196.42          0.374725
      #bytes   #iterations  BW peak[Gb/sec]  BW average[Gb/sec]  MsgRate[Mpps]

    返回 (峰值 Gb/s, 均值 Gb/s, [(消息大小, 均值)])。多行时取最大的一行做判定，
    因为大消息才代表链路的真实上限。
    """
    rows: list[tuple[int, float, float]] = []
    for line in text.splitlines():
        parts = line.split()
        if len(parts) < 4:
            continue
        if not parts[0].isdigit() or not parts[1].isdigit():
            continue
        try:
            size = int(parts[0])
            peak = float(parts[2])
            avg = float(parts[3])
        except ValueError:
            continue
        rows.append((size, peak, avg))
    if not rows:
        return 0.0, 0.0, []
    best = max(rows, key=lambda r: r[2])
    return best[1], best[2], [(r[0], r[2]) for r in rows]


def main() -> int:
    args = parse_args()

    if not shutil.which(args.tool):
        print_box("依赖缺失", [
            f"找不到 {args.tool}",
            "它属于 perftest 包，装法：",
            "  Ubuntu/Debian:  apt install -y perftest",
            "  RHEL/CentOS:    yum install -y perftest",
            "  或随 MLNX_OFED 一起安装",
        ], WIDTH)
        return 1

    if args.role == "client" and not args.peer:
        print("client 必须用 --peer 指定 server 的 IP", file=sys.stderr)
        return 2

    port = pick_port(args)
    if port is None:
        print_box("依赖缺失", [
            "找不到 ACTIVE 的 RDMA 端口",
            "先跑模块 7 定位：python3 scripts/multinode/07_rdma_hwcheck.py",
        ], WIDTH)
        return 1

    # RoCE 必须显式指定 RoCEv2 的 GID，否则可能悄悄走 RoCEv1 或连不上
    gid = args.gid
    gid_note = ""
    if port.is_roce and gid is None:
        gid, gid_val = find_roce_v2_gid(port.device, port.port)
        if gid is None:
            print_box("配置缺失", [
                f"{port.name} 是 RoCE，但找不到 RoCEv2 GID",
                "先跑模块 7 检查 GID 表",
            ], WIDTH)
            return 1
        gid_note = f"（自动选 idx{gid}: {gid_val}）"

    cmd = [
        args.tool,
        "-d", port.device,
        "-i", str(port.port),
        "-q", str(args.qp),
        "-F",                    # 不因 CPU 频率浮动而中止
        "--report_gbits",        # 统一按 Gb/s 输出，后面自己换算成 GB/s
        "-p", str(args.tcp_port),
    ]
    if gid is not None:
        cmd += ["-x", str(gid)]
    if args.all_sizes:
        cmd += ["-a"]
    else:
        cmd += ["-s", str(args.size), "-D", str(args.duration)]
    if args.role == "client":
        cmd += [args.peer]

    theory = line_rate_to_effective(port.rate_gbps) if port.rate_gbps else 0.0
    need = args.pass_gbytes if args.pass_gbytes is not None else theory * PASS_RATIO

    header = [
        f"主机 {socket.gethostname()}    角色 {args.role}    "
        f"{datetime.now().astimezone().strftime('%F %T %z')}",
        f"设备 {port.name}（{port.fabric}）  线速 {port.rate_text}{gid_note}",
        f"参数 {args.qp} QP  消息 {'全尺寸扫描' if args.all_sizes else str(args.size) + 'B'}"
        + ("" if args.all_sizes else f"  持续 {args.duration}s"),
    ]
    if port.rate_gbps:
        header.append(
            f"理想值 {port.rate_gbps:g} Gb/s 线速 = {port.rate_gbps / 8:.1f} GB/s，"
            f"扣编码后 {theory:.1f} GB/s；及格线 {need:.1f} GB/s"
        )
    print()
    print_box("RDMA 裸带宽（模块 8）", header, WIDTH)
    print()
    print("  执行: " + " ".join(cmd))
    print()

    # server 端会一直等 client 接入，给足超时
    r = run(cmd, timeout=max(120, args.duration * 6 + 60))
    out = (r.stdout or "") + (r.stderr or "")
    print(out.rstrip())

    if args.role == "server":
        # server 端不做判定：两端跑的是同一条流，以 client 的读数为准，
        # 避免同一次测试出两个结论。
        print()
        print_box("结论", [
            "SERVER DONE（本端不判定，看 client 那台的 PASS/FAIL）",
        ], WIDTH)
        return 0 if r.returncode == 0 else 1

    if r.returncode != 0:
        print()
        print_box("结论", [
            "FAIL  perftest 退出码非 0",
            "常见原因：server 没先起、防火墙挡了 TCP "
            f"{args.tcp_port}、两端 GID/设备不匹配",
        ], WIDTH)
        return 1

    peak, avg, rows = parse_bw(out)
    if avg <= 0:
        print()
        print_box("结论", ["FAIL  没能从 perftest 输出里解析出带宽"], WIDTH)
        return 1

    avg_gb = avg / 8.0     # Gb/s -> GB/s
    peak_gb = peak / 8.0

    lines = [
        f"实测均值 {avg:.2f} Gb/s = {avg_gb:.2f} GB/s"
        + (f"（峰值 {peak:.2f} Gb/s = {peak_gb:.2f} GB/s）" if peak else ""),
    ]
    if theory:
        lines.append(
            f"占有效带宽 {avg_gb / theory * 100:.1f}%"
            f"（有效 {theory:.1f} GB/s，线速 {port.rate_gbps / 8:.1f} GB/s）"
        )
    if args.all_sizes and rows:
        lines.append("尺寸扫描已打印在上方，小消息偏低属正常，判定看最大那档")

    if need <= 0:
        lines.append("SKIP  读不到线速且未指定 --pass-gbytes，无法判定")
        print()
        print_box("结论", lines, WIDTH)
        return 0

    if avg_gb >= need:
        lines.append(f"PASS  {avg_gb:.2f} ≥ {need:.1f} GB/s")
        print()
        print_box("结论", lines, WIDTH)
        return 0

    lines.append(f"FAIL  {avg_gb:.2f} < {need:.1f} GB/s")
    lines.append("先查：线速是否降档（模块 7）、QP 数是否够、"
                 "RoCE 的 PFC 是否开、中间交换机是否拥塞")
    print()
    print_box("结论", lines, WIDTH)
    return 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\n中断", file=sys.stderr)
        sys.exit(130)
