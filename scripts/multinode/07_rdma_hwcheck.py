#!/usr/bin/env python3
"""模块 7：RDMA 硬件与配置检查（多机测试的第一步）。

自动区分 InfiniBand 和 RoCEv2，各自套对应的检查项。每台参与测试的机器都要跑一遍，
全部 PASS 之后再做模块 8、9；这一步不过，后面的带宽数字没有意义。

  python3 scripts/multinode/07_rdma_hwcheck.py
  python3 scripts/multinode/07_rdma_hwcheck.py --expect-nics 4 --expect-rate 200
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import socket
import sys
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from _rdma import (  # noqa: E402
    Report,
    active_ports,
    find_roce_v2_gid,
    gpu_nic_topo,
    line_rate_to_effective,
    list_rdma_ports,
    print_box,
    print_checklist,
    read_sys,
    run,
)

WIDTH = 78


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="RDMA 硬件检查")
    ap.add_argument("--expect-nics", type=int, default=None,
                    help="期望的活动 RDMA 端口数，不给则只报告不判定")
    ap.add_argument("--expect-rate", type=float, default=None,
                    help="期望的单口线速（Gb/s），如 100 / 200 / 400")
    ap.add_argument("--expect-mtu", type=int, default=9000,
                    help="RoCE 期望的 MTU，默认 9000")
    ap.add_argument("--strict-gdr", action="store_true",
                    help="没加载 nvidia_peermem 时判 FAIL（默认只 WARN）")
    ap.add_argument("--json", dest="json_path", default=None,
                    help="把检查结果写成 JSON（含 HCA 列表，便于对节点）")
    ap.add_argument("--verbose", action="store_true", help="打印完整拓扑矩阵")
    return ap.parse_args()


def write_json(path: str, payload: dict) -> None:
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)
        fh.write("\n")


def dump_rdma_json(path, report, verdict: str, rc: int, extra: dict | None = None) -> None:
    if not path:
        return
    payload = {
        "module": "07_rdma_hwcheck",
        "host": socket.gethostname(),
        "time": datetime.now().astimezone().isoformat(timespec="seconds"),
        "items": [{"name": it.name, "status": it.status, "detail": it.detail} for it in report.items],
        "counts": report.counts(),
        "verdict": verdict,
        "exit_code": rc,
    }
    if extra:
        payload.update(extra)
    write_json(path, payload)


def check_subnet_manager(report: Report, ports: list) -> None:
    """IB 专有：没有子网管理器，链路永远起不来。"""
    bad = []
    for p in ports:
        sm_lid = read_sys(
            f"/sys/class/infiniband/{p.device}/ports/{p.port}/sm_lid"
        )
        try:
            val = int(sm_lid, 0) if sm_lid else 0
        except ValueError:
            val = 0
        if val == 0:
            bad.append(p.name)
    if bad:
        report.add("子网管理器", "FAIL",
                   "以下端口查不到 SM（sm_lid=0）: " + ",".join(bad)
                   + "；交换机或某台机器上要跑 opensm")
    else:
        report.add("子网管理器", "OK", f"{len(ports)} 个端口都已关联 SM")


def check_roce(report: Report, ports: list, expect_mtu: int) -> None:
    """RoCE 专有：GID、PFC、MTU。这三项是 RoCE 环境最常见的坑。"""
    # --- GID index ---
    missing, found = [], []
    for p in ports:
        idx, gid = find_roce_v2_gid(p.device, p.port)
        if idx is None:
            missing.append(p.name)
        else:
            found.append(f"{p.name}=idx{idx}")
    if missing:
        report.add("RoCEv2 GID", "FAIL",
                   "查不到 RoCEv2 GID: " + ",".join(missing)
                   + "；perftest 的 -x 和 NCCL_IB_GID_INDEX 都依赖它")
    else:
        report.add("RoCEv2 GID", "OK", " ".join(found))

    # --- MTU ---
    bad_mtu = [f"{p.netdev}={p.mtu}" for p in ports
               if p.netdev and p.mtu and p.mtu.isdigit() and int(p.mtu) < expect_mtu]
    if bad_mtu:
        report.add("MTU", "WARN",
                   f"低于期望 {expect_mtu}: " + ",".join(bad_mtu)
                   + "；MTU 小会明显吃掉大消息带宽")
    else:
        report.add("MTU", "OK", f"均 ≥ {expect_mtu}")

    # --- PFC ---
    if not shutil.which("mlnx_qos"):
        report.add("PFC", "SKIP", "无 mlnx_qos 命令（属于 MLNX_OFED），跳过")
        return
    off = []
    for p in ports:
        if not p.netdev:
            continue
        r = run(["mlnx_qos", "-i", p.netdev])
        if r.returncode != 0:
            continue
        enabled = False
        for line in r.stdout.splitlines():
            if "enabled" in line.lower() and "1" in line:
                enabled = True
                break
        if not enabled:
            off.append(p.netdev)
    if off:
        report.add("PFC", "FAIL",
                   "未开启: " + ",".join(off)
                   + "；RoCE 不配 PFC 时小流量正常、大流量丢包，带宽会塌")
    else:
        report.add("PFC", "OK", "已开启")


def check_gdr(report: Report, strict: bool) -> None:
    """GPUDirect RDMA：让网卡直接读写显存，不用绕主机内存。"""
    loaded = os.path.isdir("/sys/module/nvidia_peermem") or os.path.isdir(
        "/sys/module/nv_peer_mem"
    )
    if loaded:
        report.add("GDR 模块", "OK", "nvidia_peermem 已加载")
        return
    detail = ("未加载 nvidia_peermem / nv_peer_mem，NCCL 只能先把数据搬到主机内存"
              "再发，多机带宽会明显偏低；modprobe nvidia_peermem 可加载")
    report.add("GDR 模块", "FAIL" if strict else "WARN", detail)


def check_affinity(report: Report, verbose: bool) -> None:
    """GPU 和网卡挂在同一个 NUMA 下，GDR 才能走近路。"""
    text, best = gpu_nic_topo()
    if not text:
        report.add("GPU-NIC 亲和", "SKIP", "nvidia-smi topo 不可用（无 GPU 或无驱动）")
        return
    if verbose:
        print(text)
    if not best:
        report.add("GPU-NIC 亲和", "SKIP", "拓扑表里没有 NIC 行")
        return
    far = [f"{k}={v}" for k, v in best.items() if v in ("NODE", "SYS")]
    near = [f"{k}={v}" for k, v in best.items() if v in ("PIX", "PXB")]
    if far:
        report.add("GPU-NIC 亲和", "WARN",
                   "离 GPU 较远: " + ",".join(far)
                   + "；跨 NUMA 会吃掉一部分 GDR 收益"
                   + (f"；较近的有 {','.join(near)}" if near else ""))
    else:
        report.add("GPU-NIC 亲和", "OK", "全部 PIX/PXB：" + ",".join(near))


def main() -> int:
    args = parse_args()
    report = Report()

    all_ports = list_rdma_ports()
    up = active_ports(all_ports)

    header = [
        f"主机 {socket.gethostname()}    "
        f"{datetime.now().astimezone().strftime('%F %T %z')}",
        f"RDMA 端口  发现 {len(all_ports)} 个，其中 ACTIVE {len(up)} 个",
    ]
    print()
    print_box("RDMA 硬件检查（模块 7）", header, WIDTH)

    if not all_ports:
        report.add("RDMA 设备", "FAIL",
                   "/sys/class/infiniband 下没有任何设备；这台机器没有 RDMA 网卡，"
                   "或者驱动（MLNX_OFED / rdma-core）没装")
        print()
        print("  检查结果")
        print_checklist(report.items, WIDTH)
        print()
        print_box("结论", ["RDMA HWCHECK FAIL"], WIDTH)
        dump_rdma_json(args.json_path, report, "RDMA HWCHECK FAIL", 1, {"hca": []})
        return 1

    # ---- 逐端口清单 ----
    print()
    print("  端口清单")
    print(f"  {'设备':<12} {'形态':<6} {'状态':<8} {'速率':<22} {'网口':<10} 固件")
    print(f"  {'-' * 12} {'-' * 6} {'-' * 8} {'-' * 22} {'-' * 10} {'-' * 12}")
    for p in all_ports:
        print(f"  {p.name:<12} {p.fabric:<6} {p.state:<8} {p.rate_text:<22} "
              f"{p.netdev or '-':<10} {p.fw_ver or '-'}")

    # ---- 端口数量 ----
    if args.expect_nics is None:
        report.add("端口数量", "OK", f"ACTIVE {len(up)} 个（未设期望值，仅报告）")
    elif len(up) < args.expect_nics:
        report.add("端口数量", "FAIL",
                   f"ACTIVE {len(up)} 个 < 期望 {args.expect_nics} 个")
    else:
        report.add("端口数量", "OK", f"ACTIVE {len(up)} 个 ≥ 期望 {args.expect_nics}")

    if not up:
        report.add("端口状态", "FAIL",
                   "没有 ACTIVE 端口；查网线/光模块、对端交换机端口、"
                   + ",".join(f"{p.name}={p.phys_state}" for p in all_ports))
        print()
        print("  检查结果")
        print_checklist(report.items, WIDTH)
        print()
        print_box("结论", ["RDMA HWCHECK FAIL"], WIDTH)
        dump_rdma_json(args.json_path, report, "RDMA HWCHECK FAIL", 1,
                       {"hca": [{"name": p.name, "fw": p.fw_ver} for p in all_ports]})
        return 1
    report.add("端口状态", "OK", f"{len(up)} 个端口 ACTIVE")

    hca_names = []
    for p in up:
        if p.device not in hca_names:
            hca_names.append(p.device)
    report.add("HCA 列表", "OK",
               f"{','.join(hca_names)}（{len(hca_names)} rail，记下来各节点比对）")

    # ---- 形态一致性：一半 IB 一半 RoCE 会让后面的参数没法统一 ----
    fabrics = {p.fabric for p in up}
    if len(fabrics) > 1:
        report.add("网络形态", "WARN",
                   "同机混用 " + "/".join(sorted(fabrics))
                   + "；模块 8、9 请用 --device 指定同一种")
    else:
        report.add("网络形态", "OK", fabrics.pop())

    # ---- 速率 ----
    rates = {p.rate_gbps for p in up if p.rate_gbps > 0}
    if not rates:
        report.add("协商速率", "WARN", "读不到速率")
    elif len(rates) > 1:
        report.add("协商速率", "WARN",
                   "各口不一致: " + ",".join(f"{r:g}G" for r in sorted(rates))
                   + "；按最低口计算上限")
    else:
        r = rates.pop()
        eff = line_rate_to_effective(r)
        detail = f"{r:g} Gb/s = {r / 8:.1f} GB/s 线速，扣编码后约 {eff:.1f} GB/s"
        if args.expect_rate and r < args.expect_rate:
            report.add("协商速率", "FAIL",
                       f"{r:g}G < 期望 {args.expect_rate:g}G；"
                       "多半是光模块/线缆降速或对端口配置不对")
        else:
            report.add("协商速率", "OK", detail)

    # ---- 固件一致性：同一批卡固件不一致容易出玄学问题 ----
    fws = {p.fw_ver for p in up if p.fw_ver}
    if len(fws) > 1:
        report.add("固件版本", "WARN", "本机各卡不一致: " + ",".join(sorted(fws)))
    elif fws:
        report.add("固件版本", "OK", fws.pop() + "（记下来，各节点要一致）")

    # ---- 分形态检查 ----
    ib_ports = [p for p in up if not p.is_roce]
    roce_ports = [p for p in up if p.is_roce]
    if ib_ports:
        check_subnet_manager(report, ib_ports)
    if roce_ports:
        check_roce(report, roce_ports, args.expect_mtu)

    check_gdr(report, args.strict_gdr)
    check_affinity(report, args.verbose)

    # ---- 结论 ----
    print()
    print("  检查结果")
    print_checklist(report.items, WIDTH)

    cnt = report.counts()
    print()
    hca_extra = {
        "hca": [
            {
                "name": p.name,
                "device": p.device,
                "fabric": p.fabric,
                "rate_gbps": p.rate_gbps,
                "fw": p.fw_ver,
                "netdev": p.netdev,
            }
            for p in up
        ]
    }
    if cnt["FAIL"]:
        fails = [it for it in report.items if it.status == "FAIL"]
        print_box("结论", [
            "RDMA HWCHECK FAIL",
            f"统计  OK={cnt['OK']}  FAIL={cnt['FAIL']}  "
            f"WARN={cnt['WARN']}  SKIP={cnt['SKIP']}",
            "失败项: " + "；".join(f"{it.name}({it.detail})" for it in fails),
        ], WIDTH)
        dump_rdma_json(args.json_path, report, "RDMA HWCHECK FAIL", 1, hca_extra)
        return 1

    verdict = ("RDMA HWCHECK PASS（有 WARN，不挡验收）" if cnt["WARN"]
               else "RDMA HWCHECK PASS")
    print_box("结论", [
        verdict,
        f"统计  OK={cnt['OK']}  FAIL={cnt['FAIL']}  "
        f"WARN={cnt['WARN']}  SKIP={cnt['SKIP']}",
    ], WIDTH)
    print()
    dump_rdma_json(args.json_path, report, verdict, 0, hca_extra)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\n中断", file=sys.stderr)
        sys.exit(130)
