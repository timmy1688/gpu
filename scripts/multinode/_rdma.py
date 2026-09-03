#!/usr/bin/env python3
"""多机 RDMA 测试的共用部分：终端排版、RDMA 设备探测、带宽换算。

被 07/08/09 三个模块引用，本身不单独执行。

设备信息优先走 sysfs（/sys/class/infiniband），不依赖 ibverbs-utils / infiniband-diags
是否安装；这两个包在很多精简镜像里都缺，但 sysfs 只要驱动在就一定有。
"""
from __future__ import annotations

import os
import re
import subprocess
import unicodedata
from dataclasses import dataclass, field
from typing import Optional

IB_SYS = "/sys/class/infiniband"

STATUS_TAG = {"OK": "[ OK ]", "FAIL": "[FAIL]", "WARN": "[WARN]", "SKIP": "[SKIP]"}


# --------------------------------------------------------------------------
# 终端排版（与单机版 01_hwcheck.py 保持一致的观感）
# --------------------------------------------------------------------------
def disp_width(s: str) -> int:
    w = 0
    for ch in s:
        w += 2 if unicodedata.east_asian_width(ch) in ("F", "W") else 1
    return w


def pad_disp(s: str, width: int) -> str:
    return s + " " * max(0, width - disp_width(s))


def wrap_disp(s: str, width: int) -> list[str]:
    lines: list[str] = []
    cur = ""
    for ch in s:
        if disp_width(cur + ch) > width:
            lines.append(cur)
            cur = ch
        else:
            cur += ch
    if cur or not lines:
        lines.append(cur)
    return lines


def print_box(title: str, lines: list[str], width: int = 78) -> None:
    inner = width - 4
    bar = "+" + "-" * (width - 2) + "+"
    print(bar)
    print(f"| {pad_disp(title, inner)} |")
    print(bar)
    for ln in lines:
        for chunk in wrap_disp(ln, inner):
            print(f"| {pad_disp(chunk, inner)} |")
    print(bar)


@dataclass
class Item:
    name: str
    status: str  # OK / FAIL / WARN / SKIP
    detail: str = ""


@dataclass
class Report:
    items: list[Item] = field(default_factory=list)

    def add(self, name: str, status: str, detail: str = "") -> None:
        self.items.append(Item(name, status, detail))

    def counts(self) -> dict[str, int]:
        out = {"OK": 0, "FAIL": 0, "WARN": 0, "SKIP": 0}
        for it in self.items:
            out[it.status] = out.get(it.status, 0) + 1
        return out


def print_checklist(items: list[Item], width: int = 78) -> None:
    name_w, st_w = 14, 8
    detail_w = max(20, width - name_w - st_w - 6)
    print(f"  {pad_disp('检查项', name_w)} {pad_disp('状态', st_w)} 说明")
    print(f"  {'-' * name_w} {'-' * st_w} {'-' * detail_w}")
    for it in items:
        tag = STATUS_TAG.get(it.status, it.status)
        chunks = wrap_disp(it.detail or "-", detail_w)
        print(f"  {pad_disp(it.name, name_w)} {pad_disp(tag, st_w)} {chunks[0]}")
        for chunk in chunks[1:]:
            print(f"  {pad_disp('', name_w)} {pad_disp('', st_w)} {chunk}")


def run(cmd: list[str], timeout: int = 60) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(
            cmd, capture_output=True, text=True, timeout=timeout, check=False
        )
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return subprocess.CompletedProcess(cmd, 1, "", "not available")


def read_sys(path: str) -> str:
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            return f.read().strip()
    except OSError:
        return ""


# --------------------------------------------------------------------------
# 单位换算
#
# 全场唯一的换算口径都在这里，避免 Gb/s 与 GB/s 在各模块里各写各的。
# 网卡标称、perftest 默认输出都是 Gb/s；本方案对外统一用 GB/s。两者差 8 倍。
# --------------------------------------------------------------------------
def gbps_to_gbytes(gbps: float) -> float:
    """线速 Gb/s -> GB/s（只除 8，不含编码开销）。"""
    return gbps / 8.0


def line_rate_to_effective(gbps: float) -> float:
    """线速 Gb/s -> 扣掉链路编码开销后的有效 GB/s。

    编码开销按代际区分，不能一刀切：

      100G 及以下（EDR / 100GbE）：NRZ + 64b/66b 编码，开销约 3%
      200G 及以上（HDR / NDR / 200GbE+）：PAM4 + RS-FEC，开销约 1.5%

    如果对 HDR 也套 64/66，算出的有效值会比实测还低——ib_write_bw 在 200G HDR
    上常见 196~197 Gb/s，而 200×64/66 只有 194，占比会显示成超过 100%。
    """
    ratio = 64.0 / 66.0 if gbps <= 100 else 0.985
    return gbps_to_gbytes(gbps) * ratio


# --------------------------------------------------------------------------
# RDMA 设备探测
# --------------------------------------------------------------------------
@dataclass
class RdmaPort:
    device: str  # mlx5_0
    port: int  # 1
    link_layer: str  # InfiniBand / Ethernet
    state: str  # ACTIVE / DOWN / INIT ...
    phys_state: str
    rate_gbps: float  # 协商速率，Gb/s
    rate_text: str  # "200 Gb/sec (4X HDR)"
    fw_ver: str
    netdev: str  # RoCE 对应的以太网口名，IB 下通常为空
    mtu: str

    @property
    def is_roce(self) -> bool:
        return self.link_layer.lower().startswith("ether")

    @property
    def fabric(self) -> str:
        return "RoCE" if self.is_roce else "IB"

    @property
    def name(self) -> str:
        return f"{self.device}:{self.port}"


def _parse_rate(text: str) -> float:
    """'200 Gb/sec (4X HDR)' -> 200.0"""
    m = re.search(r"([\d.]+)\s*Gb/sec", text)
    return float(m.group(1)) if m else 0.0


def _netdev_of(device: str) -> str:
    d = os.path.join(IB_SYS, device, "device", "net")
    try:
        names = sorted(os.listdir(d))
        return names[0] if names else ""
    except OSError:
        return ""


def list_rdma_ports() -> list[RdmaPort]:
    """列出所有 RDMA 端口。没有 RDMA 硬件时返回空列表。"""
    out: list[RdmaPort] = []
    if not os.path.isdir(IB_SYS):
        return out
    for device in sorted(os.listdir(IB_SYS)):
        dev_dir = os.path.join(IB_SYS, device)
        fw = read_sys(os.path.join(dev_dir, "fw_ver"))
        netdev = _netdev_of(device)
        mtu = read_sys(f"/sys/class/net/{netdev}/mtu") if netdev else ""
        ports_dir = os.path.join(dev_dir, "ports")
        if not os.path.isdir(ports_dir):
            continue
        for p in sorted(os.listdir(ports_dir)):
            if not p.isdigit():
                continue
            pd = os.path.join(ports_dir, p)
            # state 形如 "4: ACTIVE"
            state = read_sys(os.path.join(pd, "state")).split(":")[-1].strip()
            phys = read_sys(os.path.join(pd, "phys_state")).split(":")[-1].strip()
            rate_text = read_sys(os.path.join(pd, "rate"))
            out.append(
                RdmaPort(
                    device=device,
                    port=int(p),
                    link_layer=read_sys(os.path.join(pd, "link_layer")) or "unknown",
                    state=state or "unknown",
                    phys_state=phys or "unknown",
                    rate_gbps=_parse_rate(rate_text),
                    rate_text=rate_text or "unknown",
                    fw_ver=fw,
                    netdev=netdev,
                    mtu=mtu,
                )
            )
    return out


def active_ports(ports: list[RdmaPort]) -> list[RdmaPort]:
    return [p for p in ports if p.state.upper() == "ACTIVE"]


def find_roce_v2_gid(device: str, port: int) -> tuple[Optional[int], str]:
    """找出 RoCEv2 且是 IPv4 的 GID index。

    perftest 的 -x 和 NCCL 的 NCCL_IB_GID_INDEX 都要它。选错会连不上或者
    悄悄走 RoCEv1，是 RoCE 环境最常见的配置错误。
    """
    base = os.path.join(IB_SYS, device, "ports", str(port))
    types_dir = os.path.join(base, "gid_attrs", "types")
    gids_dir = os.path.join(base, "gids")
    if not os.path.isdir(types_dir):
        return None, ""
    v4: list[tuple[int, str]] = []
    v6: list[tuple[int, str]] = []
    for name in sorted(os.listdir(types_dir), key=lambda x: int(x) if x.isdigit() else 0):
        if not name.isdigit():
            continue
        idx = int(name)
        # 未配置的槽位读出来是空的或者报 EINVAL，跳过
        gtype = read_sys(os.path.join(types_dir, name))
        if "roce v2" not in gtype.lower():
            continue
        gid = read_sys(os.path.join(gids_dir, name))
        if not gid or gid.startswith("0000:0000:0000:0000:0000:0000:0000:0000"):
            continue
        # IPv4-mapped 的 GID 形如 0000:...:0000:ffff:c0a8:0101
        if ":ffff:" in gid.lower():
            v4.append((idx, gid))
        else:
            v6.append((idx, gid))
    if v4:
        return v4[0]
    if v6:
        return v6[0]
    return None, ""


def gpu_nic_topo() -> tuple[str, dict[str, str]]:
    """跑 nvidia-smi topo -m，返回原始文本和 {NIC: 与最近 GPU 的连接等级}。

    等级从近到远：PIX < PXB < NODE < SYS。NIC 与 GPU 之间是 SYS 意味着跨了
    NUMA，GPUDirect RDMA 要绕远路，多机带宽会明显掉。
    """
    r = run(["nvidia-smi", "topo", "-m"])
    if r.returncode != 0:
        return "", {}
    text = r.stdout
    best: dict[str, str] = {}
    order = ["PIX", "PXB", "NODE", "SYS"]
    for line in text.splitlines():
        parts = line.split()
        if not parts or not re.match(r"^(NIC\d+|mlx\d+_\d+)$", parts[0]):
            continue
        nic = parts[0]
        found = [t for t in parts[1:] if t in order]
        if found:
            best[nic] = min(found, key=order.index)
    return text, best
