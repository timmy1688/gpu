#!/usr/bin/env python3
"""每卡 H2D / D2H：CPU 内存 ↔ GPU 显存（走 PCIe）。默认自动认 PCIe 代数套通过线。

  python3 03_gpu_copy.py
"""
from __future__ import annotations

import argparse
import re
import time

import torch

NBYTES = 1 << 30  # 1 GiB
WARMUP, ITERS = 5, 20

# theory：单向理论 GB/s；pass：验收下限
PROFILES = {
    "a800": {"model": "A800", "pcie_gen": 4, "theory": 31.5, "pass": 20.0},
    "a100": {"model": "A100", "pcie_gen": 4, "theory": 31.5, "pass": 20.0},
    "rtx5090": {"model": "5090", "pcie_gen": 5, "theory": 63.0, "pass": 45.0},
    "rtx4090": {"model": "4090", "pcie_gen": 4, "theory": 31.5, "pass": 20.0},
}

DETECT = [
    (re.compile(r"A800", re.I), "a800"),
    (re.compile(r"A100", re.I), "a100"),
    (re.compile(r"5090", re.I), "rtx5090"),
    (re.compile(r"4090", re.I), "rtx4090"),
]


def detect_profile(name: str) -> tuple[str, dict]:
    for rx, key in DETECT:
        if rx.search(name):
            return f"{key}(auto)", dict(PROFILES[key])
    return "generic(auto)", {"model": name, "pcie_gen": 4, "theory": 31.5, "pass": 18.0}


def bench(dev: int) -> tuple[float, float]:
    torch.cuda.set_device(dev)
    host = torch.empty(NBYTES, dtype=torch.uint8, pin_memory=True)
    gpu = torch.empty(NBYTES, dtype=torch.uint8, device="cuda")

    def timed(fn) -> float:
        for _ in range(WARMUP):
            fn()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(ITERS):
            fn()
        torch.cuda.synchronize()
        return NBYTES / ((time.perf_counter() - t0) / ITERS) / 1e9

    h2d = timed(lambda: gpu.copy_(host, non_blocking=True))
    d2h = timed(lambda: host.copy_(gpu, non_blocking=True))
    return h2d, d2h


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="GPU Copy H2D/D2H")
    p.add_argument("--profile", choices=["auto"] + sorted(PROFILES.keys()), default="auto")
    p.add_argument("--pass-gbs", type=float, default=None, help="覆盖通过线 GB/s")
    p.add_argument("--theory-gbs", type=float, default=None, help="覆盖理论单向 GB/s")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    n = torch.cuda.device_count()
    assert n >= 1, "没有可见 GPU"
    name0 = torch.cuda.get_device_name(0)

    if args.profile == "auto":
        label, cfg = detect_profile(name0)
    else:
        label, cfg = args.profile, dict(PROFILES[args.profile])
    if args.pass_gbs is not None:
        cfg["pass"] = args.pass_gbs
    if args.theory_gbs is not None:
        cfg["theory"] = args.theory_gbs

    print(
        f"GPU Copy  H2D/D2H  1GiB  profile={label}  gpus={n}  name={name0}"
    )
    print(
        f"PCIe Gen{cfg['pcie_gen']}  theory_unidirectional={cfg['theory']:g}  "
        f"pass_line={cfg['pass']:g}  GB/s"
    )

    print(f"{'GPU':<6}{'H2D GB/s':>12}{'D2H GB/s':>12}")
    worst = 1e9
    rows = []
    for i in range(n):
        h2d, d2h = bench(i)
        worst = min(worst, h2d, d2h)
        rows.append((i, h2d, d2h))
        print(f"{i:<6}{h2d:12.2f}{d2h:12.2f}")

    print(
        f"worst={worst:.2f}  theory={cfg['theory']:g}  "
        f"efficiency={worst / cfg['theory'] * 100:.1f}%"
    )
    if worst >= cfg["pass"]:
        print(f"PASS  每方向 ≥ {cfg['pass']:g} GB/s")
        raise SystemExit(0)
    print(f"FAIL  worst {worst:.2f} < pass_line {cfg['pass']:g}")
    raise SystemExit(1)


if __name__ == "__main__":
    main()
