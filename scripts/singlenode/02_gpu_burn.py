#!/usr/bin/env python3
"""多卡并行 BF16 GEMM。默认自动认卡型套通过线。

  python3 02_gpu_burn.py
  python3 02_gpu_burn.py --profile a800
"""
from __future__ import annotations

import argparse
import re
import time
from typing import Optional

import torch
import torch.multiprocessing as mp

M = N = K = 16384
WARMUP, ITERS = 10, 50

# peak：规格书/常用稠密 BF16 峰值；pass：验收下限（约 peak 的 80%+）
PROFILES = {
    "a800": {"model": "A800", "peak": 312.0, "pass": 260.0},
    "a100": {"model": "A100", "peak": 312.0, "pass": 260.0},
    # 5090 稠密 BF16 规格约 210；实测 torch.mm 常见 220～230
    "rtx5090": {"model": "5090", "peak": 210.0, "pass": 175.0},
    "rtx4090": {"model": "4090", "peak": 165.0, "pass": 130.0},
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
    # 认不出：用测到的数自己比，通过线放宽成「先跑通」
    return "generic(auto)", {"model": name, "peak": 0.0, "pass": 0.0}


def bench_one(rank: int, q: mp.Queue, seconds: Optional[float]) -> None:
    torch.cuda.set_device(rank)
    a = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
    b = torch.randn(K, N, device="cuda", dtype=torch.bfloat16)
    for _ in range(WARMUP):
        torch.mm(a, b)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    if seconds and seconds > 0:
        n = 0
        while time.perf_counter() - t0 < seconds:
            torch.mm(a, b)
            n += 1
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0
        dt = elapsed / max(n, 1)
    else:
        for _ in range(ITERS):
            torch.mm(a, b)
        torch.cuda.synchronize()
        dt = (time.perf_counter() - t0) / ITERS
    tflops = 2 * M * N * K / dt / 1e12
    q.put((rank, tflops, dt * 1e3))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="GPU Burn BF16 GEMM")
    p.add_argument(
        "--profile",
        choices=["auto"] + sorted(PROFILES.keys()),
        default="auto",
        help="auto=按 GPU 名称识别",
    )
    p.add_argument("--pass-tflops", type=float, default=None, help="覆盖通过线 TFLOPS")
    p.add_argument("--peak-tflops", type=float, default=None, help="覆盖峰值 TFLOPS（算效率）")
    p.add_argument(
        "--imbalance",
        type=float,
        default=0.15,
        help="单卡低于均值该比例则告警，默认 15%",
    )
    p.add_argument(
        "--seconds",
        type=float,
        default=None,
        help="持续满载秒数（soak）。默认仍按固定 50 次迭代，不进 run_all",
    )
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

    if args.peak_tflops is not None:
        cfg["peak"] = args.peak_tflops
    if args.pass_tflops is not None:
        cfg["pass"] = args.pass_tflops

    # 多卡型号不一致时警告
    names = [torch.cuda.get_device_name(i) for i in range(n)]
    if len(set(names)) > 1:
        print(f"WARN: 多卡型号不一致: {names}")

    print(
        f"GPU Burn  BF16 GEMM  {M}x{N}x{K}  "
        f"profile={label}  gpus={n}  name={name0}"
    )
    if args.seconds:
        print(f"peak={cfg['peak']:g}  pass_line={cfg['pass']:g}  TFLOPS  soak={args.seconds:g}s")
    else:
        print(f"peak={cfg['peak']:g}  pass_line={cfg['pass']:g}  TFLOPS")

    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    ps = [ctx.Process(target=bench_one, args=(i, q, args.seconds)) for i in range(n)]
    for p in ps:
        p.start()
    rows = sorted(q.get() for _ in range(n))
    for p in ps:
        p.join()

    print(f"{'GPU':<6}{'TFLOPS':>12}{'ms/iter':>12}")
    for rank, tflops, ms in rows:
        print(f"{rank:<6}{tflops:12.2f}{ms:12.2f}")

    vals = [t for _, t, _ in rows]
    vmin, vmean, vmax = min(vals), sum(vals) / len(vals), max(vals)
    print(f"min={vmin:.2f}  mean={vmean:.2f}  max={vmax:.2f}")

    peak = cfg["peak"]
    pass_line = cfg["pass"]
    if peak > 0:
        print(f"efficiency(min/peak)={vmin / peak * 100:.1f}%")
    else:
        print("peak 未知（generic），只看卡间是否均衡")

    fail = False
    if pass_line > 0 and vmin < pass_line:
        print(f"FAIL  min {vmin:.2f} < pass_line {pass_line:g}")
        fail = True
    else:
        if pass_line > 0:
            print(f"PASS  每卡 ≥ {pass_line:g} TFLOPS")
        else:
            print("PASS  已跑完（无预设通过线）")

    # 均衡性
    if vmean > 0 and args.imbalance > 0:
        bad = [
            (i, t)
            for i, t, _ in rows
            if t < vmean * (1.0 - args.imbalance)
        ]
        if bad:
            detail = ", ".join(f"GPU{i}={t:.1f}" for i, t in bad)
            print(
                f"WARN  不均衡：低于均值 {args.imbalance*100:.0f}% → {detail} "
                f"(mean={vmean:.1f})"
            )

    raise SystemExit(1 if fail else 0)


if __name__ == "__main__":
    main()
