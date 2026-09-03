#!/usr/bin/env python3
"""多卡 AllReduce（PyTorch/NCCL）。自动认卡：A800≥130，5090≥5。

  python3 scripts/singlenode/04_allreduce.py
  python3 scripts/singlenode/04_allreduce.py --pass-busbw 5
"""
from __future__ import annotations

import argparse
import os
import re
import time

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

NBYTES = 1 << 30  # 每卡 1GiB
WARMUP, ITERS = 5, 20


def pass_line(name: str) -> float:
    if re.search(r"A800|A100", name, re.I):
        return 130.0
    if re.search(r"5090|4090", name, re.I):
        return 5.0
    return 0.0


def worker(rank: int, world: int, q: mp.Queue) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = os.environ.get("MASTER_PORT", "29501")
    dist.init_process_group("nccl", rank=rank, world_size=world)
    torch.cuda.set_device(rank)

    x = torch.ones(NBYTES // 2, dtype=torch.bfloat16, device="cuda")
    for _ in range(WARMUP):
        dist.all_reduce(x, op=dist.ReduceOp.SUM)
    torch.cuda.synchronize()

    t0 = time.perf_counter()
    for _ in range(ITERS):
        dist.all_reduce(x, op=dist.ReduceOp.SUM)
    torch.cuda.synchronize()
    dt = (time.perf_counter() - t0) / ITERS

    algbw = NBYTES / dt / 1e9
    busbw = algbw * 2 * (world - 1) / world
    if rank == 0:
        q.put((algbw, busbw, dt * 1e3))
    dist.destroy_process_group()


def main() -> int:
    ap = argparse.ArgumentParser(description="AllReduce BusBW")
    ap.add_argument("--pass-busbw", type=float, default=None)
    ap.add_argument("--ngpu", type=int, default=None)
    args = ap.parse_args()

    n = args.ngpu or torch.cuda.device_count()
    assert n >= 2, "AllReduce 至少 2 张卡"
    name = torch.cuda.get_device_name(0)
    need = args.pass_busbw if args.pass_busbw is not None else pass_line(name)

    print(f"AllReduce  1GiB×{n}  name={name}  pass_line={need} GB/s")

    q: mp.Queue = mp.Queue()
    mp.spawn(worker, args=(n, q), nprocs=n, join=True)
    algbw, busbw, ms = q.get()
    print(f"algbw={algbw:.2f} GB/s  busbw={busbw:.2f} GB/s  ms/iter={ms:.2f}")

    if need <= 0:
        print("SKIP  未设通过线")
        return 0
    if busbw >= need:
        print("PASS")
        return 0
    print(f"FAIL  {busbw:.2f} < {need}")
    return 1


if __name__ == "__main__":
    # CUDA + fork 不安全，统一 spawn
    mp.set_start_method("spawn", force=True)
    raise SystemExit(main())
