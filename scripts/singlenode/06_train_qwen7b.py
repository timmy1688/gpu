#!/usr/bin/env python3
"""真实吞吐：Qwen2.5-7B，多卡 FSDP。自动认卡型套通过线。

  torchrun --standalone --nproc_per_node=8 scripts/singlenode/06_train_qwen7b.py

TFLOP/s/GPU = 6N * 全局 tokens/s / n_gpu / 1e12
A800：peak 312 / ≥100；5090：peak 210 / ≥70
无网时用内置 config 随机初始化（吞吐公式仍有效）。
"""
from __future__ import annotations

import argparse
import functools
import os
import re
import time

import torch
import torch.distributed as dist
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.fsdp import MixedPrecision
from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy
from transformers import Qwen2Config, Qwen2ForCausalLM
from transformers.models.qwen2.modeling_qwen2 import Qwen2DecoderLayer

MODEL = "Qwen/Qwen2.5-7B"
# 5090 32G：默认 1024；A800 80G 可用环境变量 SEQ=2048
SEQ = int(os.environ.get("SEQ", "1024"))
BS = int(os.environ.get("BS", "1"))
WARMUP, STEPS = 5, 20

# 官方 Qwen2.5-7B 结构（离线兜底）
QWEN25_7B = dict(
    vocab_size=152064,
    hidden_size=3584,
    intermediate_size=18944,
    num_hidden_layers=28,
    num_attention_heads=28,
    num_key_value_heads=4,
    max_position_embeddings=8192,
    rms_norm_eps=1e-6,
    rope_theta=1000000.0,
    tie_word_embeddings=False,
)

PROFILES = {
    "a800": {"peak": 312.0, "pass": 100.0},
    "a100": {"peak": 312.0, "pass": 100.0},
    "rtx5090": {"peak": 210.0, "pass": 70.0},
    "rtx4090": {"peak": 165.0, "pass": 55.0},
}


def detect(name: str) -> tuple[str, dict]:
    for pat, key in (
        (r"A800", "a800"),
        (r"A100", "a100"),
        (r"5090", "rtx5090"),
        (r"4090", "rtx4090"),
    ):
        if re.search(pat, name, re.I):
            return f"{key}(auto)", dict(PROFILES[key])
    return "generic(auto)", {"peak": 0.0, "pass": 0.0}


def build_model(rank: int):
    try:
        from transformers import AutoModelForCausalLM

        model = AutoModelForCausalLM.from_pretrained(
            MODEL, torch_dtype=torch.bfloat16, local_files_only=True
        )
        if rank == 0:
            print(f"loaded weights(cache): {MODEL}")
        return model, False  # on CPU, full weights
    except Exception as exc:
        if rank == 0:
            print(f"WARN: 无本地权重，meta 随机初始化，吞吐仍有效（{exc}）")
        cfg = Qwen2Config(**QWEN25_7B)
        with torch.device("meta"):
            model = Qwen2ForCausalLM(cfg)
        return model, True  # meta → FSDP param_init_fn


def param_init_fn(module: torch.nn.Module) -> None:
    """把 meta 参数落到当前 CUDA 并随机初始化（吞吐不依赖真实权重）。"""
    module.to_empty(device=torch.cuda.current_device(), recurse=False)
    for p in module.parameters(recurse=False):
        if p.dim() >= 2:
            torch.nn.init.xavier_uniform_(p)
        else:
            torch.nn.init.zeros_(p)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--pass-tflops", type=float, default=None)
    p.add_argument("--peak-tflops", type=float, default=None)
    args, _ = p.parse_known_args()
    return args


def main() -> None:
    args = parse_args()
    dist.init_process_group("nccl")
    rank = dist.get_rank()
    local = int(os.environ.get("LOCAL_RANK", rank))
    torch.cuda.set_device(local)
    name = torch.cuda.get_device_name(local)
    label, cfg = detect(name)
    if args.peak_tflops is not None:
        cfg["peak"] = args.peak_tflops
    if args.pass_tflops is not None:
        cfg["pass"] = args.pass_tflops

    if rank == 0:
        print(f"Train  {MODEL}  profile={label}  name={name}  peak={cfg['peak']}  pass={cfg['pass']}")

    # meta/CPU 构建，FSDP 分片上卡（避免 8 份整模撑爆内存）
    model, is_meta = build_model(rank)
    n_params = sum(p.numel() for p in model.parameters())
    fsdp_kwargs = dict(
        device_id=local,
        auto_wrap_policy=functools.partial(
            transformer_auto_wrap_policy,
            transformer_layer_cls={Qwen2DecoderLayer},
        ),
        mixed_precision=MixedPrecision(
            param_dtype=torch.bfloat16,
            reduce_dtype=torch.bfloat16,
            buffer_dtype=torch.bfloat16,
        ),
        use_orig_params=True,
    )
    if is_meta:
        fsdp_kwargs["param_init_fn"] = param_init_fn
    model = FSDP(model, **fsdp_kwargs)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    vocab = model.config.vocab_size
    x = torch.randint(0, vocab, (BS, SEQ), device="cuda")

    def run_n(n: int) -> None:
        for _ in range(n):
            opt.zero_grad(set_to_none=True)
            loss = model(x, labels=x).loss
            loss.backward()
            opt.step()

    run_n(WARMUP)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    run_n(STEPS)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0

    world = dist.get_world_size()
    tokens = STEPS * BS * SEQ * world
    tok_s = tokens / elapsed
    tflops_per_gpu = 6.0 * n_params * tok_s / world / 1e12
    if rank == 0:
        mfu = (tflops_per_gpu / cfg["peak"] * 100) if cfg["peak"] > 0 else 0.0
        print(
            f"model={MODEL}  params={n_params/1e9:.2f}B  seq={SEQ}  bs/gpu={BS}\n"
            f"tokens/s={tok_s:.0f}  TFLOP/s/GPU={tflops_per_gpu:.1f}  MFU={mfu:.1f}%\n"
            f"formula: 6N*tokens_per_sec/n_gpu/1e12  pass_line={cfg['pass']}"
        )
        if cfg["pass"] <= 0:
            print("SKIP  未设通过线")
        elif tflops_per_gpu >= cfg["pass"]:
            print("PASS")
        else:
            print("FAIL")
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
