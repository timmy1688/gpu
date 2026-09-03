#!/usr/bin/env python3
"""冒烟：Qwen2.5-0.5B，多卡 DDP。只判定能否跑通。

  torchrun --standalone --nproc_per_node=8 scripts/singlenode/05_smoke_qwen.py

无网时用内置 config 随机初始化（冒烟不依赖权重）。
"""
from __future__ import annotations

import os

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from transformers import Qwen2Config, Qwen2ForCausalLM

MODEL = "Qwen/Qwen2.5-0.5B"
STEPS = 50
SEQ, BS = 256, 2

# 官方 Qwen2.5-0.5B 结构（离线兜底）
QWEN25_05B = dict(
    vocab_size=151936,
    hidden_size=896,
    intermediate_size=4864,
    num_hidden_layers=24,
    num_attention_heads=14,
    num_key_value_heads=2,
    max_position_embeddings=32768,
    rms_norm_eps=1e-6,
    rope_theta=1000000.0,
    tie_word_embeddings=True,
)


def build_model(rank: int):
    try:
        from transformers import AutoModelForCausalLM

        model = AutoModelForCausalLM.from_pretrained(
            MODEL, torch_dtype=torch.bfloat16, local_files_only=True
        )
        if rank == 0:
            print(f"loaded weights(cache): {MODEL}")
        return model
    except Exception as exc:
        if rank == 0:
            print(f"WARN: 无本地权重，用内置 config 随机初始化（{exc}）")
        cfg = Qwen2Config(**QWEN25_05B)
        return Qwen2ForCausalLM(cfg).to(dtype=torch.bfloat16)


def main() -> None:
    dist.init_process_group("nccl")
    rank = dist.get_rank()
    local = int(os.environ.get("LOCAL_RANK", rank))
    torch.cuda.set_device(local)

    model = build_model(rank).cuda()
    model = DDP(model, device_ids=[local])
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    vocab = model.module.config.vocab_size
    x = torch.randint(0, vocab, (BS, SEQ), device="cuda")

    for step in range(STEPS):
        opt.zero_grad(set_to_none=True)
        loss = model(x, labels=x).loss
        if not torch.isfinite(loss):
            raise RuntimeError(f"loss 非有限: {loss.item()}")
        loss.backward()
        opt.step()
        if rank == 0 and step % 10 == 0:
            print(f"step={step} loss={loss.item():.4f}")

    if rank == 0:
        print("SMOKE PASS  model=Qwen2.5-0.5B")
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
