# GPU 验收测试

四份文档、两套脚本。先装环境，再按机型跑对应模块。

| 文档 | 覆盖 | 代码 |
|------|------|------|
| [GPU单机算力性能测试方案.md](GPU单机算力性能测试方案.md) | 模块 1～6：硬件、算力、H2D、单机 AllReduce、冒烟、7B 吞吐 | `scripts/singlenode/` |
| [GPU多机RDMA网络性能测试方案.md](GPU多机RDMA网络性能测试方案.md) | 模块 7～9：RDMA 检查、裸带宽、多机 AllReduce | `scripts/multinode/` |
| [GPU集合通信模式说明.md](GPU集合通信模式说明.md) | rank / 原语 / DP·TP·PP·MoE，不设及格线 | — |
| [常见NVIDIA显卡性能指标.md](常见NVIDIA显卡性能指标.md) | A100/A800、H100/H800、H200、B200、B300、5090 规格速查 | — |

主案例：**A800**、**RTX 5090**。容器跑法见 [deploy/README.md](deploy/README.md)。

## 环境

依赖清单在仓库根目录，不要照抄某台机器的 conda 路径。

```bash
bash scripts/setup_env.sh                 # 没有 conda 再加 --install-miniforge
# 按脚本打印的路径激活
conda activate gpu-perf
python -c "import torch,transformers; print(torch.__version__, torch.cuda.is_available())"
```

- `requirements.txt`：`transformers`、`numpy`（**不含** torch）
- `environment.yml`：conda 环境骨架
- torch 必须按卡型从 pytorch.org 装 CUDA 轮子（5090 → cu128，A800 → cu124），见单机文档第 1.1 节
