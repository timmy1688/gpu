# GPU 验收测试镜像：单机（模块 1-6）+ 多机 RDMA（模块 7-9）共用一个镜像。
#
# 基线用 NGC PyTorch 镜像，它把 CUDA / cuDNN / NCCL / PyTorch 的版本对齐测过，
# 省得自己拼版本踩 NCCL 不兼容。版本可在构建时覆盖：
#   docker build --build-arg BASE_IMAGE=nvcr.io/nvidia/pytorch:25.06-py3 ...
#
# NGC 镜像通常已带 rdma-core / perftest，这里再显式装一遍，换别的基线也不会缺。
ARG BASE_IMAGE=nvcr.io/nvidia/pytorch:24.12-py3
FROM ${BASE_IMAGE}

LABEL org.opencontainers.image.title="gpu-acceptance-test" \
      org.opencontainers.image.description="单机算力 + 多机 RDMA 验收测试"

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1

# RDMA 用户态工具：
#   perftest            -> ib_write_bw 等裸带宽工具（模块 8）
#   ibverbs-utils       -> ibv_devinfo（模块 7 的兜底）
#   infiniband-diags    -> ibstat / sminfo（IB 子网管理器检查）
#   rdma-core           -> libibverbs 运行时
RUN apt-get update && apt-get install -y --no-install-recommends \
        perftest \
        ibverbs-utils \
        infiniband-diags \
        rdma-core \
        pciutils \
        kmod \
    && rm -rf /var/lib/apt/lists/*

# Python 依赖与宿主机相同，清单在仓库根目录 requirements.txt。
# 基线镜像已带 CUDA 版 torch，这里只补 transformers / numpy。
WORKDIR /workspace/gpu-test
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY scripts/ ./scripts/

# 让脚本可执行；有的从 git 拉出来会丢失 +x 位
RUN chmod +x scripts/singlenode/*.py scripts/singlenode/*.sh scripts/multinode/*.py scripts/multinode/*.sh 2>/dev/null || true

# 默认打印用法，避免误跑。真正的入口由 run 脚本 / K8s manifest 指定。
CMD ["bash", "-lc", "echo '用法见 deploy/README.md：单机跑 scripts/singlenode/run_all.sh，多机见 scripts/multinode/'; echo; nvidia-smi -L || true"]
