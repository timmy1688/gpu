# 容器化跑法：Docker 与 Kubernetes

把《GPU单机算力性能测试方案》和《GPU多机RDMA网络性能测试方案》的脚本装进容器运行。
镜像只建一个，Docker 和 K8s 共用。

```
deploy/
├── Dockerfile              # 单机 + 多机共用镜像
├── docker/
│   ├── run-single.sh       # 单机（模块 1-6）
│   └── run-rdma.sh         # 多机 RDMA（模块 7-9）
└── k8s/
    ├── single-node-vcjob.yaml     # 单机 8 卡（模块 1-6）
    ├── multinode-nccl-vcjob.yaml  # 多机 NCCL（模块 9）
    ├── perftest-vcjob.yaml        # 裸带宽（模块 8）
    └── rdma-hwcheck.yaml          # RDMA 硬件检查（模块 7，每节点）
```

---

## 0. 前提

| 项 | Docker | Kubernetes |
|----|--------|-----------|
| GPU 访问 | 装 nvidia-container-toolkit | 装 **GPU Operator**（提供 `nvidia.com/gpu`） |
| 调度 | — | 装 **Volcano**（`schedulerName: volcano`） |
| RDMA | 宿主机装好驱动 | 同左；本方案用 **hostNetwork + privileged** 透传 |
| GDR | **宿主机** `modprobe nvidia_peermem` | 同左（内核模块，容器里装不了） |

> GDR 依赖的 `nvidia_peermem` 是内核模块，容器共享宿主内核，所以必须在**宿主机**加载。
> 没加载不会报错，但多机带宽会明显偏低，模块 7 会给出 WARN。

---

## 1. 构建镜像

```bash
# 在仓库根目录（scripts/ 和 requirements.txt 要在构建上下文里）
docker build -f deploy/Dockerfile -t gpu-acceptance-test:latest .

# 换 NGC 基线版本
docker build -f deploy/Dockerfile \
  --build-arg BASE_IMAGE=nvcr.io/nvidia/pytorch:25.06-py3 \
  -t gpu-acceptance-test:latest .
```

推到你的镜像仓库，供 K8s 拉取：

```bash
docker tag gpu-acceptance-test:latest your-registry/gpu-acceptance-test:latest
docker push your-registry/gpu-acceptance-test:latest
```

K8s 的四个 manifest 里 `image:` 都写的 `your-registry/gpu-acceptance-test:latest`，
apply 前替换成你的实际地址（`sed -i 's#your-registry#harbor.example.com/lib#' deploy/k8s/*.yaml`）。

---

## 2. Docker 跑法

### 2.1 单机（模块 1-6）

```bash
# 全套
bash deploy/docker/run-single.sh

# 只跑某个模块
bash deploy/docker/run-single.sh python3 scripts/singlenode/02_gpu_burn.py

# 调节参数（和 run_all.sh 约定一致）
NPROC=8 SEQ=2048 bash deploy/docker/run-single.sh
```

脚本已封装 `--gpus all --ipc=host --shm-size=16g --ulimit memlock=-1`。这几个缺一个都可能让多卡测试莫名失败——NCCL 靠共享内存做卡间通信，默认的 64MB `/dev/shm` 不够。

### 2.2 多机 RDMA（模块 7-9）

每台机器各起一个容器，用 `--net=host --privileged` 直连宿主机网卡。

```bash
# 模块 7：每台都跑
bash deploy/docker/run-rdma.sh python3 scripts/multinode/07_rdma_hwcheck.py

# 模块 8：先 server 后 client
# A 机
bash deploy/docker/run-rdma.sh python3 scripts/multinode/08_ib_bw.py --role server
# B 机
bash deploy/docker/run-rdma.sh python3 scripts/multinode/08_ib_bw.py --role client --peer <A机IP>

# 模块 9：每台都跑，node_rank 递增。nccl 子命令会把 torchrun 拼好
# 主节点
NNODES=2 NODE_RANK=0 MASTER_ADDR=<主节点IP> bash deploy/docker/run-rdma.sh nccl
# 第二台
NNODES=2 NODE_RANK=1 MASTER_ADDR=<主节点IP> bash deploy/docker/run-rdma.sh nccl
```

---

## 3. Kubernetes 跑法（Volcano）

apply 前先把镜像地址替换好（见第 1 节）。

### 3.1 单机（模块 1-6）

```bash
kubectl apply -f deploy/k8s/single-node-vcjob.yaml
kubectl logs -f pod/gpu-single-node-test-runner-0
```

`minAvailable: 1` 用 gang 调度保证 8 卡资源一次到位，不会占着半台机器空等。

### 3.2 RDMA 硬件检查（模块 7，每节点）

```bash
kubectl apply -f deploy/k8s/rdma-hwcheck.yaml
kubectl logs -l app=rdma-hwcheck --prefix --tail=-1   # 各节点结果
kubectl delete -f deploy/k8s/rdma-hwcheck.yaml        # 看完清理
```

DaemonSet 每节点一个 Pod，检查跑完 `sleep` 住保持 Running，方便随时看日志。

### 3.3 裸带宽（模块 8）

```bash
kubectl apply -f deploy/k8s/perftest-vcjob.yaml
kubectl logs -f pod/rdma-perftest-client-0     # 判定看 client 端
```

两个 task（server/client）经 anti-affinity 分到不同节点。client 靠 svc 插件注入的 `VC_SERVER_HOSTS` 找到 server；hostNetwork 下若主机名解析不了，把 client 命令里的 `--peer` 手填成 server 节点 IP。

### 3.4 多机 NCCL（模块 9）

```bash
kubectl apply -f deploy/k8s/multinode-nccl-vcjob.yaml
kubectl logs -f pod/gpu-multinode-nccl-master-0
```

改节点数：调 `worker.replicas` 和 `minAvailable`（= master 1 + worker 数）。

**这里有个容易踩的语义坑**（manifest 里也注了）：Volcano pytorch 插件注入的 `WORLD_SIZE` 是**节点数**、`RANK` 是**节点序号**，和 torchrun 的语义不同。所以容器里不是让脚本直接读，而是用它们喂给 `torchrun`：

```bash
torchrun --nnodes=$WORLD_SIZE --node_rank=$RANK --nproc_per_node=8 \
         --master_addr=$MASTER_ADDR --master_port=$MASTER_PORT \
         scripts/multinode/09_nccl_multinode.py
```

再由 torchrun 生成脚本真正要读的全局 `RANK`/`WORLD_SIZE`。另外这个 job **只能有 master + worker 两种 task**，多加别的会让 `WORLD_SIZE` 算错。

---

## 4. 排查

| 现象 | 原因 | 处理 |
|------|------|------|
| 多卡测试卡住或 NCCL 报 shm 错 | `/dev/shm` 太小 | Docker 加 `--ipc=host`；K8s 已挂 16Gi emptyDir |
| 模块 9 带宽只有十分之一 | 回落到了 TCP | 看结论里的传输层判定，查 `NCCL_IB_HCA`、GDR 是否加载 |
| 模块 7 报找不到 RDMA 设备 | sysfs 没透传 | 确认挂了 `/sys/class/infiniband`、Pod 是 privileged |
| K8s Pod 一直 Pending | gang 调度资源不够 | 确认有足够 GPU 节点，`kubectl describe` 看 Volcano 事件 |
| 模块 8 client 连不上 server | hostNetwork 下主机名解析失败 | `--peer` 手填 server 节点 IP |
| 多机建连超时 | 各 Pod 启动间隔太大 | pytorch 插件的 `wait-master-enabled=true` 已缓解；仍失败查网络 |
