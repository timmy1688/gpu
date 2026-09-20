# GPU 集合通信模式说明

## 这份文档是干什么的

验收模块 4、模块 9 测的是 **AllReduce**。分布式训练里实际还会用到 ReduceScatter、AllGather、All-to-All、Send/Recv。名称相近，语义不同；面试里需要能说清：**输入输出是什么、和 AllReduce 差在哪、对应哪一种并行**。

> 本文讲定义、数据语义、并行映射和带宽口径。不设及格线。AllReduce 的环与单卡 BusBW 对照见《GPU单机算力性能测试方案.md》第 3.4 节。

公式一律改成中文和代码写法，不写偏导符号。面试时别人问「梯度是什么」，答：**loss 对参数求导的结果，和参数同 shape**。

### 阅读顺序

| 目的 | 章节 |
|------|------|
| rank / world size 是什么 | 第 1.1 节 |
| 术语（梯度、归约、collective） | 第 1 节其余 |
| 八种模式对照 | 第 2、3 节 |
| DP / TP / PP / EP / ZeRO 用哪种 | 第 4 节 |
| AlgBW / BusBW 系数 | 第 5 节 |
| Ring / Tree | 第 6 节 |
| 面试高频问答 | 附录 |

### 约定

- 图例为 **4 个 rank**（GPU0～3）。rank 是什么见 [1.1](#11-rank--world-size--local-rank)。`n` 是参与通信的 rank 数。
- `[ x ]` 表示该 rank 上的一份数据；`[ A | B ]` 表示切成两片。
- **collective**：全体 rank 按同一原语一起做。**P2P**：只有两个 rank 的 Send/Recv。

---

## 目录

- [1. 术语](#1-术语)（先看 rank，再看梯度 / 归约）
- [2. 原语分类](#2-原语分类)
- [3. 各原语的数据语义](#3-各原语的数据语义)
- [4. 与并行策略的对应](#4-与并行策略的对应)
- [5. 通信量与 BusBW](#5-通信量与-busbw)
- [6. 算法实现：Ring 与 Tree](#6-算法实现ring-与-tree)
- [附：常见问题（面试高频）](#附常见问题面试高频)

---

## 1. 术语

集合通信搬的通常是 **参数（parameter / weight）** 或 **梯度（gradient）**。先把 **rank** 钉死，后面所有图都用这个词。

### 1.1 rank / world size / local rank

分布式训练里，**一个进程对应一个编号**，这个编号叫 **rank**。NCCL / `torch.distributed` 按 rank 区分「谁和谁通信」。

| 词 | 是什么 | 取值 |
|----|--------|------|
| **world size** | 这次通信里一共多少个进程 | 例如 8 卡单机 = 8；2 机 × 8 卡 = 16 |
| **rank** | 我是第几个进程，全局唯一 | 0 到 world_size−1 |
| **local rank** | 我在**这台机器上**是第几张卡 | 0 到本机卡数−1，用来 `cuda.set_device` |
| **node rank** | 我是第几台机器 | `torchrun --node_rank`，多机才有 |

一张卡绑一个进程时（本仓库脚本都是这种）：**rank 就是全局 GPU 编号，local rank 就是本机 GPU 编号。** 换算就这一条：

```
rank = node_rank × 每机进程数 + local_rank
```

```
单机 8 卡，torchrun --standalone --nproc_per_node=8

  GPU0  GPU1  GPU2  GPU3  GPU4  GPU5  GPU6  GPU7
  rank0 rank1 rank2 rank3 rank4 rank5 rank6 rank7
  local 0     1     2     3     4     5     6     7
  world size = 8
```

```
两机各 8 卡，torchrun --nnodes=2 --nproc_per_node=8

  机器 A（node_rank=0）              机器 B（node_rank=1）
  GPU0 ... GPU7                      GPU0 ... GPU7
  rank 0 ... 7                       rank 8 ... 15
  local rank 0 ... 7                 local rank 0 ... 7
  world size = 16

  例：机器 B 的 GPU3 → node_rank=1, local_rank=3
      rank = 1 × 8 + 3 = 11
```

环境变量（`torchrun` 会注入）：`RANK`、`WORLD_SIZE`、`LOCAL_RANK`、`LOCAL_WORLD_SIZE`。直接 `python` 跑分布式脚本却没设这些，就会报 `RANK expected`。绑卡用 `cuda.set_device(local_rank)`，**不要** `set_device(rank)`——多机时 rank 会大于本机卡数，直接越界。

rank **不是**：

| 常被说成 | 实际是 |
|----------|--------|
| 卡的型号 / 档次 | A800、5090 是硬件，和 rank 无关 |
| 优先级 | rank 0 只是编号最小，常当主进程打日志、存 ckpt，权限并不更高 |
| `cuda:0` 这种设备号 | 那是 **local rank**。第二台机器的 `cuda:0` 是 rank 8 |

通信组（process group）里的每个进程都有自己的 rank。默认那一组覆盖全部进程，world size 就是总进程数；张量并行还会再切出更小的组，组内重新从 0 编号。

面试：*rank is the global process index in a process group; world size is the process count; local rank is the GPU index on this node. rank = node_rank × nproc_per_node + local_rank.*

### 1.2 参数 / 权重（parameter, weight）

模型里那些**训练过程中会被改掉的数**，代码里一般是 `model.parameters()`，也叫权重 W。

前向用当前参数算出预测；优化器根据梯度改参数。

```
rank 0 上的一层（示意 4 个数）

  参数 W = [ 0.2 ,  1.1 , -0.3 ,  0.8 ]
```

面试：*parameters are the trainable tensors; the optimizer updates them using gradients.*

### 1.3 前向、损失（forward, loss）

**Forward**：把输入 batch 喂进模型，得到预测。

**Loss**：一个标量，衡量预测和标签差多远。越大越差。反向传播从 loss 开始往回算。

```
  输入 batch
      │
      ▼
   模型(参数 W)  ──►  预测  ──►  loss（一个数）
```

### 1.4 反向与梯度（backward, gradient）

**Backward**：从 loss 沿计算图往回走，给**每一个参数**算出一个数，这个数叫 **梯度**。

- 梯度的 **shape 和对应参数完全一样**
- 含义：这个参数往哪边改、改多大力，loss 会下降
- **不是参数本身**。参数是模型现在的值；梯度是「这一 step 该怎么改」

SGD 一步（面试够用）：

```
新参数 = 旧参数 − 学习率 × 梯度
```

学习率就是步子迈多大。

```
  loss
    │  backward
    ▼
  参数:  [ 0.2 ,  1.1 , -0.3 ,  0.8 ]
  梯度:  [ 0.4 , -0.1 ,  0.2 ,  0.0 ]
```

有人会把梯度写成「loss 对参数的导数」。听到 `dL/dW` 或「偏导」，指的就是这件事，不必会写公式。

面试：*gradient is the derivative of loss w.r.t. parameters; same shape as the weights; used to update them.*

### 1.5 为何要跨 rank 同步梯度

**数据并行（DP / DDP）**：每个 rank 拿 **同一份参数**，但 batch 不同，算出来的梯度就不同。

```
          复制的同一份参数 W
         /    |     |     \
      rank0  rank1 rank2 rank3
      batchA batchB batchC batchD
        │      │     │      │
        ▼      ▼     ▼      ▼
      梯度A  梯度B  梯度C  梯度D
```

各 rank 若按自己的梯度更新，参数会越走越开。必须先把几份梯度 **归约** 成一份（通常先 SUM，再除以 n 得到平均），再用同一份平均梯度更新。

### 1.6 归约（reduction）

**Reduction**：多个 **shape 相同** 的张量，按位置做同一种运算，得到 **一份** 同样 shape 的结果。

训练里这个运算几乎总是 **SUM**（相加）。加完除以 n 就是平均。也可以是 MAX / MIN，接口里是 `ReduceOp`。

```
  梯度0 = [0.4]     ╮
  梯度1 = [0.1]     ├──  对位相加（element-wise SUM）
  梯度2 = [0.2]     │
  梯度3 = [0.1]     ╯
                    ▼
  结果    = [0.8]
```

Reduce 的本意就是「多份收成一份」。后面几个名字只是 **结果给谁、给几份** 不同：

| 原语 | 归约之后 |
|------|----------|
| **Reduce** | 只有 root 有完整结果 |
| **AllReduce** | **每个** rank 都有完整结果 |
| **ReduceScatter** | 先得到完整结果，再按 rank **切成 n 片**，rank i 只留第 i 片 |

**All** = 所有 rank 都拿到输出。**Scatter** = 按片分发。

### 1.7 其余高频词

| 术语 | 定义 |
|------|------|
| **root** | Reduce / Broadcast / Gather 里指定的那个 rank |
| **collective** | 全体 rank 一起做的通信（NCCL collective） |
| **P2P** | 点对点 Send/Recv |
| **activation** | 前向各层的中间结果；PP 跨 stage 时要发给下一 stage |
| **token** | 序列里的一个单元；MoE 里每个 token 会路由到某个 expert |
| **rank / world size / local rank** | 见 [1.1](#11-rank--world-size--local-rank)：全局进程号 / 进程总数 / 本机卡号 |
| **shape** | 张量的尺寸，例如 `[4096]` 或 `[8, 1024]` |

---

## 2. 原语分类

```
P2P
  └── Send / Recv

有 root 的 collective
  ├── Broadcast       root 的完整张量 → 每个 rank 一份副本
  ├── Scatter         root 的张量切 n 片 → rank i 拿第 i 片
  ├── Gather          各 rank 一片 → 只有 root 拼成完整
  └── Reduce          各 rank 同 shape 张量 → 只有 root 有归约结果

无特权 root 的 collective
  ├── AllReduce       归约结果在每个 rank 上都完整存在
  ├── AllGather       各 rank 一片 → 每个 rank 都有完整拼接
  ├── ReduceScatter   归约后再切开，rank i 只留第 i 片
  └── All-to-All      rank i 发给 rank j 的是第 j 片（换位子，不是复制）
```

分解关系（面试常问）：

```
AllReduce  =  ReduceScatter  +  AllGather
```

```
各 rank 持有完整梯度
        │
        ▼
 ReduceScatter  →  rank i 只持有梯度的第 i 片（已经 SUM 过）
        │
        ▼
 AllGather      →  各 rank 再次持有完整梯度
        │
        ▼
 等价于一次 AllReduce
```

ZeRO、FSDP 做完 ReduceScatter 先停住，用分片换显存；算某一层需要完整参数时再 AllGather。

---

## 3. 各原语的数据语义

「开始 / 结束」指这次通信的输入和输出。搬了多少字节见第 5 节。

### 3.1 Send / Recv

指定发送方、接收方。只有这两个 rank 参与。

```
开始                         结束

 rank0 [ 激活 ]              rank0 [     ]
          \                  rank1 [ 激活 ]
           \ Send
            ▼
 rank1 [     ]
 rank2 [     ]
 rank3 [     ]
```

用途：Pipeline Parallel 里 **激活前向传递**、**梯度反向传递**。消息通常比 AllReduce 的梯度桶小，瓶颈是 **延迟** 和 pipeline bubble，不是峰值带宽。

### 3.2 Broadcast

root 上有一份完整数据，结束后每个 rank 都有同一份拷贝。

```
开始              结束

 r0 [ W ] root    r0 [ W ]
 r1 [   ]         r1 [ W ]
 r2 [   ]  ====>  r2 [ W ]
 r3 [   ]         r3 [ W ]
```

和 AllGather 的区别：Broadcast 的完整数据 **一开始就在 root**；AllGather 的完整数据是各 rank 的分片 **拼出来的**。

用途：初始化时把同一份参数发到各 rank。

### 3.3 Scatter

root 上有一份长数据，按 rank 切开。rank i 拿到第 i 片，各片不重叠。

```
开始                          结束

 r0 [ A | B | C | D ] root    r0 [ A ]
 r1 [               ]         r1 [ B ]
 r2 [               ]  ====>  r2 [ C ]
 r3 [               ]         r3 [ D ]
```

```
Broadcast: 每个 rank 得到完整数据（有冗余）
Scatter:   每个 rank 得到 1/n（无冗余）
```

### 3.4 Gather

Scatter 的反过程：各 rank 交一片，只有 root 拼成完整。

```
开始                 结束

 r0 [ A ]            r0 [ A | B | C | D ]  root
 r1 [ B ]    ====>   r1 [               ]
 r2 [ C ]            r2 [               ]
 r3 [ D ]            r3 [               ]
```

### 3.5 Reduce

输入：每个 rank 一份 **shape 相同** 的数据。  
输出：只有 root 拿到归约结果（默认对位相加）。

```
 r0 [ 3 ] ─┐
 r1 [ 2 ] ─┼─ SUM ─►  r0 [ 10 ]
 r2 [ 1 ] ─┤          r1 [    ]
 r3 [ 4 ] ─┘          r2 [    ]
                      r3 [    ]
```

Reduce 是 AllReduce 的前半：先得到一份结果，再决定要不要发给所有人。训练主路径上单独用得少。

### 3.6 AllReduce

先归约，再让 **每个 rank** 都拿到同一份完整结果。等价于 Reduce + Broadcast；实现上常常是 ReduceScatter + AllGather。

```
开始            结束

 r0 [ 3 ]       r0 [ 10 ]
 r1 [ 2 ] ====> r1 [ 10 ]
 r2 [ 1 ]       r2 [ 10 ]
 r3 [ 4 ]       r3 [ 10 ]
```

用到梯度上：

```
 梯度0、梯度1、梯度2、梯度3
        │
        ▼
 AllReduce(SUM)  →  每个 rank 都是同一份「梯度和」
        │
        ▼
 再除以 n，得到平均梯度
 各 rank 用同一份平均梯度更新参数
```

这是 **DDP** 的标准同步。环怎么转、BusBW 为何对照单卡，见单机方案 3.4 节。

### 3.7 AllGather

输入：rank i 只有第 i 片。  
输出：每个 rank 都有各片 **拼接** 后的完整数据。

**只拼接，不加法。**

```
开始                 结束

 r0 [ A ]            r0 [ A | B | C | D ]
 r1 [ B ]    ====>   r1 [ A | B | C | D ]
 r2 [ C ]            r2 [ A | B | C | D ]
 r3 [ D ]            r3 [ A | B | C | D ]
```

| | 谁有完整结果 | 怎么合并 |
|--|-------------|----------|
| Gather | 只有 root | 拼接 |
| AllGather | 每个 rank | 拼接 |
| AllReduce | 每个 rank | **对位运算（通常相加）** |
| Broadcast | 每个 rank | 复制 root 本来就有的完整数据 |

用途：

- **Tensor Parallel**：一层的矩阵切到多卡后，用 AllGather（或 AllReduce，看切法）得到完整 activation
- **FSDP / ZeRO-3**：算某一层前 AllGather 该层参数，用完释放

### 3.8 ReduceScatter

输入：每个 rank 一份完整、同 shape 的数据（和 AllReduce 输入一样）。  
过程：按列（按片）做归约，再把第 i 片留给 rank i。  
输出：rank i 只有结果的 1/n。

```
           第0片  第1片  第2片  第3片
 r0         a0     a1     a2     a3
 r1         b0     b1     b2     b3
 r2         c0     c1     c2     c3
 r3         d0     d1     d2     d3
            │      │      │      │
            ▼      ▼      ▼      ▼     同一列相加
           s0     s1     s2     s3
            │      │      │      │
            ▼      ▼      ▼      ▼     按 rank 切开
 r0 [ s0 ]
 r1 [ s1 ]
 r2 [ s2 ]
 r3 [ s3 ]
```

和 AllReduce：

```
AllReduce:      每个 rank 都有 [ s0|s1|s2|s3 ]   显存按完整参数计
ReduceScatter:  rank i 只有 s_i                   显存变成 1/n
```

ZeRO、FSDP 的梯度路径走 ReduceScatter。  
**AllReduce = ReduceScatter + AllGather**，NCCL 的 AllReduce 实现也经常按这两步做。

### 3.9 All-to-All

每个 rank 把自己的数据切成 n 片，第 j 片发给 rank j。输出是「所有人发给自己的那些片」拼起来。是 **换位子**，不是复制。

```
输入（按「寄给谁」切）

        给0    给1    给2    给3
 r0     0→0    0→1    0→2    0→3
 r1     1→0    1→1    1→2    1→3
 r2     2→0    2→1    2→2    2→3
 r3     3→0    3→1    3→2    3→3

输出（竖着收「寄给我的」）

 r0  [ 0→0 | 1→0 | 2→0 | 3→0 ]
 r1  [ 0→1 | 1→1 | 2→1 | 3→1 ]
 r2  [ 0→2 | 1→2 | 2→2 | 3→2 ]
 r3  [ 0→3 | 1→3 | 2→3 | 3→3 ]
```

```
AllGather:  我的 A 复制到所有 rank          （复制）
All-to-All: 我的第 j 片只到 rank j          （交换）
```

每个 rank 要跟另外 n-1 个 rank 各发一块。交换机上容易出现 **incast**（很多人同时打向同一个接收方）。

用途：**Expert Parallel / MoE**。token 按 gating 送到持有对应 expert 的 rank，算完再 All-to-All 换回来。

---

## 4. 与并行策略的对应

切的对象不一样：

| 策略 | 切什么 | 一个 rank 上有什么 | 主通信 |
|------|--------|-------------------|--------|
| **DP / DDP** | batch | 完整参数 | 反向后 **AllReduce** 梯度 |
| **ZeRO / FSDP** | 参数 / 梯度 / 优化器状态 | 各 1/n | **ReduceScatter** 梯度，按需 **AllGather** 参数 |
| **TP** | 一层里矩阵的行或列 | 该层的 1/n | 层内 **AllReduce 或 AllGather**（activation） |
| **PP** | 连续的若干层（stage） | 这几层 | stage 交界 **Send/Recv** |
| **EP** | MoE 的 expert | 一部分 expert | **All-to-All** token |

```
一步（多种并行叠在一起时）

  各 rank 不同 micro-batch          DP
        │
        ▼
  本机 stage 里的若干层             一个 PP stage
        │  层内 TP: AllReduce / AllGather（通常走 NVLink）
        │  层内 MoE: All-to-All（常走网卡）
        ▼
  Send(激活) ──► 下一个 PP stage
        │
        ▼
  反向 Recv(激活的梯度)
        │
        ▼
  AllReduce 或 ReduceScatter(参数梯度)    DP / ZeRO
        │
        ▼
  optimizer.step()
```

面试可以这样说：

- DDP：用 AllReduce 同步梯度
- FSDP：ReduceScatter 把梯度切开，算之前 AllGather 把参数拼回来
- TP：一层内部对 activation 做 AllReduce 或 AllGather
- PP：stage 之间 P2P
- MoE：All-to-All 路由 token

模块 4 / 9 只覆盖 AllReduce。TP / PP / MoE 的流量形状不同，AllReduce 达标不能外推。

---

## 5. 通信量与 BusBW

每个 rank 对外「这一份数据」的大小记为 S 字节（AllReduce / Reduce 是完整张量；AllGather 按 NCCL 口径是 **拼完之后** 的完整大小）。

```
AlgBW = S / 耗时
```

链路上实际跑的量因原语而异。NCCL 再乘一个系数得到 **BusBW**，才能和 **单卡单向出口**（NVLink 或网卡）比：

| 原语 | 每个 rank 大约发出 | BusBW |
|------|-------------------|--------|
| Send/Recv | S | 等于 AlgBW |
| Broadcast / Reduce | 大约 S，摊到各条边上 | AlgBW × (n−1)/n |
| AllGather / ReduceScatter | S × (n−1)/n | AlgBW × (n−1)/n |
| AllReduce | 大约 2S × (n−1)/n（走两趟） | AlgBW × 2(n−1)/n |
| All-to-All | S × (n−1)/n | AlgBW × (n−1)/n |

8 卡：AllReduce 系数 1.75，AllGather / All-to-All 系数 0.875。

同一条链路、同样的 S 和耗时，AllReduce 报出来的 BusBW 大约是 AllGather 的两倍——因为 AllReduce 多一趟 ReduceScatter。对比硬件必须先看清测的是哪种。

对照对象仍是 **单卡单向带宽**，不是 n 张卡加总。理由见单机方案 3.4 节。

---

## 6. 算法实现：Ring 与 Tree

第 3 节是 **结果长什么样**。NCCL 对同一种 collective 可以用不同算法（`NCCL_ALGO`）：RING、TREE、NVLS 等。

**Ring AllReduce**  
rank 排成环，每步向后一个 Send、从前一个 Recv。一共 2×(n−1) 步（ReduceScatter n−1 步 + AllGather n−1 步）。带宽容易跑满，延迟随 n 线性增加。图见单机方案 3.4。

**Tree**  
沿树做 reduce / broadcast。步数大约是 log(n)，小消息、rank 很多时延迟更好；大消息带宽通常略低于 ring。

```
        r0
       /  \
     r1    r2
    / \      \
  r3  r4     r5
```

验收用默认算法即可。锁 `NCCL_ALGO` 只适合对比实验。

---

## 附：常见问题（面试高频）

**Q：rank、world size、local rank 分别是什么？差在哪？**  
A：rank 是进程在通信组里的全局编号，从 0 到 world_size−1。world size 是进程总数。local rank 是本机 GPU 编号，用来 `cuda.set_device`。换算：`rank = node_rank × nproc_per_node + local_rank`。两机 8 卡：world size=16，第二台 GPU0 是 rank 8、local rank 0。rank 不是优先级，也不是卡型号；`cuda:0` 是 local rank，不是全局 rank。

**Q：梯度是什么？和参数是什么关系？**  
A：梯度是 loss 对参数求导的结果，和参数同 shape。参数是模型当前的值；梯度是这个 batch 上「该怎么改参数」。DDP 通信的是梯度，不是参数。FSDP 里 AllGather 的才是参数分片。别人若说 dL/dW，指的就是梯度。

**Q：归约（Reduce）是什么？**  
A：多个同 shape 张量按位置做同一种运算（训练里通常 SUM），得到一份结果。Reduce 只把结果放在 root；AllReduce 每个 rank 都有完整结果；ReduceScatter 是归约后再按 rank 切开。

**Q：AllReduce 和 AllGather 的区别？**  
A：AllReduce 要求输入同 shape，输出是对位归约，shape 不变。AllGather 输入是分片，输出是拼接，长度大约变成 n 倍，**不做加法**。AllReduce 链路上大约多走一倍（ReduceScatter + AllGather）。

**Q：为什么说 AllReduce = ReduceScatter + AllGather？**  
A：先按片相加，第 i 片留给 rank i（RS），再把各片拼回每个 rank（AG），每个 rank 就有完整的加总结果，和 AllReduce 一样。ZeRO / FSDP 省显存的办法就是做完 RS 先不 AG。

**Q：DDP、FSDP、TP、PP、MoE 各用什么通信？**  
A：DDP：反向 AllReduce 梯度。FSDP/ZeRO：ReduceScatter 梯度，计算前 AllGather 参数。TP：层内对 activation 做 AllReduce 或 AllGather，一般走节点内 NVLink。PP：stage 之间 Send/Recv。MoE：All-to-All 路由 token。

**Q：为什么 All-to-All 比 AllReduce 更容易打满网络？**  
A：Ring AllReduce 每个 rank 同时只跟两个邻居通信。All-to-All 几乎跟所有人对打，交换机上容易 incast。小规模 AllReduce 达标，不能推断大规模 All-to-All。

**Q：BusBW 为什么和单卡带宽比，不和整机比？**  
A：NCCL 的 BusBW 已经折成「每个 rank 的单向有效带宽」，和单卡 NVLink / 网卡出口同一口径。n 个 rank 是 n 条并行出口，不是一条 n 倍带宽的链路。详见单机方案 3.4。

**Q：Ring 和 Tree 怎么选？**  
A：大消息、要跑满带宽用 Ring（步数随 n 线性涨）。小消息、rank 很多、在乎延迟用 Tree（步数大约 log n）。NCCL 默认会自己选；验收不用锁 `NCCL_ALGO`。

**Q：绑卡为什么必须用 local rank，不能用 rank？**  
A：`cuda.set_device` 要的是本机设备号，范围是 0～本机卡数−1。多机时全局 rank 会超过这个范围（第二台的 rank 8 对应本机 `cuda:0`），用 rank 绑卡会越界。
