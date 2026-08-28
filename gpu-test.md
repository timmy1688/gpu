# 8 卡 A800 单机算力性能测试方案

验收一台 **8×A800-80GB** 训练机：硬件是否齐、单卡算不算得动、拷贝和通信快不快、Qwen 能不能跑、真训有多快。

只测单机，不测跨机。模型统一用 Qwen：冒烟 **Qwen2.5-0.5B**，吞吐 **Qwen2.5-7B**。

脚本都写在各模块里，复制到机器上就能跑。仓库 `scripts/` 里是同一套文件。

---

## 名词：PCIe 和 NVLink 是啥

机器里数据要搬家，主要走两条路，别混。

```
CPU 内存  ----PCIe---->  GPU 显存  ----NVLink---->  另一张 GPU 显存
              ↑                        ↑
         卡和主机之间               卡和卡之间
         Copy 测这条               AllReduce 测这条
```

**PCIe**（PCI Express，有人写成 PCle / pcle，都是它）  
电脑主板上的通用高速总线，用来把显卡、网卡插到 CPU 这边。本方案里它只负责 **GPU ↔ 主机内存**。  
宽度用 **lane（条）** 表示：x16 就是 16 条并行的线。代数是 **Gen3 / Gen4 / Gen5**，一代比一代快。A800 是 **Gen4 × 16 条**，一个方向大约 32 GB/s。GPU Copy（H2D / D2H）测的就是这条。

**NVLink**  
NVIDIA 自己的卡间高速互联，比 PCIe 快一截，专门给 **GPU ↔ GPU** 用。多卡训练时梯度要汇总（AllReduce），走的是这条，不走 PCIe。  
A800 每张卡 8 条 NVLink，双向合计 **400 GB/s**。`nvidia-smi topo` 里卡与卡之间写 **NV4**，表示这一对卡绑了 4 条 NVLink。

一句话：**PCIe = 卡和 CPU 说话；NVLink = 卡和卡说话。**

旁边会碰到的几个词：

| 词 | 意思 |
|---|---|
| H2D / D2H | Host to Device / Device to Host，数据从 CPU 内存进显存 / 从显存回 CPU |
| AllReduce | 每张卡一份数据，加总后再发回每张卡（训练里同步梯度） |
| BusBW | AllReduce 折算后的有效带宽，才能和 NVLink 比 |
| Xid | 驱动打在 dmesg 里的 GPU 错误号 |

---

## 1. 七个模块

按顺序跑。前面不过，后面数字没有验收意义。

| # | 模块 | 看什么 | 通过线（8×A800） |
|---|---|---|---|
| 1 | 硬件检查 | 卡是否齐、型号、显存、PCIe、NVLink、Xid | 默认 8 张 A800、**80G**、Gen4 x16、topo 有 NV；偏硬件 Xid 才失败 |
| 2 | GPU Burn | 单卡 BF16 算力 | ≥ **260 TFLOPS**/卡 |
| 3 | GPU Copy | CPU 内存 ↔ 显存 | H2D / D2H 各 ≥ **20 GB/s** |
| 4 | AllReduce | 8 卡把数据加总再发回 | BusBW ≥ **130 GB/s** |
| 5 | 冒烟 | Qwen2.5-0.5B 能否 8 卡跑通 | 50 step 通过 |
| 6 | 训练吞吐 | Qwen2.5-7B 每卡实际算力 | ≥ **100 TFLOP/s/GPU** |

环境：独占整机，CUDA 12.x，驱动 ≥ 525，PyTorch 2.x，`transformers` ≥ 4.43。  
内网下不了权重时，把模型放到本地，或按 Qwen 的 config 随机初始化（吞吐数字仍有效）。

---

## 2. 理想值怎么来、实际值怎么测

先分清三个数，不要混：

| 名字 | 是什么 | 从哪来 |
|---|---|---|
| **理想值** | 这块硬件理论上限 | 规格书，或按规格推一笔 |
| **通过线** | 验收及格线 | 理想值打个折扣（软件、协议、通信都吃掉一部分） |
| **实际值** | 这台机器这次测到的 | 脚本里：**热身 → 计时 → 用次数/数据量除以时间** |

规格书先记住三个理想值：BF16 **312 TFLOPS**、PCIe 单向大约 **32 GB/s**、NVLink **400 GB/s**/卡。624 是稀疏峰值，训练走不到，不用。

---

### 2.1 GPU Burn

**理想值 312 TFLOPS**  
来自 A800 规格书的 BF16 Tensor 峰值。可以理解为：卡上的 Tensor Core 按 Boost 时钟打满，每秒能做多少次 BF16 运算。规格书另写 624，那是稀疏（一半权重当 0），普通矩阵乘用不到。

**实际值怎么测出来**  
脚本 `02_gpu_burn.py`：每张卡做 `16384×16384` 的 BF16 矩阵乘。

1. 先跑 10 次热身，不记时（避免第一次偏慢）
2. 再跑 50 次，用 GPU 同步后的墙钟时间，算出**一次平均秒数**
3. 一次矩阵乘的运算量 = `2 × 16384 × 16384 × 16384`（乘加算两次）
4. **实际 TFLOPS = 运算量 ÷ 平均秒数 ÷ 1e12**

打印每卡的数，看 min / mean。通过线 **260** = 312 的大约 83%（大矩阵一般打不满峰值）。某张卡比均值低 15% 以上，按单卡异常。

---

### 2.2 GPU Copy

**理想值约 32 GB/s（一个方向）**  
A800 主机口是 PCIe 4.0，**16 条 lane**。每条大约 2 GB/s，16 × 2 ≈ 32。规格书写 64，是上下行加在一起；H2D、D2H 各测一边，天花板是 32。

**实际值怎么测出来**  
脚本 `03_gpu_copy.py`：在 CPU 上 pin 1GB 内存，和显存来回拷。

1. 热身 5 次，再正式拷 20 次
2. GPU 同步后看总时间，算出一次平均秒数
3. **实际带宽 = 1GB ÷ 平均秒数**（H2D、D2H 各算一次）

通过线 **20** = 32 的大约 60%。包头、CPU 内存都会吃掉一截，健康机器常见 22～26。到不了 50+（那是 PCIe 5.0）。只有 10～12，多半只谈到 x8。

---

### 2.3 NVLink 400 怎么算出来的

400 不是拍脑袋，是 **每张卡身上所有 NVLink 加起来的双向带宽**：

```
每条 NVLink 3.0：单向 25 GB/s，双向 50 GB/s
A100 SXM：12 条 × 50 = 600 GB/s
A800 SXM： 8 条 × 50 = 400 GB/s
```

A800 比 A100 少 4 条链路（出口管制减过），所以 `8/12 × 600 = 400`。

注意口径：

- **400** = 一张卡「对外所有 NVLink 的总和」，不是某一对卡之间的速度
- 拓扑里的 **NV4** = 这一对卡之间绑了 4 条 NVLink，`4 × 50 = 200 GB/s` 双向。你这台 4 卡两两都是 NV4，卡间是满的
- GPU↔网卡出现 PIX/PHB 正常，那是 PCIe 连 NIC，不是卡间

硬件检查以 `nvidia-smi topo` 有没有 **NV** 为准。新驱动的 `nvlink -s` 常常不打印 `Active`，不能靠数这个词判断。

### 2.4 AllReduce

**理想值：标称 400，健康大约 150～160**  
400 的来历见上一节。AllReduce 要「先加总、再发回」，路上走的数据比你看到的一份多，所以不能拿「每秒搬了多少用户数据」直接去比 400。NCCL 把这个数折成 **BusBW**（8 卡大约是原始吞吐 × 1.75），才能和硬件比。  
理想满拓扑能接近 400；A800 八卡大消息健康实测常见 **150～160**。通过线取 **130**，不要拿 400 卡线。掉到几十，基本没走 NVLink。

**实际值怎么测出来**  
脚本 `04_allreduce_*.py/sh`：8 张卡各放约 1GB，反复 AllReduce。

1. 热身若干次，再正式跑（nccl-tests 默认约 20 次；PyTorch 脚本 20 次）
2. **AlgBW（原始吞吐）= 数据量 ÷ 一次平均秒数**
3. **实际 BusBW = AlgBW × 2 × (8-1) / 8 = AlgBW × 1.75**
4. 看 **256MB～2GB** 大消息那几档；小消息被延迟主导，不代表训练

正式报告优先用 nccl-tests 输出里的 **busbw** 列，和别的集群同一口径。

---

### 2.5 硬件检查 / 冒烟

这两项没有「算力理想值」。

| | 理想值（对照什么） | 实际值（怎么得到） |
|---|---|---|
| 硬件 | 采购规格：8 张 A800、80G、PCIe Gen4 x16、有 NVLink | `nvidia-smi` 查到什么就是什么：卡数、型号、显存、PCIe 宽度、topo 里有没有 NV |
| 冒烟 | 能跑通即可，不报 TFLOPS | `05_smoke_qwen.py` 用 Qwen2.5-0.5B 跑 50 step，看是否结束、loss 是否有限、有没有 OOM/NCCL 超时 |

0.5B 太小，算力占比低，报 TFLOP/s 没有验收意义。

---

### 2.6 训练吞吐（Qwen2.5-7B）

**理想值仍是 312 TFLOP/s/卡**  
换模型不会把卡变快。若通信、框架都是 0 开销（达不到），每卡最多还是 312。

**实际值怎么测出来**  
脚本 `06_train_qwen7b.py`：Qwen2.5-7B（约 7.6B 参数），8 卡 FSDP，seq=2048，每卡 batch=1，假数据。

1. 热身 5 step，再正式跑 20 step，记下墙钟秒数
2. 全局 token 数 = `20 × 1 × 2048 × 8`
3. 全局 tokens/s = 全局 token 数 ÷ 墙钟秒数
4. 训一个 token 大约要算 **6 倍参数量** 次（前向约 2、反向约 4，业界常用估法）
5. **实际 TFLOP/s/卡 = 6 × 参数量 × 全局 tokens/s ÷ 8 ÷ 1e12**
6. **MFU = 实际 TFLOP/s/卡 ÷ 312**

通过线 **100** = 312 的大约 32%。HuggingFace FSDP 健康大概三到四成；Megatron 可以更高。不要用 0.5B 报这个数。

---

### 2.7 对照表

| 模块 | 理想值怎么来 | 实际值怎么来 | 通过线 |
|---|---|---|---|
| 硬件检查 | 采购规格 / 规格书 | `nvidia-smi` 读到的型号、80G、Gen4 x16、NV | 检查项全过 |
| GPU Burn | 规格书 312 | `2×M×N×K ÷ 平均耗时 ÷ 1e12` | ≥ 260 |
| GPU Copy | 16 条 × 约 2 GB/s ≈ 32 | `1GB ÷ 平均耗时`（H2D、D2H 分开） | ≥ 20 |
| AllReduce | NVLink 400；健康 150～160 | `数据量÷耗时` 再 ×1.75 得 BusBW | ≥ 130 |
| 冒烟 0.5B | 无（只要求能跑） | 50 step 是否跑完 | 通过 |
| 吞吐 7B | 还是 312 | `6×参数量×tokens/s÷8÷1e12` | ≥ 100 |

---

## 3. 模块 1：硬件检查

先确认机器没缺卡、没插错、PCIe 跑满、NVLink 在。这一项不过，后面全是空谈。

查这些：

| 项 | 期望 |
|---|---|
| GPU 数量 | 默认 **8**；4 卡实例用 `EXPECT_GPUS=4` |
| 型号 | 名称里带 A800 |
| 显存 | **80G**（`nvidia-smi` 一般是 81920 MiB；40G 不能过） |
| PCIe | Gen4+、**x16**（字段不支持则 SKIP） |
| 功耗墙 | ≥ 300W（SXM 常见 400W；字段不支持则 SKIP） |
| Persistence / ECC | 查不到就 SKIP，不挡验收 |
| 拓扑 / NVLink | 卡与卡是 `NV`（如 NV4）；GPU↔网卡的 PIX/PHB 正常。以 topo 为准，不数 `Active` |
| Xid | 48/62/63/74/79 等偏硬件才 FAIL；31/13 只 WARN |

**显存为什么写死 80G：** 本方案按 A800-80G 验收。A800 还有 40G 规格，算力接近但显存差一倍，7B 吞吐和并行策略不能混用。`nvidia-smi` 报的是 MiB（80G ≈ 81920），40G 是约 40960，必须按 80G 档判断，不能写成「≥80」。

### PCIe 为什么是 16 条

GPU 和 CPU 之间走 PCIe，由多根并行的线组成，一根叫一条 **lane**。常见宽度：x1 / x4 / x8 / **x16**。

服务器上的标准 GPU 槽是 x16，A800 的主机接口也按 **PCIe 4.0 × 16 条 lane** 设计。这是规格，不是验收时随便定的。

粗算：PCIe 4.0 每条 lane 单向大约 2 GB/s，**16 × 2 ≈ 32 GB/s**。所以 Copy 的理论上限大约是 32，不是 64（64 是上下行加在一起）。

如果只谈到 **x8**（插槽、转接板、BIOS 把槽位拆开了），带宽直接砍半，Copy 会掉到 10～12。硬件检查里看 `pcie.link.width.current`，必须是 16。

这 16 条只负责 **卡 ↔ 主机**。卡和卡之间走 NVLink，不走这 16 条。

容器 / 新驱动上 `persistence.mode` 等字段可能不存在，脚本会标 SKIP，不再整段退出。
可见卡数以实例为准；4 卡机器用 `EXPECT_GPUS=4 bash 01_hwcheck.sh`。

```bash
#!/usr/bin/env bash
# 硬件检查。期望卡数：EXPECT_GPUS=8（默认）。4 卡实例：EXPECT_GPUS=4 bash 01_hwcheck.sh
set -euo pipefail

EXPECT_GPUS="${EXPECT_GPUS:-8}"
pass=0
fail=0
skip=0
warn=0

hr()    { printf '%s\n' "------------------------------------------------------------"; }
title() { echo; hr; printf ' %s\n' "$1"; hr; }
ok()    { printf '  %-4s  %s\n' "OK"   "$*"; pass=$((pass + 1)); }
bad()   { printf '  %-4s  %s\n' "FAIL" "$*"; fail=$((fail + 1)); }
skipm() { printf '  %-4s  %s\n' "SKIP" "$*"; skip=$((skip + 1)); }
warnm() { printf '  %-4s  %s\n' "WARN" "$*"; warn=$((warn + 1)); }

field_ok() {
  nvidia-smi --query-gpu="$1" --format=csv,noheader >/dev/null 2>&1
}

pick_field() {
  local f
  for f in "$@"; do
    if field_ok "$f"; then
      printf '%s' "$f"
      return 0
    fi
  done
  return 1
}

qgpu() {
  nvidia-smi --query-gpu="$1" --format=csv,noheader 2>/dev/null || true
}

trim() { echo "$1" | xargs; }

is_80g() {
  local n
  n=$(echo "$1" | awk '{print int($1)}')
  # 81920 MiB，或偶尔直接报 80
  [[ "$n" -ge 80000 || ( "$n" -ge 75 && "$n" -le 90 ) ]]
}

# ---------- 主机 ----------
printf '%s\n' "============================================================"
printf ' %s\n' "A800 硬件检查    期望 ${EXPECT_GPUS} 卡 / 80G / PCIe Gen4 x16"
printf '%s\n' "============================================================"

title "主机"
printf '  %-10s %s\n' "主机" "$(hostname)"
printf '  %-10s %s\n' "时间" "$(date '+%F %T %z')"
printf '  %-10s %s\n' "内核" "$(uname -r)"
printf '  %-10s %s\n' "CPU"  "$(lscpu 2>/dev/null | awk -F: '/Model name/{print $2; exit}' | xargs || echo unknown)"
printf '  %-10s %s\n' "内存" "$(free -h 2>/dev/null | awk '/Mem:/{print $2}' || echo unknown)"
if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  printf '  %-10s %s\n' "可见设备" "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
else
  printf '  %-10s %s\n' "可见设备" "未设置 CUDA_VISIBLE_DEVICES"
fi

# ---------- 驱动 ----------
title "驱动 / CUDA"
if ! command -v nvidia-smi >/dev/null; then
  bad "找不到 nvidia-smi"
  echo
  echo "结论  HWCHECK FAIL"
  exit 1
fi

drv=$(qgpu driver_version | awk 'NR==1{print $1}')
printf '  %-10s %s\n' "驱动" "${drv:-unknown}"
if command -v nvcc >/dev/null; then
  printf '  %-10s %s\n' "nvcc" "$(nvcc --version | awk '/release/{print $5,$6}' | tr -d ',')"
else
  printf '  %-10s %s\n' "nvcc" "未安装（跑 PyTorch 轮子可以没有）"
fi
ok "nvidia-smi 可用"

# ---------- 字段探测（容器/新驱动上部分字段不存在）----------
gen_field=$(pick_field pcie.link.gen.gpucurrent pcie.link.gen.current || true)
width_field=$(pick_field pcie.link.width.current || true)
pwr_field=$(pick_field power.limit || true)
temp_field=$(pick_field temperature.gpu || true)
if ! field_ok persistence.mode; then
  skipm "persistence.mode 此环境不支持查询，已跳过"
fi
if ! field_ok ecc.mode.current; then
  skipm "ecc.mode.current 此环境不支持查询，已跳过"
fi

# ---------- GPU 表 ----------
mapfile -t IDX  < <(qgpu index)
mapfile -t NAME < <(qgpu name)
mapfile -t UUID < <(qgpu uuid)
mapfile -t MEM  < <(qgpu memory.total)
n=${#IDX[@]}

pad_or_load() {
  local dest=$1 field=$2
  local -a tmp
  if [[ -n "$field" ]]; then
    mapfile -t tmp < <(qgpu "$field")
  fi
  local i=0
  while [[ $i -lt $n ]]; do
    eval "$dest[$i]=\"\${tmp[$i]:-}\""
    i=$((i + 1))
  done
}
pad_or_load GEN   "${gen_field:-}"
pad_or_load WIDTH "${width_field:-}"
pad_or_load PWR   "${pwr_field:-}"
pad_or_load TEMP  "${temp_field:-}"

title "GPU 一览    可见 ${n} 张 / 期望 ${EXPECT_GPUS} 张"
printf '  %-4s %-28s %-12s %-12s %-10s %s\n' "#" "型号" "显存" "PCIe" "功耗墙" "温度"
printf '  %-4s %-28s %-12s %-12s %-10s %s\n' "--" "----------------------------" "----------" "----------" "--------" "----"

i=0
while [[ $i -lt $n ]]; do
  name=$(trim "${NAME[$i]}")
  mem=$(trim "${MEM[$i]}")
  gen=$(trim "${GEN[$i]:--}")
  wid=$(trim "${WIDTH[$i]:--}")
  pwr=$(trim "${PWR[$i]:--}")
  temp=$(trim "${TEMP[$i]:--}")
  if [[ "$gen" != "-" && "$wid" != "-" ]]; then
    pcie="Gen${gen} x${wid}"
  elif [[ "$wid" != "-" ]]; then
    pcie="x${wid}"
  else
    pcie="-"
  fi
  printf '  %-4s %-28s %-12s %-12s %-10s %s\n' "$i" "$name" "$mem" "$pcie" "$pwr" "$temp"
  i=$((i + 1))
done

# ---------- 判定 ----------
title "判定"

if [[ "$n" == "$EXPECT_GPUS" ]]; then
  ok "GPU 数量 ${n}（与期望一致）"
else
  bad "GPU 数量 ${n}，期望 ${EXPECT_GPUS}。若实例本身只有 ${n} 张：EXPECT_GPUS=${n} bash $0"
  if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
    skipm "当前设置了 CUDA_VISIBLE_DEVICES，可能只暴露了部分卡"
  fi
fi

i=0
name_fail=0
mem_fail=0
gen_fail=0
wid_fail=0
pwr_fail=0
while [[ $i -lt $n ]]; do
  name=$(trim "${NAME[$i]}")
  mem=$(trim "${MEM[$i]}")
  gen=$(trim "${GEN[$i]:-}")
  wid=$(trim "${WIDTH[$i]:-}")
  pwr=$(trim "${PWR[$i]:-}")

  echo "$name" | grep -qi A800 || { bad "GPU$i 型号不是 A800: $name"; name_fail=1; }
  is_80g "$mem" || { bad "GPU$i 显存不是 80G: $mem"; mem_fail=1; }
  if [[ -n "$gen_field" && -n "$gen" ]]; then
    if [[ "${gen%%.*}" -lt 4 ]]; then
      bad "GPU$i PCIe 代数偏低: $gen（期望 4）"
      gen_fail=1
    fi
  fi
  if [[ -n "$width_field" && -n "$wid" ]]; then
    if [[ "$wid" != "16" ]]; then
      bad "GPU$i PCIe 宽度 x${wid}（期望 x16）"
      wid_fail=1
    fi
  fi
  if [[ -n "$pwr_field" && -n "$pwr" ]]; then
    pwr_num=$(echo "$pwr" | awk '{print int($1)}')
    if [[ "$pwr_num" -lt 300 ]]; then
      bad "GPU$i 功耗墙偏低: $pwr"
      pwr_fail=1
    fi
  fi
  i=$((i + 1))
done

if [[ $name_fail -eq 0 && $n -gt 0 ]]; then ok "型号均为 A800"; fi
if [[ $mem_fail  -eq 0 && $n -gt 0 ]]; then ok "显存均为 80G"; fi
if [[ -z "$gen_field" ]]; then
  skipm "PCIe 代数字段此环境不支持，已跳过"
elif [[ $gen_fail -eq 0 && $n -gt 0 ]]; then
  ok "PCIe 代数均为 Gen4+"
fi
if [[ -z "$width_field" ]]; then
  skipm "PCIe 宽度字段此环境不支持，已跳过"
elif [[ $wid_fail -eq 0 && $n -gt 0 ]]; then
  ok "PCIe 宽度均为 x16（16 条 lane）"
fi
if [[ -z "$pwr_field" ]]; then
  skipm "功耗墙字段此环境不支持，已跳过"
elif [[ $pwr_fail -eq 0 && $n -gt 0 ]]; then
  ok "功耗墙均 ≥ 300W"
fi

# ---------- 拓扑 / NVLink ----------
# 卡间是否走 NVLink，以 topo 为准。nvlink -s 在 580 驱动上常常不打印 Active，不能当判据。
title "拓扑（卡间应为 NV；NV4 = 这对卡之间有 4 条 NVLink）"
topo_ok=0
if topo_out=$(nvidia-smi topo -m 2>/dev/null); then
  printf '%s\n' "$topo_out"
  nv_tags=$(printf '%s\n' "$topo_out" | grep -oE '\bNV[0-9]+' | sort | uniq -c | sed 's/^ *//' | tr '\n' ' ')
  if printf '%s\n' "$topo_out" | grep -qE '\bNV[0-9]'; then
    ok "卡间是 NVLink（${nv_tags:-NV}）。PCIe 的 PIX/PHB 只出现在 GPU↔网卡，不影响卡间"
    topo_ok=1
  else
    bad "拓扑里没有 NV，卡间可能在走 PCIe"
  fi
else
  bad "nvidia-smi topo 失败"
fi

title "NVLink 状态"
if nv_out=$(nvidia-smi nvlink -s 2>/dev/null); then
  link_lines=$(printf '%s\n' "$nv_out" | grep -cE 'Link[[:space:]]*[0-9]' || true)
  gbps_lines=$(printf '%s\n' "$nv_out" | grep -cE 'GB/s' || true)
  active=$(printf '%s\n' "$nv_out" | grep -cE 'Active|Enabled' || true)
  inactive=$(printf '%s\n' "$nv_out" | grep -cE 'Inactive|Disabled' || true)
  printf '  链路行=%s  带GB/s=%s  Active/Enabled=%s  Inactive=%s\n' \
    "$link_lines" "$gbps_lines" "$active" "$inactive"
  if [[ "$topo_ok" -eq 1 ]]; then
    ok "以拓扑为准：卡间已是 NV，不再用 Active 关键字误判"
  elif [[ "$link_lines" -gt 0 || "$gbps_lines" -gt 0 || "$active" -gt 0 ]]; then
    ok "nvlink -s 能看到链路"
  else
    bad "拓扑无 NV，且 nvlink -s 也看不到链路"
  fi
else
  if [[ "$topo_ok" -eq 1 ]]; then
    skipm "nvlink -s 不可用，但拓扑已确认 NV"
  else
    skipm "nvidia-smi nvlink 不可用（容器里常见）"
  fi
fi

# ---------- Xid ----------
# 31 = 进程 MMU 非法读，多为业务代码/OOM，不是卡坏。
# 硬件向：48/62/63/74/79/94 等才判 FAIL。
title "Xid"
hw_xid_re='Xid \(.*\): (48|62|63|74|79|94|95|119),'
sw_xid_re='Xid \(.*\): (13|31|43|45),'
if dmesg_out=$(dmesg -T 2>/dev/null | grep -i 'NVRM: Xid' | tail -15 || true); then
  if [[ -n "$dmesg_out" ]]; then
    printf '%s\n' "$dmesg_out" | tail -5
    if printf '%s\n' "$dmesg_out" | grep -qE "$hw_xid_re"; then
      bad "出现偏硬件的 Xid（48/62/63/74/79 等），需要人工看"
    elif printf '%s\n' "$dmesg_out" | grep -qE "$sw_xid_re"; then
      warnm "有 Xid 31/13 一类（进程非法访存），不判硬件失败；确认不是当前任务在持续报即可"
    else
      warnm "dmesg 有 Xid，类型未识别，不自动判失败"
    fi
  else
    ok "近期 dmesg 未见 Xid"
  fi
else
  skipm "无权限读 dmesg，Xid 未检查"
fi

# ---------- 摘要 ----------
title "摘要"
printf '  OK=%s  FAIL=%s  WARN=%s  SKIP=%s\n' "$pass" "$fail" "$warn" "$skip"
if [[ "$fail" -gt 0 ]]; then
  printf '  结论  HWCHECK FAIL\n'
  exit 1
fi
if [[ "$warn" -gt 0 ]]; then
  printf '  结论  HWCHECK PASS（有 WARN，不挡验收）\n'
  exit 0
fi
printf '  结论  HWCHECK PASS\n'
```

```bash
bash scripts/01_hwcheck.sh                 # 默认按 8 卡验收
EXPECT_GPUS=4 bash scripts/01_hwcheck.sh   # 实例只有 4 张时
```

另开一个窗口看功耗（SXM 满载大约 350～400W，一张特别低就是没打满或降频）：

```bash
nvidia-smi dmon -s pucvmet
```

---

## 4. 模块 2：GPU Burn

8 张卡同时打 BF16 大矩阵，避免只测 GPU0。

理想值 312 来自规格书；实际值由脚本计时后按 `2×M×N×K÷耗时` 算出来。详见第 2.1 节。某张卡比均值低 15% 以上，按单卡异常处理。

```python
#!/usr/bin/env python3
"""8 卡并行 BF16 GEMM。通过线：每卡 >= 260 TFLOPS（相对 A800 峰值 312 的 ~83%）。"""
import time
import torch
import torch.multiprocessing as mp

M = N = K = 16384
WARMUP, ITERS = 10, 50
PASS_TFLOPS = 260.0


def bench_one(rank: int, q: mp.Queue) -> None:
    torch.cuda.set_device(rank)
    a = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
    b = torch.randn(K, N, device="cuda", dtype=torch.bfloat16)
    for _ in range(WARMUP):
        torch.mm(a, b)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(ITERS):
        torch.mm(a, b)
    torch.cuda.synchronize()
    dt = (time.perf_counter() - t0) / ITERS
    tflops = 2 * M * N * K / dt / 1e12
    q.put((rank, tflops, dt * 1e3))


def main() -> None:
    n = torch.cuda.device_count()
    assert n == 8, f"期望 8 卡，实际 {n}"
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    ps = [ctx.Process(target=bench_one, args=(i, q)) for i in range(n)]
    for p in ps:
        p.start()
    rows = sorted(q.get() for _ in range(n))
    for p in ps:
        p.join()
    print(f"{'GPU':<6}{'TFLOPS':>12}{'ms/iter':>12}")
    for rank, tflops, ms in rows:
        print(f"{rank:<6}{tflops:12.2f}{ms:12.2f}")
    vals = [t for _, t, _ in rows]
    print(f"min={min(vals):.2f}  mean={sum(vals)/len(vals):.2f}  max={max(vals):.2f}")
    print(f"peak=312  pass_line={PASS_TFLOPS}  efficiency={min(vals)/312*100:.1f}%")
    print("PASS" if min(vals) >= PASS_TFLOPS else "FAIL")


if __name__ == "__main__":
    main()
```

```bash
python3 02_gpu_burn.py
```

---

## 5. 模块 3：GPU Copy

测 CPU 内存和显存之间搬 1GB 有多快。必须 pin 主机内存，否则数字会虚低。

理想值约 32 GB/s（16 条 lane × 约 2 GB/s）；实际值 = `1GB ÷ 平均耗时`。详见第 2.2 节。

```python
#!/usr/bin/env python3
"""每卡 H2D / D2H。A800 为 PCIe 4.0 x16，单向理论 31.5 GB/s，通过线各 >= 20。"""
import torch
import time

NBYTES = 1 << 30  # 1 GiB
WARMUP, ITERS = 5, 20
PASS_GBS = 20.0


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


def main() -> None:
    print(f"{'GPU':<6}{'H2D GB/s':>12}{'D2H GB/s':>12}")
    worst = 1e9
    for i in range(torch.cuda.device_count()):
        h2d, d2h = bench(i)
        worst = min(worst, h2d, d2h)
        print(f"{i:<6}{h2d:12.2f}{d2h:12.2f}")
    print(f"theory_unidirectional=31.5  pass_line={PASS_GBS}  worst={worst:.2f}")
    print("PASS" if worst >= PASS_GBS else "FAIL")


if __name__ == "__main__":
    main()
```

```bash
python3 03_gpu_copy.py
```

只有 10～12：多半 PCIe 只谈到 x8，或没 pin。回过头看硬件检查里的 Gen / Width。

---

## 6. 模块 4：AllReduce

每张卡一份数据，加总后再发回每张卡。训练时梯度同步就是这个。

理想值标称 400（算法见 2.3），健康大约 150～160；实际 BusBW = 脚本测到的 AlgBW × 1.75。看大消息。详见第 2.4 节。

通过：BusBW ≥ 130。只有几十：先看硬件检查的拓扑是不是没有 NV。

正式报告优先用 nccl-tests（和别的集群同一口径）：

```bash
#!/usr/bin/env bash
# nccl-tests AllReduce。看 256MB～2GB 档的 busbw，8 卡 A800 通过线 >= 130 GB/s
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SRC="${NCCL_TESTS_DIR:-$ROOT/.nccl-tests}"

if [[ ! -x "$SRC/build/all_reduce_perf" ]]; then
  git clone --depth 1 https://github.com/NVIDIA/nccl-tests.git "$SRC"
  make -C "$SRC" -j MPI=0
fi

"$SRC/build/all_reduce_perf" -b 8 -e 2G -f 2 -g 8 -n 20 -w 5
```

没有 nccl-tests 时用 PyTorch：

```python
#!/usr/bin/env python3
"""PyTorch AllReduce。用法：
torchrun --standalone --nproc_per_node=8 scripts/04_allreduce_torch.py
BusBW = AlgBW * 2*(n-1)/n；8 卡通过线 >= 130 GB/s。
"""
import time
import torch
import torch.distributed as dist

PASS_BUSBW = 130.0


def main() -> None:
    dist.init_process_group("nccl")
    rank = dist.get_rank()
    world = dist.get_world_size()
    torch.cuda.set_device(rank)
    nbytes = 1 << 30
    x = torch.ones(nbytes // 2, dtype=torch.bfloat16, device="cuda")
    for _ in range(5):
        dist.all_reduce(x, op=dist.ReduceOp.SUM)
    torch.cuda.synchronize()
    iters = 20
    t0 = time.perf_counter()
    for _ in range(iters):
        dist.all_reduce(x, op=dist.ReduceOp.SUM)
    torch.cuda.synchronize()
    dt = (time.perf_counter() - t0) / iters
    algbw = nbytes / dt / 1e9
    busbw = algbw * 2 * (world - 1) / world
    if rank == 0:
        print(f"algbw={algbw:.2f} GB/s  busbw={busbw:.2f} GB/s  factor={2*(world-1)/world:.3f}")
        print(f"pass_line={PASS_BUSBW}")
        print("PASS" if busbw >= PASS_BUSBW else "FAIL")
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
```

```bash
bash 04_allreduce_nccl.sh
# 或
torchrun --standalone --nproc_per_node=8 04_allreduce_torch.py
```

---

## 7. 模块 5：冒烟（Qwen2.5-0.5B）

不写自制小网。用 Qwen2.5-0.5B，8 卡 DDP，假数据跑 50 step。只回答能不能跑通。

选 0.5B：和 7B 同系列，几乎不会 OOM，又能拉起 8 卡通信。不要用这项报 TFLOP/s。

```python
#!/usr/bin/env python3
"""冒烟：Qwen2.5-0.5B，8 卡 DDP。只判定能否跑通。
torchrun --standalone --nproc_per_node=8 scripts/05_smoke_qwen.py
"""
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from transformers import AutoConfig, AutoModelForCausalLM

MODEL = "Qwen/Qwen2.5-0.5B"
STEPS = 50
SEQ, BS = 512, 4


def main() -> None:
    dist.init_process_group("nccl")
    rank = dist.get_rank()
    torch.cuda.set_device(rank)
    try:
        model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16)
        if rank == 0:
            print(f"loaded weights: {MODEL}")
    except Exception as exc:
        cfg = AutoConfig.from_pretrained(MODEL)
        model = AutoModelForCausalLM.from_config(cfg, torch_dtype=torch.bfloat16)
        if rank == 0:
            print(f"WARN: 无权重，随机初始化（{exc}）")
    model = model.cuda()
    model = DDP(model, device_ids=[rank])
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
```

```bash
torchrun --standalone --nproc_per_node=8 05_smoke_qwen.py
```

通过：跑完、loss 不是 NaN、无 NCCL timeout、无 OOM。

---

## 8. 模块 6：训练吞吐（Qwen2.5-7B）

用 Qwen2.5-7B（约 7.6B 参数），8 卡 FSDP + BF16，seq=2048，每卡 batch=1，假数据。只测算力和通信，不测数据加载。

理想值还是 312；实际值按「6 倍参数量 × 每秒 token 数」换算。步骤见第 2.5 节。通过：≥ 100 TFLOP/s/GPU。显存不够先把 seq 改成 1024，报告里写明。不要用 0.5B 报吞吐。

```python
#!/usr/bin/env python3
"""真实吞吐：Qwen2.5-7B，8 卡 FSDP。
torchrun --standalone --nproc_per_node=8 scripts/06_train_qwen7b.py
TFLOP/s/GPU = 6N * 全局 tokens/s / n_gpu / 1e12
通过线：>= 100（相对 A800 312 峰值约 32% MFU）
"""
import time
import torch
import torch.distributed as dist
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.fsdp import MixedPrecision
from transformers import AutoConfig, AutoModelForCausalLM

MODEL = "Qwen/Qwen2.5-7B"
SEQ, BS = 2048, 1
WARMUP, STEPS = 5, 20
PEAK_TFLOPS = 312.0
PASS_TFLOPS = 100.0


def main() -> None:
    dist.init_process_group("nccl")
    rank = dist.get_rank()
    torch.cuda.set_device(rank)

    try:
        model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16)
        if rank == 0:
            print(f"loaded weights: {MODEL}")
    except Exception as exc:
        cfg = AutoConfig.from_pretrained(MODEL)
        model = AutoModelForCausalLM.from_config(cfg, torch_dtype=torch.bfloat16)
        if rank == 0:
            print(f"WARN: 无权重，随机初始化，吞吐仍有效（{exc}）")

    model = model.cuda()
    n_params = sum(p.numel() for p in model.parameters())
    model = FSDP(
        model,
        mixed_precision=MixedPrecision(
            param_dtype=torch.bfloat16,
            reduce_dtype=torch.bfloat16,
            buffer_dtype=torch.bfloat16,
        ),
        use_orig_params=True,
    )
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
        print(
            f"model={MODEL}  params={n_params/1e9:.2f}B  seq={SEQ}  bs/gpu={BS}\n"
            f"tokens/s={tok_s:.0f}  TFLOP/s/GPU={tflops_per_gpu:.1f}  "
            f"MFU={tflops_per_gpu/PEAK_TFLOPS*100:.1f}%\n"
            f"formula: 6N*tokens_per_sec/n_gpu/1e12  pass_line={PASS_TFLOPS}"
        )
        print("PASS" if tflops_per_gpu >= PASS_TFLOPS else "FAIL")
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
```

```bash
torchrun --standalone --nproc_per_node=8 06_train_qwen7b.py
```

报告写清：模型、参数量、seq、batch、tokens/s、TFLOP/s/GPU、MFU。

---

## 9. 一键跑

```bash
#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

bash scripts/01_hwcheck.sh
python3 scripts/02_gpu_burn.py
python3 scripts/03_gpu_copy.py
torchrun --standalone --nproc_per_node=8 scripts/04_allreduce_torch.py
torchrun --standalone --nproc_per_node=8 scripts/05_smoke_qwen.py
torchrun --standalone --nproc_per_node=8 scripts/06_train_qwen7b.py
```

在仓库根目录执行：`bash scripts/run_all.sh`。4 卡实例先 `export EXPECT_GPUS=4`，并把后面 `torchrun` 的 `--nproc_per_node` 改成 4。

正式报告里 AllReduce 最好再附一行 nccl-tests 的 busbw。

---

## 10. 结果表

| 模块 | 理想值（怎么来） | 通过线 | 实际值填这里（脚本输出） | 结论 |
|---|---|---|---|---|
| 硬件检查 | 采购规格：8×A800 80G、Gen4 x16、NV | 检查项全过 | nvidia-smi 读数 | |
| GPU Burn | 规格书 312 | ≥ 260 | 脚本：2×M×N×K÷耗时 | |
| GPU Copy | 16×约2 GB/s ≈ 32 单向 | H2D/D2H ≥ 20 | 脚本：1GB÷耗时 | |
| AllReduce | NVLink 400；健康 150～160 | BusBW ≥ 130 | 脚本：AlgBW×1.75 | |
| 冒烟 0.5B | 无（能跑即可） | 50 step 通过 | 通过 / 失败 | |
| 吞吐 7B | 还是 312 | ≥ 100 | 脚本：6N×tokens/s÷8 | |

怎么读组合：

| 现象 | 优先查 |
|---|---|
| 硬件检查不过 | 缺卡、PCIe 降速、拓扑没有 NV、偏硬件 Xid |
| Burn 高，AllReduce 低，7B 差 | 通信 / 拓扑 |
| Burn 低，其他还行 | 单卡降频、功耗墙、温度 |
| Copy 低，7B 还行 | 本机训练往往还能用；喂数、存盘会慢 |
| 0.5B 过、7B 不过 | 小模型掩盖了通信问题，以吞吐为准 |
