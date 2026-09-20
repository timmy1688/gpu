#!/usr/bin/env bash
# 创建或补齐本仓库的 Python 环境（默认名 gpu-perf）。
#
#   bash scripts/setup_env.sh
#   bash scripts/setup_env.sh --install-miniforge   # 没有 conda 时，装到 $HOME/miniforge3
#
# 会做：找到 conda → 没有环境就创建 → 按 GPU 装 CUDA 版 torch → pip install -r requirements.txt
# 脚本结束后环境不会留在当前 shell，按最后打印的命令自己 activate。
set -euo pipefail

REPO="$(cd "$(dirname "$0")/.." && pwd)"
ENV_NAME="${ENV_NAME:-gpu-perf}"
INSTALL_MF=0
for arg in "$@"; do
  case "$arg" in
    --install-miniforge) INSTALL_MF=1 ;;
    -h|--help)
      sed -n '2,10p' "$0"
      exit 0
      ;;
    *)
      echo "未知参数: $arg" >&2
      exit 2
      ;;
  esac
done

find_conda_sh() {
  local p exe base
  if [[ -n "${CONDA_EXE:-}" && -x "${CONDA_EXE}" ]]; then
    base="$(cd "$(dirname "$CONDA_EXE")/.." && pwd)"
    if [[ -f "$base/etc/profile.d/conda.sh" ]]; then
      echo "$base/etc/profile.d/conda.sh"
      return 0
    fi
  fi
  if command -v conda >/dev/null 2>&1; then
    exe="$(command -v conda)"
    if [[ -x "$exe" ]]; then
      base="$(cd "$(dirname "$exe")/.." && pwd)"
      if [[ -f "$base/etc/profile.d/conda.sh" ]]; then
        echo "$base/etc/profile.d/conda.sh"
        return 0
      fi
    fi
  fi
  for p in \
    "$HOME/miniforge3" \
    "$HOME/mambaforge" \
    "$HOME/miniconda3" \
    "$HOME/anaconda3" \
    /opt/conda \
    /opt/miniforge3 \
    /workspace/miniforge3
  do
    if [[ -f "$p/etc/profile.d/conda.sh" ]]; then
      echo "$p/etc/profile.d/conda.sh"
      return 0
    fi
  done
  return 1
}

install_miniforge() {
  local prefix="${MINIFORGE_PREFIX:-$HOME/miniforge3}"
  local inst="/tmp/Miniforge3-Linux-x86_64.sh"
  echo "--> 安装 Miniforge 到 $prefix"
  curl -fsSL -o "$inst" \
    "https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh"
  bash "$inst" -b -p "$prefix"
  echo "$prefix/etc/profile.d/conda.sh"
}

CONDA_SH=""
if CONDA_SH="$(find_conda_sh)"; then
  echo "--> 找到 conda：$CONDA_SH"
else
  if [[ "$INSTALL_MF" -eq 1 ]]; then
    CONDA_SH="$(install_miniforge)"
  else
    cat <<EOF
找不到 conda。任选一种方式：

  1) 再跑一次，让脚本装 Miniforge（默认装到 \$HOME/miniforge3）：
       bash scripts/setup_env.sh --install-miniforge

  2) 自己装到任意目录，再重新跑本脚本：
       curl -fsSL -o /tmp/Miniforge3.sh \\
         https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh
       bash /tmp/Miniforge3.sh -b -p "\$HOME/miniforge3"
       source "\$HOME/miniforge3/etc/profile.d/conda.sh"

不要照抄 /workspace/miniforge3，那只是某台机器上的路径。
EOF
    exit 1
  fi
fi

# shellcheck source=/dev/null
source "$CONDA_SH"

if ! conda env list | awk '{print $1}' | grep -qx "$ENV_NAME"; then
  echo "--> 创建 conda 环境 $ENV_NAME（python 3.11）"
  conda create -n "$ENV_NAME" python=3.11 pip -y
else
  echo "--> 环境 $ENV_NAME 已存在，跳过创建"
fi

conda activate "$ENV_NAME"

TORCH_INDEX="https://download.pytorch.org/whl/cu124"
GPU_HINT="未检测到 GPU，按 A800/通用 CUDA 12.4 轮子装"
if command -v nvidia-smi >/dev/null 2>&1; then
  GPU_NAME="$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1 || true)"
  if echo "${GPU_NAME:-}" | grep -qiE '5090|Blackwell'; then
    TORCH_INDEX="https://download.pytorch.org/whl/cu128"
    GPU_HINT="检测到 ${GPU_NAME}（需要 CUDA 12.8 轮子，否则 sm_120 不可用）"
  elif [[ -n "${GPU_NAME:-}" ]]; then
    GPU_HINT="检测到 ${GPU_NAME}，用 CUDA 12.4 轮子"
  fi
fi
echo "--> $GPU_HINT"
echo "--> pip install torch --index-url $TORCH_INDEX"
pip install --upgrade pip
pip install torch --index-url "$TORCH_INDEX"
echo "--> pip install -r $REPO/requirements.txt"
pip install -r "$REPO/requirements.txt"

echo
python - <<'PY'
import torch, transformers, numpy
print("环境自检：")
print(f"  python       {__import__('sys').version.split()[0]}")
print(f"  torch        {torch.__version__}")
print(f"  cuda         {torch.version.cuda}  available={torch.cuda.is_available()}")
print(f"  transformers {transformers.__version__}")
print(f"  numpy        {numpy.__version__}")
if torch.cuda.is_available():
    print(f"  gpu0         {torch.cuda.get_device_name(0)}")
else:
    print("  gpu0         不可用 —— 多半是装成了 CPU 版 torch，或驱动/CUDA 轮子不匹配")
    raise SystemExit(1)
PY

cat <<EOF

装好了。新开一个终端后要自己激活（脚本不能改你当前 shell）：

  source $CONDA_SH
  conda activate $ENV_NAME

自检通过后再跑测试，见《GPU单机算力性能测试方案.md》第 1.2 节。
EOF
