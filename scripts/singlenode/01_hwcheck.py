#!/usr/bin/env python3
"""GPU 硬件检查（不依赖 PyTorch，只需 nvidia-smi）。

默认自动认机型，一般直接跑：

  python3 01_hwcheck.py
  python3 01_hwcheck.py --verbose   # 打印完整拓扑矩阵
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import re
import shutil
import socket
import subprocess
import sys
import unicodedata
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional


PROFILES = {
    "a800": {
        "expect_gpus": 8,
        "model": "A800",
        "vram_gb": 80,
        "pcie_gen": 4,
        "pcie_width": 16,
        "power_min": 300,
        "require_nvlink": True,
    },
    "a100": {
        "expect_gpus": 8,
        "model": "A100",
        "vram_gb": 80,
        "pcie_gen": 4,
        "pcie_width": 16,
        "power_min": 300,
        "require_nvlink": True,
    },
    "rtx5090": {
        "expect_gpus": 8,
        "model": "5090",
        "vram_gb": 32,
        "pcie_gen": 5,
        "pcie_width": 16,
        "power_min": 450,
        "require_nvlink": False,
    },
}

DETECT_RULES = [
    (re.compile(r"A800", re.I), "a800"),
    (re.compile(r"A100", re.I), "a100"),
    (re.compile(r"5090", re.I), "rtx5090"),
    (re.compile(r"4090", re.I), "rtx5090"),
]

STATUS_TAG = {"OK": "[ OK ]", "FAIL": "[FAIL]", "WARN": "[WARN]", "SKIP": "[SKIP]"}


@dataclass
class Item:
    name: str
    status: str  # OK / FAIL / WARN / SKIP
    detail: str = ""


@dataclass
class Report:
    items: list[Item] = field(default_factory=list)

    def add(self, name: str, status: str, detail: str = "") -> None:
        self.items.append(Item(name, status, detail))

    def counts(self) -> dict[str, int]:
        out = {"OK": 0, "FAIL": 0, "WARN": 0, "SKIP": 0}
        for it in self.items:
            out[it.status] = out.get(it.status, 0) + 1
        return out


def run(cmd: list[str], timeout: int = 60) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)


def field_ok(name: str) -> bool:
    return run(["nvidia-smi", f"--query-gpu={name}", "--format=csv,noheader"]).returncode == 0


def pick_field(*candidates: str) -> Optional[str]:
    for f in candidates:
        if field_ok(f):
            return f
    return None


def query_gpu_one(field: str) -> list[str]:
    r = run(["nvidia-smi", f"--query-gpu={field}", "--format=csv,noheader"])
    if r.returncode != 0:
        return []
    return [ln.strip() for ln in r.stdout.splitlines() if ln.strip()]


def parse_num(text: str) -> Optional[float]:
    if not text or text.upper() in {"N/A", "[N/A]", "NONE"}:
        return None
    m = re.search(r"[-+]?\d*\.?\d+", text.replace(",", ""))
    return float(m.group()) if m else None


def vram_matches(mem_mib: float, expect_gb: float, tol_gb: float = 4.0) -> bool:
    if 50 <= mem_mib <= 200 and abs(mem_mib - expect_gb) <= tol_gb:
        return True
    return abs(mem_mib - expect_gb * 1024) <= tol_gb * 1024


def short_name(name: str) -> str:
    name = name.replace("NVIDIA ", "").replace("GeForce ", "")
    return name


def is_na(text: str) -> bool:
    t = (text or "").strip().upper()
    return t in {"", "N/A", "[N/A]", "NONE", "NOT SUPPORTED", "[NOT SUPPORTED]"}


def write_json(path: str, payload: dict) -> None:
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)
        fh.write("\n")


def detect_profile(names: list[str], mem_texts: list[str]) -> tuple[str, dict]:
    if not names:
        return "a800(fallback)", dict(PROFILES["a800"])

    votes: dict[str, int] = {}
    for name in names:
        for rx, key in DETECT_RULES:
            if rx.search(name):
                votes[key] = votes.get(key, 0) + 1
                break

    if votes:
        profile = max(votes, key=votes.get)
        cfg = dict(PROFILES[profile])
        if profile == "rtx5090" and any("4090" in n for n in names):
            cfg.update(model="4090", vram_gb=24, pcie_gen=4, power_min=300)
            label = "rtx4090(auto)"
        else:
            label = f"{profile}(auto)"
    else:
        cfg = {
            "expect_gpus": len(names),
            "model": names[0].split()[-1] if names[0] else "GPU",
            "vram_gb": 80,
            "pcie_gen": 4,
            "pcie_width": 16,
            "power_min": 250,
            "require_nvlink": False,
        }
        mems = [m for m in (parse_num(x) for x in mem_texts) if m is not None]
        if mems:
            med = sorted(mems)[len(mems) // 2]
            gb = med / 1024 if med > 200 else med
            cfg["vram_gb"] = round(gb)
            if gb >= 70:
                cfg["require_nvlink"] = True
            elif gb <= 40:
                cfg["pcie_gen"] = 5 if gb >= 30 else 4
        for token in ("H100", "H800", "H200", "B200", "L40", "V100", "T4"):
            if any(token in n for n in names):
                cfg["model"] = token
                break
        label = "generic(auto)"

    cfg["expect_gpus"] = len(names)
    return label, cfg


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="GPU 硬件检查。默认自动认机型，直接 python3 01_hwcheck.py 即可。",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python3 01_hwcheck.py
  python3 01_hwcheck.py --verbose
  python3 01_hwcheck.py --expect-gpus 8
""",
    )
    p.add_argument("--profile", choices=["auto"] + sorted(PROFILES.keys()), default="auto")
    p.add_argument("--expect-gpus", type=int, default=None)
    p.add_argument("--model", type=str, default=None)
    p.add_argument("--vram-gb", type=float, default=None)
    p.add_argument("--pcie-gen", type=int, default=None)
    p.add_argument("--pcie-width", type=int, default=None)
    p.add_argument("--power-min", type=float, default=None)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--require-nvlink", dest="require_nvlink", action="store_true", default=None)
    g.add_argument("--no-require-nvlink", dest="require_nvlink", action="store_false")
    p.add_argument("--pcie-check", choices=["max", "current", "both"], default="max")
    p.add_argument("--strict-xid", action="store_true")
    p.add_argument("--json", dest="json_path", default=None,
                   help="把检查结果写成 JSON（机器可读，便于对节点）")
    p.add_argument("--verbose", "-v", action="store_true", help="打印完整拓扑矩阵")
    args = p.parse_args()

    names = query_gpu_one("name")
    mems = query_gpu_one("memory.total")
    if args.profile == "auto":
        detected, cfg = detect_profile(names, mems)
    else:
        cfg = dict(PROFILES[args.profile])
        detected = args.profile

    for key, attr in [
        ("expect_gpus", "expect_gpus"),
        ("model", "model"),
        ("vram_gb", "vram_gb"),
        ("pcie_gen", "pcie_gen"),
        ("pcie_width", "pcie_width"),
        ("power_min", "power_min"),
        ("require_nvlink", "require_nvlink"),
    ]:
        val = getattr(args, attr)
        if val is not None:
            cfg[key] = val

    args.cfg = cfg
    args.detected = detected
    args.visible_gpus = len(names)
    return args


def disp_width(s: str) -> int:
    w = 0
    for ch in s:
        w += 2 if unicodedata.east_asian_width(ch) in ("F", "W") else 1
    return w


def pad_disp(s: str, width: int) -> str:
    return s + " " * max(0, width - disp_width(s))


def wrap_disp(s: str, width: int) -> list[str]:
    lines: list[str] = []
    cur = ""
    for ch in s:
        if disp_width(cur + ch) > width:
            lines.append(cur)
            cur = ch
        else:
            cur += ch
    if cur or not lines:
        lines.append(cur)
    return lines


def print_box(title: str, lines: list[str], width: int = 78) -> None:
    inner = width - 4
    bar = "+" + "-" * (width - 2) + "+"
    print(bar)
    print(f"| {pad_disp(title, inner)} |")
    print(bar)
    for ln in lines:
        for chunk in wrap_disp(ln, inner):
            print(f"| {pad_disp(chunk, inner)} |")
    print(bar)


def print_checklist(items: list[Item], width: int = 78) -> None:
    name_w, st_w = 14, 8
    detail_w = max(20, width - name_w - st_w - 6)
    print(f"  {pad_disp('检查项', name_w)} {pad_disp('状态', st_w)} 说明")
    print(f"  {'-' * name_w} {'-' * st_w} {'-' * detail_w}")
    for it in items:
        tag = STATUS_TAG.get(it.status, it.status)
        chunks = wrap_disp(it.detail or "-", detail_w)
        print(f"  {pad_disp(it.name, name_w)} {pad_disp(tag, st_w)} {chunks[0]}")
        for chunk in chunks[1:]:
            print(f"  {pad_disp('', name_w)} {pad_disp('', st_w)} {chunk}")


def dump_hwcheck_json(
    path: Optional[str],
    args: argparse.Namespace,
    report: Report,
    verdict: str,
    rc: int,
    extra: Optional[dict] = None,
) -> None:
    if not path:
        return
    payload = {
        "module": "01_hwcheck",
        "host": socket.gethostname(),
        "time": datetime.now().astimezone().isoformat(timespec="seconds"),
        "profile": getattr(args, "detected", ""),
        "items": [{"name": it.name, "status": it.status, "detail": it.detail} for it in report.items],
        "counts": report.counts(),
        "verdict": verdict,
        "exit_code": rc,
    }
    if extra:
        payload.update(extra)
    write_json(path, payload)


def check_ecc(report: Report, n: int) -> None:
    """数据中心卡看 ECC；消费卡字段常是 N/A，SKIP。"""
    mode_f = pick_field("ecc.mode.current")
    unc_f = pick_field(
        "ecc.errors.uncorrected.volatile.total",
        "ecc.errors.uncorrected.aggregate.total",
    )
    unc_agg_f = pick_field("ecc.errors.uncorrected.aggregate.total")
    if mode_f is None and unc_f is None:
        report.add("ECC", "SKIP", "驱动不报 ECC 字段")
        return

    modes = query_gpu_one(mode_f) if mode_f else []
    if modes and all(is_na(x) for x in modes):
        report.add("ECC", "SKIP", "字段为 N/A（消费卡无 ECC，符合预期）")
        return

    disabled = [str(i) for i, m in enumerate(modes) if m and not is_na(m) and "enabled" not in m.lower()]
    if disabled:
        report.add("ECC", "FAIL", f"未开启: GPU[{','.join(disabled)}]")
        return
    if modes and any(not is_na(m) for m in modes):
        report.add("ECC", "OK", "均已开启")
    else:
        report.add("ECC", "SKIP", "读不到 ECC 模式")

    unc_vals: list[tuple[int, float]] = []
    for field in (unc_f, unc_agg_f):
        if not field:
            continue
        for i, raw in enumerate(query_gpu_one(field)):
            if is_na(raw):
                continue
            num = parse_num(raw)
            if num is not None and num > 0:
                unc_vals.append((i, num))
        if field == unc_f:
            break
    if unc_vals:
        detail = ",".join(f"GPU{i}={v:g}" for i, v in unc_vals)
        report.add("不可纠正ECC", "FAIL", f"不可纠正错误 >0：{detail}")
    elif unc_f:
        report.add("不可纠正ECC", "OK", "均为 0")
    else:
        report.add("不可纠正ECC", "SKIP", "字段不可用")


def check_retired_remap(report: Report) -> None:
    pending_f = pick_field("retired_pages.pending", "retired_pages.pendingcount")
    dbe_f = pick_field("retired_pages.double_bit.retire_count", "retired_pages.dbe")
    sbe_f = pick_field("retired_pages.single_bit.retire_count", "retired_pages.sbe")
    fail_f = pick_field("remapped_rows.failure")
    uncorr_f = pick_field("remapped_rows.uncorrectable")
    pend_row_f = pick_field("remapped_rows.pending")

    if not any((pending_f, dbe_f, sbe_f, fail_f, uncorr_f)):
        report.add("退休页/重映射", "SKIP", "驱动不报 retired/remap 字段")
        return

    def nums(field: Optional[str]) -> list[tuple[int, float]]:
        if not field:
            return []
        out = []
        for i, raw in enumerate(query_gpu_one(field)):
            if is_na(raw):
                continue
            # Yes/No
            if raw.strip().lower() in ("yes", "true"):
                out.append((i, 1.0))
                continue
            if raw.strip().lower() in ("no", "false"):
                continue
            num = parse_num(raw)
            if num is not None and num > 0:
                out.append((i, num))
        return out

    pending = nums(pending_f)
    if pending:
        report.add("退休页", "FAIL", "有待退休页: " + ",".join(f"GPU{i}={v:g}" for i, v in pending))
    else:
        retired = nums(dbe_f) + nums(sbe_f)
        if retired:
            report.add("退休页", "WARN", "已有退休页: " + ",".join(f"GPU{i}={v:g}" for i, v in retired))
        elif pending_f or dbe_f or sbe_f:
            samples = query_gpu_one(pending_f or dbe_f or sbe_f)
            if samples and all(is_na(x) for x in samples):
                report.add("退休页", "SKIP", "字段为 N/A")
            else:
                report.add("退休页", "OK", "无待退休页")
        else:
            report.add("退休页", "SKIP", "字段不可用")

    fails = nums(fail_f)
    if fails:
        report.add("行重映射", "FAIL", "remap failure: " + ",".join(f"GPU{i}" for i, _ in fails))
    else:
        leftover = nums(uncorr_f) + nums(pend_row_f)
        if leftover:
            report.add("行重映射", "WARN", "有不可纠正/待处理行: " + ",".join(f"GPU{i}={v:g}" for i, v in leftover))
        elif fail_f or uncorr_f:
            samples = query_gpu_one(fail_f or uncorr_f)
            if samples and all(is_na(x) for x in samples):
                report.add("行重映射", "SKIP", "字段为 N/A")
            else:
                report.add("行重映射", "OK", "无 remap failure")
        else:
            report.add("行重映射", "SKIP", "字段不可用")


def check_persistence(report: Report) -> None:
    field = pick_field("persistence_mode")
    if not field:
        report.add("Persistence", "SKIP", "字段不可用")
        return
    vals = query_gpu_one(field)
    if not vals or all(is_na(x) for x in vals):
        report.add("Persistence", "SKIP", "容器里常查不到，跳过即可")
        return
    off = [str(i) for i, v in enumerate(vals) if v and "enabled" not in v.lower()]
    if off:
        report.add("Persistence", "WARN", f"未开启 GPU[{','.join(off)}]（不挡验收）")
    else:
        report.add("Persistence", "OK", "均已开启")


def check_clocks(report: Report) -> dict[str, list[str]]:
    """只报告时钟和降频原因，空闲降时钟不判失败。"""
    cur_f = pick_field("clocks.current.sm", "clocks.sm")
    max_f = pick_field("clocks.max.sm")
    thr_f = pick_field("clocks_throttle_reasons.active")
    extra: dict[str, list[str]] = {"sm_clock": [], "throttle": []}
    if cur_f is None and max_f is None:
        report.add("SM时钟", "SKIP", "字段不可用")
        return extra

    curs = query_gpu_one(cur_f) if cur_f else []
    maxs = query_gpu_one(max_f) if max_f else []
    n = max(len(curs), len(maxs))
    parts = []
    for i in range(n):
        c = curs[i] if i < len(curs) else "-"
        m = maxs[i] if i < len(maxs) else "-"
        parts.append(f"{i}:{c}/{m}")
        extra["sm_clock"].append(f"{c}/{m}")
    report.add("SM时钟", "OK", "当前/最大 " + " ".join(parts) + "（空闲降时钟正常）")

    if not thr_f:
        return extra
    thrs = query_gpu_one(thr_f)
    extra["throttle"] = thrs
    hot = []
    for i, raw in enumerate(thrs):
        low = raw.lower()
        if any(k in low for k in ("hwslowdown", "hwthermal", "swthermal", "hwpowerbrake")):
            if "not active" not in low:
                hot.append(f"GPU{i}:{raw[:40]}")
    if hot:
        report.add("降频原因", "WARN", "存在硬件/热/功耗刹车: " + ";".join(hot))
    else:
        report.add("降频原因", "OK", "无硬件/热降频（空闲 GpuIdle 忽略）")
    return extra


def collect_fingerprint() -> dict[str, object]:
    vbios = query_gpu_one("vbios_version")
    uuids = query_gpu_one("uuid")
    drv = query_gpu_one("driver_version")
    return {
        "driver": drv[0] if drv else "",
        "vbios": vbios,
        "uuids": uuids,
    }


def topo_summary(topo_text: str) -> tuple[bool, str]:
    nv_tags = sorted(set(re.findall(r"\bNV\d+\b", topo_text)))
    has_nv = bool(nv_tags)
    has_sys = bool(re.search(r"\bSYS\b", topo_text))
    has_pix = bool(re.search(r"\bPIX\b", topo_text))
    parts = []
    if has_nv:
        parts.append("卡间 NVLink: " + ",".join(nv_tags))
    else:
        parts.append("卡间无 NVLink（走 PCIe）")
    if has_pix:
        parts.append("同 NUMA 多为 PIX")
    if has_sys:
        parts.append("跨 NUMA 为 SYS")
    return has_nv, "；".join(parts)


def main() -> int:
    args = parse_args()
    cfg = args.cfg
    report = Report()
    width = 78

    # ----- host / driver one-liners -----
    cpu = "unknown"
    r = run(["lscpu"])
    for line in r.stdout.splitlines():
        if "Model name" in line or "型号名称" in line:
            cpu = line.split(":", 1)[-1].strip()
            break
    host_mem = "unknown"
    r = run(["free", "-h"])
    for line in r.stdout.splitlines():
        if line.startswith("Mem:"):
            host_mem = line.split()[1]
            break
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
    drv = query_gpu_one("driver_version")
    drv_s = drv[0] if drv else "unknown"
    nvcc_s = "无"
    if shutil.which("nvcc"):
        r = run(["nvcc", "--version"])
        for line in r.stdout.splitlines():
            if "release" in line.lower():
                m = re.search(r"release\s+([\d.]+)", line, re.I)
                nvcc_s = m.group(1) if m else "有"
                break

    nv_need = "要 NVLink" if cfg["require_nvlink"] else "不要 NVLink"
    header_lines = [
        f"主机 {socket.gethostname()}    {datetime.now().astimezone().strftime('%F %T %z')}",
        f"CPU  {cpu}    内存 {host_mem}",
        f"驱动 {drv_s}    nvcc {nvcc_s}"
        + (f"    CUDA_VISIBLE_DEVICES={cvd}" if cvd else ""),
        f"识别 {args.detected}    可见 {args.visible_gpus} 卡    "
        f"期望 {cfg['expect_gpus']}×含{cfg['model']} / {cfg['vram_gb']:g}G / "
        f"Gen{cfg['pcie_gen']}+ x{cfg['pcie_width']} / {nv_need}",
    ]
    print()
    print_box("GPU 硬件检查", header_lines, width)

    if not shutil.which("nvidia-smi"):
        report.add("驱动", "FAIL", "找不到 nvidia-smi")
        print()
        print_checklist(report.items, width)
        print_box("结论", ["HWCHECK FAIL"], width)
        dump_hwcheck_json(args.json_path, args, report, "HWCHECK FAIL", 1)
        return 1
    report.add("驱动", "OK", f"nvidia-smi 可用，驱动 {drv_s}")

    # ----- fields -----
    gen_cur = pick_field("pcie.link.gen.gpucurrent", "pcie.link.gen.current")
    gen_max = pick_field("pcie.link.gen.max")
    width_cur = pick_field("pcie.link.width.current")
    width_max = pick_field("pcie.link.width.max")
    pwr_f = pick_field("power.limit")
    temp_f = pick_field("temperature.gpu")

    fields = ["index", "name", "memory.total"]
    for f in (gen_cur, gen_max, width_cur, width_max, pwr_f, temp_f):
        if f:
            fields.append(f)

    r = run(["nvidia-smi", f"--query-gpu={','.join(fields)}", "--format=csv,noheader"])
    if r.returncode != 0:
        report.add("GPU 列表", "FAIL", r.stderr.strip() or "query failed")
        print()
        print_checklist(report.items, width)
        print_box("结论", ["HWCHECK FAIL"], width)
        dump_hwcheck_json(args.json_path, args, report, "HWCHECK FAIL", 1)
        return 1

    gpus: list[dict[str, str]] = []
    for line in r.stdout.splitlines():
        line = line.strip()
        if not line:
            continue
        parts = [x.strip() for x in line.split(",")]
        if len(parts) < 3:
            continue
        row = {"index": parts[0], "name": parts[1], "memory.total": parts[2]}
        opt_fields = [f for f in fields if f not in ("index", "name", "memory.total")]
        for f, val in zip(opt_fields, parts[3:]):
            row[f] = val
        gpus.append(row)

    n = len(gpus)

    # ----- GPU table -----
    print()
    print(f"  GPU 一览  ({n} 张)")
    print(f"  {'#':<3} {'型号':<22} {'显存':<11} {'PCIe cur/max':<14} {'宽':<5} {'功耗':<9} {'温度'}")
    print(f"  {'-'*3} {'-'*22} {'-'*11} {'-'*14} {'-'*5} {'-'*9} {'----'}")
    idle_low: list[str] = []
    for g in gpus:
        gc = g.get(gen_cur or "", "-") if gen_cur else "-"
        gm = g.get(gen_max or "", "-") if gen_max else "-"
        wc = g.get(width_cur or "", "-") if width_cur else "-"
        pw = g.get(pwr_f or "", "-") if pwr_f else "-"
        tp = g.get(temp_f or "", "-") if temp_f else "-"
        pcie = f"{gc}/{gm}"
        print(
            f"  {g['index']:<3} {short_name(g['name']):<22} {g['memory.total']:<11} "
            f"{pcie:<14} x{wc:<4} {pw:<9} {tp}"
        )
        gc_n, gm_n = parse_num(str(gc)), parse_num(str(gm))
        need = int(cfg["pcie_gen"])
        if (
            args.pcie_check != "current"
            and gc_n is not None
            and gc_n < need
            and (gm_n is None or gm_n >= need)
        ):
            idle_low.append(g["index"])

    # ----- checks (collect, don't spam) -----
    if n == cfg["expect_gpus"]:
        report.add("卡数", "OK", f"{n} 张")
    else:
        detail = f"可见 {n}，期望 {cfg['expect_gpus']}"
        if cvd:
            detail += f"；CUDA_VISIBLE_DEVICES={cvd}"
        report.add("卡数", "FAIL", detail)

    bad_names = [
        f"{g['index']}:{short_name(g['name'])}"
        for g in gpus
        if cfg["model"].lower() not in g["name"].lower()
    ]
    if not gpus:
        report.add("型号", "FAIL", "无 GPU")
    elif bad_names:
        report.add("型号", "FAIL", f"不含 '{cfg['model']}': " + ",".join(bad_names))
    else:
        report.add("型号", "OK", f"均含 '{cfg['model']}'")

    bad_mem = []
    for g in gpus:
        mem_n = parse_num(g["memory.total"])
        if mem_n is None or not vram_matches(mem_n, float(cfg["vram_gb"])):
            bad_mem.append(f"{g['index']}:{g['memory.total']}")
    if not gpus:
        pass
    elif bad_mem:
        report.add("显存", "FAIL", f"期望 {cfg['vram_gb']:g}G；异常 " + ",".join(bad_mem))
    else:
        report.add("显存", "OK", f"均为 {cfg['vram_gb']:g}G")

    # PCIe gen
    if gen_max is None and gen_cur is None:
        report.add("PCIe代数", "SKIP", "字段不可用")
    else:
        gen_fail_ids = []
        for g in gpus:
            gc_n = parse_num(g.get(gen_cur, "")) if gen_cur else None
            gm_n = parse_num(g.get(gen_max, "")) if gen_max else None
            need = int(cfg["pcie_gen"])
            if args.pcie_check in ("max", "both"):
                if gm_n is not None and gm_n < need:
                    gen_fail_ids.append(f"{g['index']}(max={gm_n:g})")
            if args.pcie_check == "current":
                if gc_n is not None and gc_n < need:
                    gen_fail_ids.append(f"{g['index']}(cur={gc_n:g})")
        if gen_fail_ids:
            report.add("PCIe代数", "FAIL", f"期望 Gen{cfg['pcie_gen']}+；" + ",".join(gen_fail_ids))
        else:
            detail = f"max≥Gen{cfg['pcie_gen']}"
            if idle_low:
                detail += f"；空闲降速 GPU[{','.join(idle_low)}]（不判失败）"
                report.add("PCIe代数", "WARN", detail)
            else:
                report.add("PCIe代数", "OK", detail)

    # width
    w_field = width_cur or width_max
    if w_field is None:
        report.add("PCIe宽度", "SKIP", "字段不可用")
    else:
        bad_w = []
        for g in gpus:
            w_n = parse_num(g.get(w_field, ""))
            if w_n is None or int(w_n) != int(cfg["pcie_width"]):
                bad_w.append(f"{g['index']}:x{g.get(w_field, '?')}")
        if bad_w:
            report.add("PCIe宽度", "FAIL", f"期望 x{cfg['pcie_width']}；" + ",".join(bad_w))
        else:
            report.add("PCIe宽度", "OK", f"均为 x{cfg['pcie_width']}")

    # power
    if pwr_f is None:
        report.add("功耗墙", "SKIP", "字段不可用")
    else:
        bad_p = []
        for g in gpus:
            p_n = parse_num(g.get(pwr_f, ""))
            if p_n is None or p_n < float(cfg["power_min"]):
                bad_p.append(f"{g['index']}:{g.get(pwr_f, '?')}")
        if bad_p:
            report.add("功耗墙", "FAIL", f"期望 ≥{cfg['power_min']:g}W；" + ",".join(bad_p))
        else:
            report.add("功耗墙", "OK", f"均 ≥{cfg['power_min']:g}W")

    # topology
    topo = run(["nvidia-smi", "topo", "-m"])
    if topo.returncode != 0:
        report.add("拓扑/NV", "FAIL", "nvidia-smi topo 失败")
        has_nv = False
    else:
        has_nv, summary = topo_summary(topo.stdout)
        if args.verbose:
            print()
            print("  拓扑矩阵 (--verbose)")
            for ln in topo.stdout.splitlines():
                if ln.strip():
                    print(f"  {ln}")
        if has_nv:
            report.add("拓扑/NV", "OK", summary)
        elif cfg["require_nvlink"]:
            report.add("拓扑/NV", "FAIL", summary + "；本配置要求 NVLink")
        else:
            report.add("拓扑/NV", "WARN", summary + "；已不要求 NVLink")

    # nvlink -s briefly
    nv = run(["nvidia-smi", "nvlink", "-s"])
    if nv.returncode != 0:
        if has_nv:
            report.add("NVLink查询", "SKIP", "nvlink -s 不可用，拓扑已有 NV")
        else:
            report.add("NVLink查询", "SKIP", "nvlink -s 不可用")
    else:
        active = len(re.findall(r"Active|Enabled", nv.stdout, flags=re.I))
        if has_nv:
            report.add("NVLink查询", "OK", f"拓扑已确认 NV（Active关键字={active}，仅供参考）")
        elif active:
            report.add("NVLink查询", "OK", f"Active/Enabled={active}")
        elif cfg["require_nvlink"]:
            report.add("NVLink查询", "FAIL", "要求 NV 但看不到链路")
        else:
            report.add("NVLink查询", "SKIP", "无 NV 链路（符合消费卡预期）")

    # Xid
    hw_re = re.compile(r"Xid \(.*\): (48|62|63|74|79|94|95|119),")
    sw_re = re.compile(r"Xid \(.*\): (13|31|43|45),")
    dm = run(["dmesg", "-T"])
    if dm.returncode != 0:
        report.add("Xid", "SKIP", "无权限读 dmesg")
    else:
        lines = [ln for ln in dm.stdout.splitlines() if re.search(r"NVRM:\s*Xid", ln, re.I)]
        recent = lines[-15:]
        if not recent:
            report.add("Xid", "OK", "近期未见")
        else:
            blob = "\n".join(recent)
            sample = recent[-1][:60]
            if args.strict_xid:
                report.add("Xid", "FAIL", f"有记录（--strict-xid）；末条: {sample}")
            elif hw_re.search(blob):
                report.add("Xid", "FAIL", f"偏硬件类；末条: {sample}")
            elif sw_re.search(blob):
                report.add("Xid", "WARN", f"进程类(31/13…)；末条: {sample}")
            else:
                report.add("Xid", "WARN", f"有记录未分类；末条: {sample}")

    check_ecc(report, n)
    check_retired_remap(report)
    check_persistence(report)
    clock_extra = check_clocks(report)
    fingerprint = collect_fingerprint()
    vbios_set = sorted({v for v in fingerprint["vbios"] if v and not is_na(v)})
    if vbios_set:
        report.add("版本指纹", "OK",
                   f"驱动 {fingerprint['driver'] or drv_s}；VBIOS {','.join(vbios_set)}")
    else:
        report.add("版本指纹", "OK", f"驱动 {fingerprint['driver'] or drv_s}（无 VBIOS）")

    # ----- checklist + verdict -----
    print()
    print("  检查结果")
    print_checklist(report.items, width)

    cnt = report.counts()
    print()
    json_extra = {"fingerprint": fingerprint, "clocks": clock_extra}
    if cnt["FAIL"]:
        verdict = "HWCHECK FAIL"
        extra = [f"统计  OK={cnt['OK']}  FAIL={cnt['FAIL']}  WARN={cnt['WARN']}  SKIP={cnt['SKIP']}"]
        fails = [it for it in report.items if it.status == "FAIL"]
        extra.append("失败项: " + "；".join(f"{it.name}({it.detail})" for it in fails))
        print_box("结论", [verdict] + extra, width)
        dump_hwcheck_json(args.json_path, args, report, verdict, 1, json_extra)
        return 1
    if cnt["WARN"]:
        verdict = "HWCHECK PASS（有 WARN，不挡验收）"
    else:
        verdict = "HWCHECK PASS"
    print_box(
        "结论",
        [
            verdict,
            f"统计  OK={cnt['OK']}  FAIL={cnt['FAIL']}  WARN={cnt['WARN']}  SKIP={cnt['SKIP']}",
        ],
        width,
    )
    print()
    dump_hwcheck_json(args.json_path, args, report, verdict, 0, json_extra)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\n中断", file=sys.stderr)
        sys.exit(130)
