#!/usr/bin/env python3
"""Hardware inventory for inference tuning. Standard library only.

  python3 probe.py [--out hardware.json] [--no-bench] [--torch-device auto]

Measures what it can, estimates the rest, and marks every number with its source
so a later report can tell measurement from marketing.

Measured when PyTorch is importable:
  copy bandwidth (device to device), BF16/FP16 GEMM at 4096 and 8192,
  accelerator memory, device name and capability.

Collected without PyTorch:
  OS, CPU, RAM, disk, nvidia-smi / rocm-smi / xpu-smi / system_profiler,
  power source.

Estimates, marked "estimated":
  bandwidth and peak FLOPs from a device-name table when no benchmark is possible.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import time

SCHEMA = 1


def run(cmd, timeout=20):
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return p.stdout if p.returncode == 0 else ""
    except Exception:
        return ""


def which(name):
    return shutil.which(name)


# --------------------------------------------------------------- memory / cpu


def total_ram_gib():
    try:
        import psutil  # type: ignore

        return round(psutil.virtual_memory().total / 2**30, 1), "psutil"
    except Exception:
        pass
    try:
        if sys.platform == "win32":

            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat))
            return round(stat.ullTotalPhys / 2**30, 1), "GlobalMemoryStatusEx"
        if sys.platform == "darwin":
            out = run(["sysctl", "-n", "hw.memsize"]).strip()
            return round(int(out) / 2**30, 1), "sysctl"
        out = open("/proc/meminfo").read()
        kb = int(re.search(r"MemTotal:\s+(\d+) kB", out).group(1))
        return round(kb / 2**20, 1), "/proc/meminfo"
    except Exception:
        return None, "unknown"


def cpu_name():
    try:
        if sys.platform == "win32":
            import winreg

            key = winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE,
                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
            )
            return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
        if sys.platform == "darwin":
            return run(["sysctl", "-n", "machdep.cpu.brand_string"]).strip()
        text = open("/proc/cpuinfo").read()
        m = re.search(r"model name\s*:\s*(.+)", text)
        return m.group(1).strip() if m else platform.processor()
    except Exception:
        return platform.processor() or platform.machine()


def on_ac():
    try:
        if sys.platform == "win32":

            class SYSTEM_POWER_STATUS(ctypes.Structure):
                _fields_ = [
                    ("ACLineStatus", ctypes.c_ubyte),
                    ("BatteryFlag", ctypes.c_ubyte),
                    ("BatteryLifePercent", ctypes.c_ubyte),
                    ("Reserved1", ctypes.c_ubyte),
                    ("BatteryLifeTime", ctypes.c_ulong),
                    ("BatteryFullLifeTime", ctypes.c_ulong),
                ]

            s = SYSTEM_POWER_STATUS()
            ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(s))
            return None if s.BatteryFlag == 255 else s.ACLineStatus == 1
        if sys.platform == "darwin":
            out = run(["pmset", "-g", "batt"])
            if "AC Power" in out:
                return True
            if "Battery Power" in out:
                return False
            return None
        vals = []
        import glob

        for path in glob.glob("/sys/class/power_supply/*/online"):
            vals.append(open(path).read().strip())
        if not vals:
            return None
        return "1" in vals
    except Exception:
        return None


# ------------------------------------------------------------------ vendors

NAME_TABLE = [
    # (regex, bandwidth GB/s, bf16 TFLOPS, memory GiB hint)
    (r"5090", 1792, 210, 32),
    (r"5080", 960, 113, 16),
    (r"5070\s*Ti", 896, 90, 16),
    (r"4090", 1008, 165, 24),
    (r"4080", 717, 97, 16),
    (r"4070\s*Ti", 504, 66, 12),
    (r"4070", 504, 58, 12),
    (r"3090", 936, 71, 24),
    (r"3080", 760, 60, 10),
    (r"A100", 2039, 312, 80),
    (r"H100", 3350, 989, 80),
    (r"H200", 4800, 989, 141),
    (r"B200", 8000, 2250, 180),
    (r"GB200", 8000, 2500, 186),
    (r"RTX PRO 6000", 1792, 210, 96),
    (r"MI300X", 5300, 1300, 192),
    (r"MI325X", 6000, 1300, 256),
    (r"MI350", 8000, 2300, 288),
    (r"Arc\s*B580", 456, 24, 12),
    (r"Arc\s*B390", 153.6, 36, 32),
    (r"M4\s*Max", 546, 34, 128),
    (r"M4\s*Pro", 273, 17, 64),
    (r"M4", 120, 8.5, 32),
    (r"M3\s*Ultra", 800, 55, 192),
    (r"M3\s*Max", 400, 28, 96),
    (r"M3", 100, 7, 24),
    (r"M2\s*Ultra", 800, 55, 192),
]


def estimate(name):
    for pattern, bw, flops, mem in NAME_TABLE:
        if re.search(pattern, name, re.I):
            return bw, flops, mem
    return None, None, None


def nvidia():
    if not which("nvidia-smi"):
        return []
    out = run(
        [
            "nvidia-smi",
            "--query-gpu=index,name,memory.total,memory.used,driver_version,compute_cap,"
            "power.limit,clocks.max.sm,temperature.gpu",
            "--format=csv,noheader,nounits",
        ]
    )
    devs = []
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 9:
            continue
        try:
            mem_gib = round(float(parts[2]) / 1024, 1)
        except ValueError:
            mem_gib = None
        bw, flops, _ = estimate(parts[1])
        devs.append(
            {
                "vendor": "nvidia",
                "index": int(parts[0]),
                "name": parts[1],
                "memory_gib": mem_gib,
                "memory_type": "discrete",
                "driver": parts[4],
                "compute_capability": parts[5],
                "power_limit_w": parts[6],
                "max_sm_clock_mhz": parts[7],
                "temperature_c": parts[8],
                "bandwidth_gbs": bw,
                "bandwidth_source": "estimated" if bw else "unknown",
                "peak_tflops_bf16": flops,
                "flops_source": "estimated" if flops else "unknown",
            }
        )
    return devs


def rocm():
    if not which("rocm-smi"):
        return []
    out = run(
        ["rocm-smi", "--showproductname", "--showmeminfo", "vram", "--json"], timeout=30
    )
    devs = []
    try:
        data = json.loads(out) if out.strip().startswith("{") else {}
    except Exception:
        data = {}
    for key, info in data.items():
        if not isinstance(info, dict):
            continue
        name = info.get("Card series") or info.get("Card SKU") or "AMD GPU"
        total = info.get("VRAM Total Memory (B)") or info.get(
            "VRAM Total Used Memory (B)"
        )
        try:
            mem_gib = round(int(total) / 2**30, 1) if total else None
        except Exception:
            mem_gib = None
        bw, flops, _ = estimate(name)
        devs.append(
            {
                "vendor": "amd",
                "index": key,
                "name": name,
                "memory_gib": mem_gib,
                "memory_type": "discrete",
                "bandwidth_gbs": bw,
                "bandwidth_source": "estimated" if bw else "unknown",
                "peak_tflops_bf16": flops,
                "flops_source": "estimated" if flops else "unknown",
            }
        )
    if not devs:
        out = run(["rocm-smi", "--showproductname"])
        for i, line in enumerate(l for l in out.splitlines() if "GPU" in l):
            devs.append(
                {
                    "vendor": "amd",
                    "index": str(i),
                    "name": line.strip(),
                    "memory_type": "discrete",
                }
            )
    return devs


def intel():
    devs = []
    if which("xpu-smi"):
        out = run(["xpu-smi", "discovery", "-j"], timeout=30)
        try:
            data = json.loads(out)
            for entry in data.get("device_list", []) if isinstance(data, dict) else []:
                name = entry.get("device_name") or entry.get("name") or "Intel GPU"
                bw, flops, _ = estimate(name)
                devs.append(
                    {
                        "vendor": "intel",
                        "index": entry.get("device_id"),
                        "name": name,
                        "memory_type": "unified",
                        "bandwidth_gbs": bw,
                        "bandwidth_source": "estimated" if bw else "unknown",
                        "peak_tflops_bf16": flops,
                        "flops_source": "estimated" if flops else "unknown",
                    }
                )
        except Exception:
            pass
    if not devs and which("clinfo"):
        out = run(["clinfo"], timeout=30)
        for m in re.finditer(r"Device Name\s+(.+)", out):
            name = m.group(1).strip()
            bw, flops, _ = estimate(name)
            devs.append(
                {
                    "vendor": "intel"
                    if re.search(r"intel|arc", name, re.I)
                    else "other",
                    "name": name,
                    "memory_type": "unknown",
                    "bandwidth_gbs": bw,
                    "bandwidth_source": "estimated" if bw else "unknown",
                    "peak_tflops_bf16": flops,
                    "flops_source": "estimated" if flops else "unknown",
                }
            )
            break
    return devs


def apple():
    if sys.platform != "darwin":
        return []
    out = run(["system_profiler", "SPDisplaysDataType", "-json"], timeout=40)
    devs = []
    try:
        data = json.loads(out)
        for gpu in data.get("SPDisplaysDataType", []):
            name = gpu.get("sppci_model") or gpu.get("_name") or "Apple GPU"
            bw, flops, mem = estimate(name)
            devs.append(
                {
                    "vendor": "apple",
                    "name": name,
                    "memory_gib": mem,
                    "memory_type": "unified",
                    "cores": gpu.get("sppci_cores"),
                    "bandwidth_gbs": bw,
                    "bandwidth_source": "estimated" if bw else "unknown",
                    "peak_tflops_bf16": flops,
                    "flops_source": "estimated" if flops else "unknown",
                }
            )
    except Exception:
        pass
    if not devs:
        bw, flops, mem = estimate(platform.machine())
        devs.append(
            {
                "vendor": "apple",
                "name": platform.machine(),
                "memory_type": "unified",
                "bandwidth_gbs": bw,
                "bandwidth_source": "estimated" if bw else "unknown",
                "peak_tflops_bf16": flops,
                "flops_source": "estimated" if flops else "unknown",
            }
        )
    return devs


# --------------------------------------------------------------------- torch


def torch_probe(device_pref="auto"):
    """Measure copy bandwidth and GEMM. Returns (devices, notes)."""
    notes = []
    try:
        import torch  # type: ignore
    except Exception as exc:
        notes.append(
            f"torch not importable ({type(exc).__name__}); hardware numbers are estimated"
        )
        return [], notes

    devices = []
    kinds = []
    if torch.cuda.is_available():
        kinds.append("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        kinds.append("mps")
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        kinds.append("xpu")
    if device_pref != "auto":
        kinds = [device_pref] if device_pref in kinds else kinds
    if not kinds:
        notes.append("torch found but no accelerator backend is available")
        return [], notes

    for kind in kinds:
        try:
            dev = torch.device(kind if kind != "cuda" else "cuda:0")
            count = torch.cuda.device_count() if kind == "cuda" else 1
            dtype = torch.bfloat16
            try:
                if kind == "mps":
                    dtype = torch.float16
                torch.zeros(8, dtype=dtype, device=dev)
            except Exception:
                dtype = torch.float16

            # device to device copy, 512 MiB
            n = 512 * 1024 * 1024 // 2
            a = torch.empty(n, dtype=dtype, device=dev)
            b = torch.empty(n, dtype=dtype, device=dev)
            a.fill_(1.0)
            best_bw = 0.0
            for _ in range(4):
                t0 = time.perf_counter()
                b.copy_(a)
                sync(torch, dev)
                dt = time.perf_counter() - t0
                if dt > 0:
                    best_bw = max(best_bw, (2 * n * 2) / dt / 1e9)
            del a, b

            best_flops = {}
            for size in (4096, 8192):
                try:
                    x = torch.randn(size, size, dtype=dtype, device=dev)
                    y = torch.randn(size, size, dtype=dtype, device=dev)
                    peak = 0.0
                    for _ in range(3):
                        t0 = time.perf_counter()
                        z = x @ y
                        sync(torch, dev)
                        dt = time.perf_counter() - t0
                        if dt > 0:
                            peak = max(peak, (2 * size**3) / dt / 1e12)
                    del x, y, z
                    best_flops[size] = round(peak, 1)
                except Exception:
                    pass

            name = platform.machine()
            if kind == "cuda":
                name = torch.cuda.get_device_name(0)
                props = torch.cuda.get_device_properties(0)
                mem_gib = round(props.total_memory / 2**30, 1)
            elif kind == "mps":
                name = f"Apple GPU ({platform.machine()})"
                mem_gib = None
            else:
                name = getattr(torch.xpu.get_device_properties(0), "name", "Intel GPU")
                mem_gib = None

            devices.append(
                {
                    "vendor": {"cuda": "nvidia", "mps": "apple", "xpu": "intel"}[kind],
                    "backend": kind,
                    "count": count,
                    "name": name,
                    "memory_gib": mem_gib,
                    "memory_type": "unified"
                    if kind in ("mps", "xpu") or "GB10" in name
                    else "discrete",
                    "bandwidth_gbs": round(best_bw, 1),
                    "bandwidth_source": "measured",
                    "peak_tflops_bf16": max(best_flops.values())
                    if best_flops
                    else None,
                    "gemm_tflops": {f"{k}": v for k, v in best_flops.items()},
                    "flops_source": "measured" if best_flops else "unknown",
                    "dtype": str(dtype).replace("torch.", ""),
                }
            )
        except Exception as exc:
            notes.append(f"torch {kind} probe failed: {type(exc).__name__}: {exc}")
    return devices, notes


def sync(torch, dev):
    if dev.type == "cuda":
        torch.cuda.synchronize()
    elif dev.type == "mps":
        torch.mps.synchronize()
    elif dev.type == "xpu":
        torch.xpu.synchronize()


# ----------------------------------------------------------------------- main


def topology():
    """Capture the interconnect matrix; it decides TP/EP/PP more than any flag."""
    out = {}
    if which("nvidia-smi"):
        text = run(["nvidia-smi", "topo", "-m"], timeout=30).strip()
        if text:
            out["nvidia"] = text[:4000]
    if which("rocm-smi"):
        text = run(["rocm-smi", "--showtopo"], timeout=30).strip()
        if text:
            out["amd"] = text[:4000]
    return out or None


def gather(no_bench=False, torch_device="auto"):
    devices = []
    for fn in (nvidia, rocm, intel, apple):
        try:
            devices.extend(fn())
        except Exception:
            pass

    if not no_bench:
        measured, notes = torch_probe(torch_device)
        if measured:
            # Measured numbers win. Keep vendor metadata where the names match.
            for m in measured:
                for d in devices:
                    if m["name"].split()[0] in d.get("name", ""):
                        m.setdefault("driver", d.get("driver"))
                        m.setdefault("power_limit_w", d.get("power_limit_w"))
                        m.setdefault("compute_capability", d.get("compute_capability"))
            devices = measured
    else:
        notes = ["benchmark disabled"]

    ram, ram_src = total_ram_gib()
    du = shutil.disk_usage(os.getcwd())
    ac = on_ac()

    return {
        "schema": SCHEMA,
        "probed_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "os": {
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
            "python": platform.python_version(),
        },
        "cpu": {
            "name": cpu_name(),
            "physical_cores": physical_cores(),
            "logical_cores": os.cpu_count(),
        },
        "ram_gib": ram,
        "ram_source": ram_src,
        "on_ac_power": ac,
        "accelerators": devices,
        "topology": topology(),
        "disk": {
            "path": os.getcwd(),
            "free_gib": round(du.free / 2**30, 1),
            "total_gib": round(du.total / 2**30, 1),
        },
        "notes": notes,
        "bandwidth_gbs": max((d.get("bandwidth_gbs") or 0) for d in devices)
        if devices
        else None,
        "peak_tflops_bf16": max((d.get("peak_tflops_bf16") or 0) for d in devices)
        if devices
        else None,
    }


def physical_cores():
    try:
        import psutil  # type: ignore

        return psutil.cpu_count(logical=False)
    except Exception:
        pass
    try:
        if sys.platform == "win32":
            return None
        if sys.platform == "darwin":
            out = run(["sysctl", "-n", "hw.physicalcpu"]).strip()
            return int(out) if out else None
        text = open("/proc/cpuinfo").read()
        ids = set(re.findall(r"core id\s*:\s*(\d+)", text))
        sockets = len(set(re.findall(r"physical id\s*:\s*(\d+)", text))) or 1
        return len(ids) * sockets if ids else None
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--out", help="write JSON here")
    ap.add_argument(
        "--no-bench",
        action="store_true",
        help="skip the torch bandwidth and GEMM probes",
    )
    ap.add_argument(
        "--torch-device", default="auto", choices=["auto", "cuda", "mps", "xpu"]
    )
    ap.add_argument(
        "--json", action="store_true", help="print JSON instead of a summary"
    )
    args = ap.parse_args()

    data = gather(no_bench=args.no_bench, torch_device=args.torch_device)
    if args.out:
        with open(args.out, "w") as f:
            json.dump(data, f, indent=2)
        print(f"wrote {args.out}")
    if args.json:
        print(json.dumps(data, indent=2))
        return

    print(
        f"OS       {data['os']['system']} {data['os']['release']} ({data['os']['machine']})"
    )
    cores = data["cpu"].get("physical_cores")
    core_text = f"{cores}c/" if cores else ""
    print(f"CPU      {data['cpu']['name']}  {core_text}{data['cpu']['logical_cores']}t")
    print(f"RAM      {data['ram_gib']} GiB ({data['ram_source']})")
    ac = data["on_ac_power"]
    print(f"Power    {'AC' if ac else 'battery' if ac is False else 'unknown'}")
    if not data["accelerators"]:
        print("GPU      none detected")
    for d in data["accelerators"]:
        bw = d.get("bandwidth_gbs")
        fl = d.get("peak_tflops_bf16")
        print(
            f"GPU      {d.get('name')}  {d.get('memory_gib') or '?'} GiB {d.get('memory_type', '')}  "
            f"{bw or '?'} GB/s ({d.get('bandwidth_source')})  {fl or '?'} TFLOPS BF16 ({d.get('flops_source')})"
        )
    print(f"Disk     {data['disk']['free_gib']} GiB free at {data['disk']['path']}")
    for note in data["notes"]:
        print(f"note     {note}")
    if data["bandwidth_gbs"]:
        print(
            "\nUse these in ceiling.py: "
            f"--bandwidth {data['bandwidth_gbs']} --peak-tflops {data['peak_tflops_bf16'] or '?'}"
        )
    if ac is False:
        print(
            "WARNING  on battery: results will be 8-10% slower and are not comparable"
        )


if __name__ == "__main__":
    main()
