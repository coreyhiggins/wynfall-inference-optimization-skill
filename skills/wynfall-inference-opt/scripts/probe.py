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
  bandwidth from a full SKU match when no benchmark is possible.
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

# Only use full SKU matches. A family name can denote multiple memory buses,
# power classes and capacities. Neither installed memory nor BF16 is inferred.
BANDWIDTH_GBS = {
    "geforce rtx 5090": 1792, "geforce rtx 5080": 960,
    "geforce rtx 5070 ti": 896, "geforce rtx 4090": 1008,
    "geforce rtx 4080": 717, "geforce rtx 4070 ti": 504,
    "geforce rtx 3090": 936, "h100 80gb hbm3": 3350,
    "a100-sxm4-80gb": 2039, "instinct mi300x": 5300,
    "instinct mi325x": 6000, "arc b580 graphics": 456,
}


def canonical(name):
    return re.sub(r"^(nvidia|amd|intel)\s+", "", " ".join(name.casefold().split()))


def estimate(name):
    return BANDWIDTH_GBS.get(canonical(name)), None, None


def memory_type(vendor, name):
    if vendor == "apple" or "gb10" in name.lower():
        return "unified"
    if vendor == "nvidia" or re.search(r"\b(mi\d{3}\w*|arc\s+[ab]\d{3})\b", name, re.I):
        return "discrete"
    return "unknown"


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
    # Older drivers can reject the whole query for a single unsupported field.
    if not out.strip():
        out = run(["nvidia-smi", "--query-gpu=index,name,memory.total,memory.used,driver_version",
                   "--format=csv,noheader,nounits"])
    devs = []
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) == 5:
            parts.extend([None] * 4)
        if len(parts) < 9 or not parts[0].isdigit():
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
                "memory_type": memory_type("nvidia", parts[1]),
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
        total = info.get("VRAM Total Memory (B)")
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
                "memory_type": memory_type("amd", name),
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
                    "memory_type": "unknown",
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
                        "memory_type": memory_type("intel", name),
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
            if not re.search(r"intel|arc", name, re.I) or "cpu" in name.lower():
                continue
            bw, flops, _ = estimate(name)
            devs.append(
                {
                    "vendor": "intel",
                    "name": name,
                    "memory_type": memory_type("intel", name),
                    "bandwidth_gbs": bw,
                    "bandwidth_source": "estimated" if bw else "unknown",
                    "peak_tflops_bf16": flops,
                    "flops_source": "estimated" if flops else "unknown",
                }
            )
    return devs


def apple():
    if sys.platform != "darwin" or platform.machine() != "arm64":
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


def torch_probe(device_pref="auto", index=0):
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
        kinds = [device_pref] if device_pref in kinds else []
    if not kinds:
        notes.append("requested torch accelerator backend unavailable")
        return [], notes

    for kind in kinds:
        try:
            count = 1 if kind == "mps" else getattr(torch, kind).device_count()
            if index >= count:
                notes.append(f"{kind}:{index} unavailable ({count} visible)")
                continue
            dev = torch.device(kind if kind == "mps" else f"{kind}:{index}")
            vendor = {"cuda": "amd" if getattr(torch.version, "hip", None) else "nvidia",
                      "mps": "apple", "xpu": "intel"}[kind]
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
            b.copy_(a)
            sync(torch, dev)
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
                    z = x @ y
                    sync(torch, dev)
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
                name = torch.cuda.get_device_name(index)
                props = torch.cuda.get_device_properties(index)
                mem_gib = round(props.total_memory / 2**30, 1)
            elif kind == "mps":
                name = f"Apple GPU ({platform.machine()})"
                mem_gib = None
            else:
                name = getattr(torch.xpu.get_device_properties(index), "name", "Intel GPU")
                mem_gib = None

            devices.append(
                {
                    "vendor": vendor,
                    "backend": kind,
                    "runtime_index": index,
                    "count": count,
                    "name": name,
                    "memory_gib": mem_gib,
                    "memory_type": memory_type(vendor, name),
                    "bandwidth_gbs": round(best_bw, 1),
                    "bandwidth_source": "measured",
                    "peak_tflops_bf16": max(best_flops.values())
                    if best_flops and dtype == torch.bfloat16
                    else None,
                    "peak_tflops_fp16": max(best_flops.values())
                    if best_flops and dtype == torch.float16 else None,
                    "gemm_tflops": {f"{k}": v for k, v in best_flops.items()},
                    "flops_source": "measured" if best_flops and dtype == torch.bfloat16 else "unknown",
                    "dtype": str(dtype).replace("torch.", ""),
                }
            )
        except Exception as exc:
            notes.append(f"torch {kind} probe failed: {type(exc).__name__}: {exc}")
    return devices, notes


def sync(torch, dev):
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    elif dev.type == "mps":
        torch.mps.synchronize()
    elif dev.type == "xpu":
        torch.xpu.synchronize(dev)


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


def merge_measurements(devices, measured, notes):
    for result in measured:
        matches = [i for i, entry in enumerate(devices)
                   if entry["vendor"] == result["vendor"]
                   and (canonical(entry["name"]) == canonical(result["name"])
                        or result["vendor"] == "apple")]
        # Runtime visibility can reorder identical cards or expose a partition.
        # Never attach power, clocks or driver metadata by ordinal alone.
        reported = devices[matches[0]].get("memory_gib") if len(matches) == 1 else None
        visible = result.get("memory_gib")
        same_size = reported and visible and abs(reported - visible) <= max(0.1, reported * 0.01)
        if len(matches) == 1 and (same_size or result["vendor"] == "apple"):
            i = matches[0]
            devices[i].update({k: v for k, v in result.items()
                               if v is not None and k != "name"})
        else:
            same_vendor = any(d["vendor"] == result["vendor"] for d in devices)
            devices.append(result)
            if same_vendor:
                notes.append("Ambiguous device identity. Separate runtime observation "
                             "may duplicate a management entry. Do not sum memory.")


def gather(no_bench=False, torch_device="auto", torch_index=0):
    devices = []
    for fn in (nvidia, rocm, intel, apple):
        try:
            devices.extend(fn())
        except Exception:
            pass

    if not no_bench:
        measured, notes = torch_probe(torch_device, torch_index)
        merge_measurements(devices, measured, notes)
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
        "bandwidth_gbs": devices[0].get("bandwidth_gbs") if len(devices) == 1 else None,
        "peak_tflops_bf16": devices[0].get("peak_tflops_bf16") if len(devices) == 1 else None,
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
    ap.add_argument("--torch-index", type=int, default=0, help="visible runtime ordinal to benchmark")
    args = ap.parse_args()
    if args.torch_index < 0 or (args.torch_index and args.torch_device == "auto"):
        ap.error("use a non-negative index and specify --torch-device for a nonzero index")

    data = gather(no_bench=args.no_bench, torch_device=args.torch_device, torch_index=args.torch_index)
    if args.out:
        with open(args.out, "w") as f:
            json.dump(data, f, indent=2)
        print(f"wrote {args.out}", file=sys.stderr)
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
    for i, d in enumerate(data["accelerators"]):
        bw = d.get("bandwidth_gbs")
        fl = d.get("peak_tflops_bf16")
        print(
            f"GPU [{i}]  {d.get('name')}  {d.get('memory_gib') or '?'} GiB {d.get('memory_type', '')}  "
            f"{bw or '?'} GB/s ({d.get('bandwidth_source')})  {fl or '?'} TFLOPS BF16 ({d.get('flops_source')})"
        )
    print(f"Disk     {data['disk']['free_gib']} GiB free at {data['disk']['path']}")
    for note in data["notes"]:
        print(f"note     {note}")
    if data["bandwidth_gbs"] and data["peak_tflops_bf16"]:
        print(
            "\nUse these in ceiling.py: "
            f"--bandwidth {data['bandwidth_gbs']} --peak-tflops {data['peak_tflops_bf16'] or '?'}"
        )
    if ac is False:
        print(
            "WARNING  on battery: compare only with the same power conditions"
        )


if __name__ == "__main__":
    main()
