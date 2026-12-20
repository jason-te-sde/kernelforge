"""What machine this is, and what state it is in: the record stored beside every result."""

from __future__ import annotations

import json
import os
import platform
import re
import subprocess
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from kernelforge.model.hardware import Hardware, MicroEfficiency


def run_text(command: Sequence[str]) -> str:
    """The stdout of `command`, or "" when it is missing or fails."""
    try:
        done = subprocess.run(command, capture_output=True, text=True, timeout=10, check=False)
    except (OSError, subprocess.SubprocessError):
        return ""
    return done.stdout if done.returncode == 0 else ""


def read_sysctl(name: str) -> str | None:
    text = run_text(["sysctl", "-n", name]).strip()
    return text or None


def parse_pmset_batt(text: str) -> bool | None:
    """True on AC power, False on battery, None when `pmset -g batt` said neither."""
    if "'AC Power'" in text:
        return True
    if "'Battery Power'" in text:
        return False
    return None


def parse_lowpowermode(text: str) -> bool | None:
    """The `lowpowermode` line of `pmset -g`, or None when the line is absent."""
    match = re.search(r"^\s*lowpowermode\s+(\d+)\s*$", text, flags=re.MULTILINE)
    if match is None:
        return None
    return match.group(1) != "0"


def parse_therm(text: str) -> str | None:
    """A short state from `pmset -g therm`: nominal, cpu_speed_limit=N, warning, or None."""
    if not text.strip():
        return None
    limit = re.search(r"CPU_Speed_Limit\s*=\s*(\d+)", text)
    if limit is not None and int(limit.group(1)) < 100:
        return f"cpu_speed_limit={limit.group(1)}"
    if re.search(r"^(Thermal|Performance) warning level", text, flags=re.MULTILINE):
        return "warning"
    if "No thermal warning level has been recorded" in text:
        return "nominal"
    return None


def _int_or_none(text: str | None) -> int | None:
    return int(text) if text is not None and text.isdigit() else None


def _compiler_id() -> str | None:
    for compiler in (os.environ.get("CXX"), "c++"):
        if compiler:
            first = run_text([compiler, "--version"]).splitlines()
            if first:
                return first[0].strip()
    return None


def machine_record() -> dict[str, Any]:
    """Chip, core and cache layout, OS, compiler and the current power and thermal state.

    A field the OS does not report is None. No field holds a local path.
    """
    darwin = platform.system() == "Darwin"
    chip = read_sysctl("machdep.cpu.brand_string") if darwin else platform.processor() or None
    cores = {
        "performance": _int_or_none(read_sysctl("hw.perflevel0.physicalcpu")),
        "efficiency": _int_or_none(read_sysctl("hw.perflevel1.physicalcpu")),
        "logical": os.cpu_count(),
    }
    caches = {
        "l1d": _int_or_none(read_sysctl("hw.perflevel0.l1dcachesize")),
        "l2": _int_or_none(read_sysctl("hw.perflevel0.l2cachesize")),
        "line": _int_or_none(read_sysctl("hw.cachelinesize")),
    }
    os_version = (
        f"macOS {platform.mac_ver()[0]}" if darwin else f"{platform.system()} {platform.release()}"
    )
    return {
        "chip": chip,
        "perflevel_cores": cores,
        "cache_bytes": caches,
        "os_version": os_version,
        "compiler": _compiler_id(),
        "on_ac_power": parse_pmset_batt(run_text(["pmset", "-g", "batt"])),
        "low_power_mode": parse_lowpowermode(run_text(["pmset", "-g"])),
        "thermal": parse_therm(run_text(["pmset", "-g", "therm"])),
    }


def load_hardware(path: Path | str) -> Hardware:
    """Reads a result file written by `kf hw`.

    It lives here, not in kernelforge.model, because the model package does no I/O.
    """
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return Hardware.from_dict(data)


def load_micro_efficiency(path: Path | str, hw: Hardware) -> MicroEfficiency:
    """Reads the file `kf-microkernel` printed (results/hardware/microkernel.json)."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return MicroEfficiency.from_dict(data, hw)
