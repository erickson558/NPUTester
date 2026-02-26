from __future__ import annotations

import json
import re
import subprocess
import sys
from dataclasses import dataclass


@dataclass(slots=True)
class NPUDeviceInfo:
    name: str
    manufacturer: str
    pnp_device_id: str | None = None


def detect_windows_npu_devices(timeout_seconds: int = 6) -> list[NPUDeviceInfo]:
    """Best-effort detection of NPU-like devices from Windows PnP inventory."""
    if sys.platform != "win32":
        return []

    ps_script = r"""
$items = Get-CimInstance Win32_PnPEntity |
    Where-Object {
        $_.Name -match '(?i)\bNPU\b|Neural|Compute Accelerator|Ryzen AI|Intel\(R\)\s*AI'
    } |
    Select-Object Name, Manufacturer, PNPDeviceID
$items | ConvertTo-Json -Compress
"""
    try:
        result = subprocess.run(
            ["powershell", "-NoProfile", "-NonInteractive", "-Command", ps_script],
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
            check=False,
        )
        if result.returncode != 0:
            return []
        raw = result.stdout.strip()
        if not raw:
            return []
        parsed = json.loads(raw)
    except Exception:
        return []

    entries = parsed if isinstance(parsed, list) else [parsed]
    devices: list[NPUDeviceInfo] = []
    for item in entries:
        if not isinstance(item, dict):
            continue
        name = str(item.get("Name") or "").strip()
        manufacturer = str(item.get("Manufacturer") or "").strip()
        pnp_id = str(item.get("PNPDeviceID") or "").strip() or None
        if not name:
            continue
        if not re.search(
            r"(?i)\bnpu\b|neural|compute accelerator|ryzen ai|intel\(r\)\s*ai",
            name,
        ):
            continue
        devices.append(NPUDeviceInfo(name=name, manufacturer=manufacturer, pnp_device_id=pnp_id))
    return devices


def has_amd_npu(devices: list[NPUDeviceInfo]) -> bool:
    return any("amd" in device.manufacturer.lower() for device in devices)
