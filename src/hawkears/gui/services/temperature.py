"""Read CPU and inference GPU temperature sensors for the desktop application."""

from dataclasses import dataclass
from http.client import HTTPConnection, HTTPException
import json
import math
import os
import platform
import re
import shutil
import subprocess
import sys
from uuid import UUID

import psutil


@dataclass(frozen=True)
class Temperatures:
    cpu: float | None = None
    gpu: float | None = None


def _celsius(value: object) -> float | None:
    if not isinstance(value, (int, float, str)) or isinstance(value, bool):
        return None
    try:
        degrees = float(value)
    except ValueError:
        return None
    return degrees if math.isfinite(degrees) and 0 < degrees <= 150 else None


def _command(*args: str) -> str:
    try:
        return subprocess.run(
            args,
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            stdin=subprocess.DEVNULL,
            text=True,
            encoding="utf-8",
            timeout=2,
            creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0,
        ).stdout.strip()
    except (OSError, UnicodeError, subprocess.SubprocessError):
        return ""


def _linux_cpu_temperature() -> float | None:
    try:
        groups = psutil.sensors_temperatures()
    except (AttributeError, OSError, psutil.Error):
        return None

    readings = []
    for driver, sensors in groups.items():
        for sensor in sensors:
            label = sensor.label.casefold()
            if (
                (driver == "coretemp" and label.startswith("package id "))
                or (driver in {"k10temp", "zenpower"} and label in {"tdie", "tctl"})
                or driver in {"cpu_thermal", "cpu-thermal"}
            ):
                degrees = _celsius(sensor.current)
                if degrees is not None:
                    readings.append(degrees)
    return max(readings, default=None)


def _windows_cpu_temperature() -> float | None:
    # Read only the local LibreHardwareMonitor endpoint. Ignore generic ACPI zones.
    connection = HTTPConnection("127.0.0.1", 8085, timeout=1)
    try:
        connection.request("GET", "/data.json")
        response = connection.getresponse()
        if response.status != 200:
            return None
        root = json.loads(response.read(1024 * 1024))
    except (OSError, HTTPException, ValueError, RecursionError):
        return None
    finally:
        connection.close()

    readings = []
    nodes = [root]
    while nodes:
        node = nodes.pop()
        if not isinstance(node, dict):
            continue
        sensor = str(node.get("SensorId", ""))
        name = node.get("Text")
        if re.fullmatch(r"/(?:intelcpu|amdcpu)/\d+/temperature/\d+", sensor) and name in (
            "CPU Package", "Core (Tctl/Tdie)", "Core (Tdie)", "Core (Tctl)"
        ):
            value = node.get("RawValue")
            # Some LibreHardwareMonitor builds also include units in RawValue.
            if isinstance(value, str) and value.strip().endswith("°C"):
                value = value.strip().removesuffix("°C").replace(",", ".")
            degrees = _celsius(value)
            if degrees is not None:
                readings.append(degrees)
        children = node.get("Children")
        if isinstance(children, list):
            nodes.extend(children)
    return max(readings, default=None)


def _mac_temperatures() -> Temperatures:
    # Include typical package-manager locations for GUI launches outside a shell.
    path = os.pathsep.join(
        ("/opt/homebrew/bin", "/opt/local/bin", "/usr/local/bin", os.getenv("PATH", ""))
    )
    if platform.machine() == "x86_64":
        cpu_temp = shutil.which("osx-cpu-temp", path=path)
        if cpu_temp is not None:
            return Temperatures(_celsius(_command(cpu_temp, "-C").removesuffix("°C")))
        return Temperatures()

    macmon = shutil.which("macmon", path=path)
    if macmon is None:
        return Temperatures()
    lines = _command(macmon, "pipe", "-s", "1", "-i", "500").splitlines()
    if not lines:
        return Temperatures()
    try:
        data = json.loads(lines[-1])
    except ValueError:
        return Temperatures()
    temperatures = data.get("temp") if isinstance(data, dict) else None
    if not isinstance(temperatures, dict):
        return Temperatures()
    return Temperatures(
        _celsius(temperatures.get("cpu_temp_avg")),
        _celsius(temperatures.get("gpu_temp_avg")),
    )


class TemperatureSensors:
    """Resolve the CUDA device once, then poll both sensors independently."""

    def __init__(self, device: str) -> None:
        self._device = device
        self._cuda_id: str | None = None

    def read(self) -> Temperatures:
        if sys.platform == "darwin":
            return _mac_temperatures()
        cpu = None
        if sys.platform.startswith("linux"):
            cpu = _linux_cpu_temperature()
        elif sys.platform == "win32":
            cpu = _windows_cpu_temperature()
        gpu = self._cuda_temperature() if self._device == "cuda" else None
        return Temperatures(cpu, gpu)

    def _cuda_temperature(self) -> float | None:
        nvidia_smi = shutil.which("nvidia-smi")
        if nvidia_smi is None:
            return None
        if self._cuda_id is None:
            try:
                import torch

                # Use the UUID rather than the physical ordinal. CUDA may have
                # reordered or hidden devices through CUDA_VISIBLE_DEVICES.
                properties = torch.cuda.get_device_properties(torch.cuda.current_device())
                uuid = str(properties.uuid)
            except (ImportError, AttributeError, OSError, RuntimeError):
                return None
            if not uuid.startswith(("GPU-", "MIG-")):
                try:
                    uuid = f"GPU-{UUID(uuid)}"
                except ValueError:
                    return None
            self._cuda_id = uuid
        return _celsius(
            _command(
                nvidia_smi,
                f"--id={self._cuda_id}",
                "--query-gpu=temperature.gpu",
                "--format=csv,noheader,nounits",
            )
        )
