"""CLI-only installation of the optional BirdCODE runtime."""

from importlib import metadata
from pathlib import Path
import subprocess
import sys
import tempfile

from hawkears.core.birdcode_bundle import file_sha256

RUNTIME_VERSION = "0.1.0+hawkears.1"
RUNTIME_WHEEL = f"sound_event_detection-{RUNTIME_VERSION}-py3-none-any.whl"
RUNTIME_URL: str | None = (
    "https://github.com/jhuus/HawkEars/releases/download/birdcode-1.0.0/"
    "sound_event_detection-0.1.0+hawkears.1-py3-none-any.whl"
)
RUNTIME_SHA256 = "32ca35d4e8a50f930d8c276324ca681f68ed5d921a38ca9ad6e13420aa8f273f"


def ensure_birdcode_dependencies(wheel: Path | None = None) -> None:
    """Install the pinned loader without changing the installed PyTorch builds."""
    if sys.version_info < (3, 12):
        raise ValueError("BirdCODE requires Python 3.12 or newer.")
    try:
        installed = metadata.version("sound-event-detection")
    except metadata.PackageNotFoundError:
        installed = None
    if installed == RUNTIME_VERSION and wheel is None:
        return
    if sys.prefix == sys.base_prefix:
        raise ValueError(
            "Install BirdCODE in a virtual environment, or manage its dependencies "
            "yourself and pass --no-install-dependencies."
        )
    with tempfile.TemporaryDirectory(prefix="hawkears-birdcode-runtime-") as temporary:
        directory = Path(temporary)
        if wheel is None:
            if RUNTIME_URL is None:
                raise ValueError(
                    f"BirdCODE runtime download is not configured. Supply --birdcode-wheel "
                    f"/path/to/{RUNTIME_WHEEL}, or install it yourself and pass "
                    "--no-install-dependencies."
                )
            from hawkears.core.initializer import _download_archive

            wheel = directory / RUNTIME_WHEEL
            _download_archive(RUNTIME_URL, wheel, reporthook=lambda *_: None)
        if wheel.name != RUNTIME_WHEEL or file_sha256(wheel) != RUNTIME_SHA256:
            raise ValueError(
                "BirdCODE runtime wheel name or SHA-256 does not match the pinned release."
            )
        constraints = directory / "constraints.txt"
        protected = []
        for package in ("torch", "torchvision", "torchaudio"):
            try:
                protected.append(f"{package}==={metadata.version(package)}")
            except metadata.PackageNotFoundError as exc:
                raise ValueError(
                    f"Install compatible torch, torchvision and torchaudio builds first; {package} is missing."
                ) from exc
        constraints.write_text("\n".join(protected) + "\n", encoding="utf-8")
        try:
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "pip",
                    "install",
                    "--upgrade-strategy",
                    "only-if-needed",
                    "--constraint",
                    str(constraints),
                    str(wheel),
                    f"hawkears[birdcode]==={metadata.version('hawkears')}",
                ],
                check=True,
            )
        except subprocess.CalledProcessError as exc:
            raise ValueError(
                "BirdCODE dependency installation failed. Review pip's output; "
                "the installed PyTorch versions were constrained. Model installation has not started."
            ) from exc
