"""Windows distribution checks that can also run on Linux."""

from io import BytesIO
from pathlib import Path
import subprocess
import sys
import zipfile

import pytest

WINDOWS = Path(__file__).resolve().parents[1] / "packaging/windows"


def check(directory):
    return subprocess.run(
        [sys.executable, str(WINDOWS / "check_weights.py"), str(directory)],
        capture_output=True,
        text=True,
    )


@pytest.mark.parametrize(
    "filename",
    [
        "best_model.pt",
        "BirdNET+_V3.0-preview3.1_Global_11K_FP32.PT",
        "model.safetensors",
        "main.ckpt",
        "cpu.onnx",
        "model.pth",
        "ckpt-birdcode/metadata.json",
        "a.mlpackage/Data/weight.bin",
    ],
)
def test_reject_weights(tmp_path, filename):
    path = tmp_path / "hawkears" / filename
    path.parent.mkdir(parents=True)
    path.touch()
    result = check(tmp_path)
    assert result.returncode and "Model weights" in result.stderr


def test_reject_nested_model_bundle(tmp_path):
    inner = BytesIO()
    with zipfile.ZipFile(inner, "w") as archive:
        archive.writestr("checkpoint/best_model.pt", b"test")
    with zipfile.ZipFile(tmp_path / "data.zip", "w") as archive:
        archive.writestr("bundle.zip", inner.getvalue())
    result = check(tmp_path)
    assert result.returncode and "best_model.pt" in result.stderr


def test_reject_renamed_torch_checkpoint(tmp_path):
    with zipfile.ZipFile(tmp_path / "resource.dat", "w") as archive:
        archive.writestr("archive/data.pkl", b"test")
    result = check(tmp_path)
    assert result.returncode and "PyTorch checkpoint" in result.stderr


def test_allow_packaged_metadata_and_occurrence_data():
    result = check(WINDOWS.parents[1] / "install")
    assert result.returncode == 0, result.stderr


def test_windows_birdcode_inference():
    pytest.importorskip("resampy")
    # Isolate the Windows loader from the optional full CLI package.
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; sys.path.insert(0, sys.argv[1]); "
            "sys.path.insert(0, sys.argv[2]); import torch; torch.set_num_threads(2); "
            "from birdcode_smoke import check_birdcode; check_birdcode()",
            str(WINDOWS.parents[1] / "src"),
            str(WINDOWS),
        ],
        check=True,
    )
