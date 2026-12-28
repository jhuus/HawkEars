"""Reject model files in HawkEars package data and the Inno Setup input tree."""

import argparse
from importlib.metadata import distribution
from pathlib import Path, PurePosixPath
import zipfile

WEIGHT_SUFFIXES = {
    ".pt",
    ".pth",
    ".ckpt",
    ".onnx",
    ".safetensors",
    ".torchscript",
    ".jit",
    ".tflite",
    ".mlmodel",
    ".mlpackage",
    ".h5",
    ".keras",
    ".pb",
    ".weights",
}


def check_name(name):
    path = PurePosixPath(name.replace("\\", "/").casefold())
    if (
        path.suffix in WEIGHT_SUFFIXES
        or path.name in {"weight.bin", "weights.bin", "pytorch_model.bin"}
        or path.name.startswith("pytorch_model-")
        and path.suffix == ".bin"
        or any(
            p == "ckpt" or p.startswith("ckpt-") or p.endswith(".mlpackage")
            for p in path.parts
        )
    ):
        raise ValueError(f"Model weights are forbidden in Windows builds: {name}")


def check_zip(source, location, depth=0):
    if depth > 4:
        raise ValueError(f"Too many nested archives in {location}")
    with zipfile.ZipFile(source) as archive:
        # PyTorch state dictionaries are ZIP containers even when renamed.
        if any(n.endswith("/data.pkl") for n in archive.namelist()):
            raise ValueError(f"PyTorch checkpoint found in {location}")
        for entry in archive.infolist():
            name = f"{location}!/{entry.filename}"
            check_name(name)
            if entry.filename.lower().endswith((".zip", ".whl", ".npz")):
                with archive.open(entry) as nested:
                    check_zip(nested, name, depth + 1)


def check_tree(root):
    if not root.is_dir():
        raise FileNotFoundError(root)
    for path in root.rglob("*"):
        name = path.relative_to(root).as_posix()
        check_name(name)
        if not path.is_file():
            continue
        with path.open("rb") as stream:
            is_zip = stream.read(4) == b"PK\x03\x04"
        if is_zip or path.suffix.lower() in {".zip", ".whl", ".npz"}:
            check_zip(path, name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", nargs="?", type=Path)
    args = parser.parse_args()
    root = args.directory or distribution("hawkears").locate_file("hawkears")
    check_tree(root)
    print(f"Checked for bundled model weights in {root}")
