#!/usr/bin/env python3
"""Package a full dual-scope BirdCODE bundle as a local release ZIP and SHA-256 sidecar."""

import argparse
from hashlib import file_digest
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZipInfo

from hawkears.core.birdcode_bundle import validate_birdcode_bundle
from hawkears.core.package_regions import BIRDCODE_BUNDLE_FILES

LICENSES = (
    Path(__file__).resolve().parents[1] / "install" / "canada" / "data" / "licenses"
)


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def package(checkpoint: Path, output: Path) -> None:
    sidecar = output.with_name(output.name + ".sha256")
    if output.suffix != ".zip" or output.exists() or sidecar.exists():
        raise ValueError("Choose a new .zip output path")

    sources = {
        name: (
            LICENSES / Path(name).name
            if name.startswith("licenses/")
            else checkpoint / name
        )
        for name in BIRDCODE_BUNDLE_FILES
    }
    for path in sources.values():
        if not path.is_file() or path.stat().st_size == 0:
            raise ValueError(f"Missing or empty bundle input: {path}")
    validate_birdcode_bundle(checkpoint)

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(
        prefix=".birdcode-release-", dir=output.parent
    ) as directory:
        staged_zip = Path(directory) / output.name
        staged_sidecar = Path(directory) / sidecar.name
        with ZipFile(staged_zip, "x") as archive:
            for name, path in sources.items():
                # Fixed member timestamps make archives reproducible for identical inputs.
                with (
                    path.open("rb") as source,
                    archive.open(ZipInfo(name), "w") as target,
                ):
                    shutil.copyfileobj(source, target, 1024 * 1024)
        staged_sidecar.write_text(
            f"{sha256(staged_zip)}  {output.name}\n", encoding="utf-8"
        )
        staged_zip.rename(output)
        staged_sidecar.rename(sidecar)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    package(args.checkpoint, args.output)
    print(f"Saved {args.output} and its SHA-256 sidecar")


if __name__ == "__main__":
    main()
