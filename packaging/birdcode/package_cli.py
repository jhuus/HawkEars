"""Bundle the three preview wheels for a single pip install."""

import argparse
from pathlib import Path
from zipfile import ZipFile


def package_cli(directory: Path, output: Path) -> None:
    requirements = Path(__file__).resolve().parents[2] / "requirements-birdcode.txt"
    loader = next(
        line.strip()
        for line in requirements.read_text(encoding="utf-8").splitlines()
        if line.startswith("./sound_event_detection-")
    )
    wheels = []
    for pattern in ("hawkears-*.whl", "britekit-*.whl", loader[2:]):
        matches = list(directory.glob(pattern))
        if len(matches) != 1:
            raise ValueError(f"Expected exactly one {pattern} in {directory}")
        wheels.append(matches[0])

    lines = [f"./{wheel.name}" for wheel in wheels]
    lines[0] += "[birdcode]"
    with ZipFile(output, "x") as archive:
        for wheel in wheels:
            archive.write(wheel, wheel.name)
        archive.writestr(requirements.name, "\n".join(lines) + "\n")
        archive.write(Path(__file__).with_name("INSTALL.md"), "INSTALL.md")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Directory with the three wheels")
    parser.add_argument("output", type=Path, help="New ZIP file to create")
    args = parser.parse_args()
    package_cli(args.directory, args.output)
