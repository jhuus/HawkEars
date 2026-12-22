"""Exercise the installed desktop package with local checkpoints and sample audio.

Run from outside the checkout with a wheel installed in the active environment.
No model downloads or changes to existing projects are made.
"""

import argparse
import csv
from dataclasses import asdict
from importlib import resources, util
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from time import perf_counter

import torch
from britekit import util as britekit_util
from PySide6.QtCore import QCoreApplication

import hawkears
from hawkears.core.package_regions import default_package_region, package_resources
from hawkears.gui.database import ProjectDatabase
from hawkears.gui.database.records import Species, SpeciesDefinition
from hawkears.gui.services.analysis_runner import AnalysisRunner
from hawkears.gui.services.class_catalog import load_class_catalog, load_global_catalog
from hawkears.gui.services.model_coverage import check_models

# Counts for the bundled catalogs and unmodified ensemble weights.
COVERAGE = {
    "hawkears": (431, 430),
    "birdcode": (380, 8920),
    "birdnet": (428, 11560),
    "hawkears+birdcode": (431, 8978),
    "hawkears+birdnet": (431, 11560),
    "birdcode+birdnet": (392, 11560),
    "hawkears+birdcode+birdnet": (431, 11560),
}


def verify_alternate_codes(root: Path) -> None:
    """Compare installed data and every main checkpoint with the bundled catalog."""
    catalog = package_resources(default_package_region()).joinpath(
        "data", "classes.csv"
    )
    with catalog.open("r", encoding="utf-8-sig") as stream:
        expected = {row["Code"]: row["AltCode"] for row in csv.DictReader(stream)}
    if not all(expected.values()) or len(set(expected.values())) != len(expected):
        raise ValueError("Missing or duplicate Canadian alternate codes")
    with (root / "data/classes.csv").open(encoding="utf-8-sig") as stream:
        installed = {row["Code"]: row["AltCode"] for row in csv.DictReader(stream)}
    if installed != expected:
        raise ValueError("Installed Canadian codes differ from the bundled catalog")
    checkpoints = sorted((root / "data/ckpt").glob("*.ckpt"))
    if len(checkpoints) != 4:
        raise ValueError("Expected four main HawkEars checkpoints")
    for path in checkpoints:
        metadata = torch.load(path, map_location="meta", weights_only=True)[
            "hyper_parameters"
        ]
        codes = metadata["train_class_codes"]
        alternate = metadata["train_class_alt_codes"]
        if (
            len(codes) != len(expected)
            or dict(zip(codes, alternate, strict=True)) != expected
        ):
            raise ValueError(f"Canadian alternate codes differ in {path.name}")


def verify(
    root: Path,
    audio: Path,
    scope: str,
    mode: str,
    targets: list[Species],
    target: SpeciesDefinition,
    openvino: bool,
) -> None:
    settings = dict(
        scope=scope, model_mode=mode, min_score=0.35, num_threads=1, max_models=4
    )
    check = check_models(root, settings, targets, openvino=openvino)
    supported = len(targets) - len(check.unsupported)
    if check.missing or check.runtime_error or check.error:
        raise RuntimeError(f"{check.missing} {check.runtime_error} {check.error}")
    if supported != COVERAGE[mode][int(scope == "global")]:
        raise RuntimeError(f"Unexpected coverage of {supported} species")
    with TemporaryDirectory() as directory:
        folder = Path(directory)
        copyfile(audio, folder / audio.name)
        db = ProjectDatabase.create(folder / "survey.hawkears", "Survey", scope=scope)
        db.species.set_project_species_from_catalog([target])
        runner = AnalysisRunner(
            db.path, folder, False, db.species.list_project_species(), settings, root
        )
        failures = []
        runner.failed.connect(lambda _, details: failures.append(details))
        runner.run()
        if failures:
            raise RuntimeError(failures[0])
        reopened = ProjectDatabase.open(db.path)
        (run,) = reopened.analysis.list_runs()
        hits = reopened.detections.list_results(run.id)
        if (
            run.status != "completed"
            or run.scope != scope
            or not run.timing
            or not hits
        ):
            raise RuntimeError(f"Unexpected run result {run}")
        expected_id = "BN-7001" if scope == "global" else None
        if any(
            hit.ebird_code != "comyel" or hit.birdnet_id != expected_id for hit in hits
        ):
            raise RuntimeError(f"Unexpected species in {hits}")
        print(scope, mode, supported, "supported,", len(hits), "detections", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_root", type=Path)
    args = parser.parse_args()
    app = QCoreApplication([])
    sample = package_resources(default_package_region()).joinpath(
        "recordings", "CommonYellowthroat.mp3"
    )
    openvino = (
        britekit_util.get_device() == "cpu" and util.find_spec("openvino") is not None
    )
    root = args.data_root.expanduser().resolve()
    print("Testing", hawkears.__file__, flush=True)
    started = perf_counter()
    verify_alternate_codes(root)
    for scope in ("canada", "global"):
        definitions = (
            load_global_catalog()
            if scope == "global"
            else load_class_catalog(
                root / "data/classes.csv",
                root / "data/taxonomy.csv",
                include_birdcode=True,
            )
        )
        targets = [Species(id=i, **asdict(item)) for i, item in enumerate(definitions)]
        target = next(item for item in definitions if item.ebird_code == "comyel")
        with resources.as_file(sample) as audio:
            for mode in COVERAGE:
                verify(root, audio, scope, mode, targets, target, openvino)
                app.processEvents()
    print(f"All combinations passed in {perf_counter() - started:.1f} s")


if __name__ == "__main__":
    main()
