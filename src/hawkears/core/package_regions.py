"""Model and resource declarations for HawkEars installation packages."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from importlib.resources import files as package_files
from importlib.resources.abc import Traversable
from pathlib import Path
from types import MappingProxyType
from typing import Mapping


@dataclass(frozen=True)
class ModelBundle:
    """One downloadable model bundle belonging to a package region."""

    name: str
    default_directory: Path
    config_section: str
    config_key: str | None
    version: str
    url: str
    sha256: str
    required_files: tuple[str, ...] = ()


@dataclass(frozen=True)
class PackageRegion:
    """Packaged resources and model bundles for one supported region."""

    name: str
    resource_package: str
    bundles: tuple[ModelBundle, ...]
    birdcode_bundle: ModelBundle | None = None
    birdnet_bundle: ModelBundle | None = None


SONGS_ONLY_DIRECTORY = Path("data/ckpt-songs-only")
SONGS_ONLY_FILES = (
    "songs-only.ckpt",
    "songs-only.onnx",
    "songs-only.mlpackage/Manifest.json",
    "songs-only.mlpackage/Data/com.apple.CoreML/model.mlmodel",
    "songs-only.mlpackage/Data/com.apple.CoreML/weights/weight.bin",
)


BIRDCODE_BUNDLE_FILES = (
    "config.json",
    "convnext-config.json",
    "provenance.json",
    "scopes.json",
    "checkpoint/best_model.pt",
    "checkpoint/labels.txt",
    "licenses/THIRD-PARTY-NOTICES.md",
    "licenses/BirdCODE-MIT.txt",
    "licenses/ConvNeXt-Apache-2.0.txt",
)


BIRDNET_RECORD = "https://zenodo.org/records/20703646"
BIRDNET_CHECKPOINT = "BirdNET+_V3.0-preview3.1_Global_11K_FP32.pt"
BIRDNET_LABELS = "BirdNET+_V3.0-preview3.1_Global_11K_Labels.csv"
BIRDNET_TERMS = "TERMS_OF_USE.txt"
BIRDNET_TERMS_SHA256 = (
    "91b474bddbfdbd7cb2f5d85fd4511eee8af151d899c8450cd0b22000c425bd8f"
)


DEFAULT_PACKAGE_REGION = "canada"

PACKAGE_REGIONS: Mapping[str, PackageRegion] = MappingProxyType(
    {
        "canada": PackageRegion(
            name="canada",
            resource_package="hawkears.install.canada",
            bundles=(
                ModelBundle(
                    name="main",
                    default_directory=Path("data/ckpt"),
                    config_section="misc",
                    config_key="ckpt_folder",
                    version="2.4.0",
                    url="https://github.com/jhuus/HawkEars/releases/download/2.4.0-main-models/main-models-2.4.0.zip",
                    sha256="61ecf369df4f7c7d4fb8476c9b8aeac0b164754732328a3d1d6abf4f7ee442fd",
                ),
                ModelBundle(
                    name="low_band",
                    default_directory=Path("data/ckpt-low-band"),
                    config_section="hawkears",
                    config_key="low_band_ckpt_folder",
                    version="2.4.0",
                    url="https://github.com/jhuus/HawkEars/releases/download/2.4.0-low-band/low-band-models-2.4.0.zip",
                    sha256="98b01f96b62d20055b01608c75c2bd731d92d8ebe929ebd74b569339fc16e21c",
                ),
                ModelBundle(
                    name="songs_only",
                    default_directory=SONGS_ONLY_DIRECTORY,
                    config_section="hawkears",
                    config_key=None,
                    version="2.4.0",
                    url="https://github.com/jhuus/HawkEars/releases/download/2.4.0-songs-only/ckpt-songs-only.zip",
                    sha256="c924de7fe4ef9a84ab9931e4fe090b8d421e7cd0ebd3c18cc94328e95734850d",
                    required_files=SONGS_ONLY_FILES,
                ),
            ),
            birdcode_bundle=ModelBundle(
                name="birdcode",
                default_directory=Path("data/ckpt-birdcode"),
                config_section="hawkears",
                config_key="birdcode_checkpoint",
                version="1.0.0",
                url="https://github.com/jhuus/HawkEars/releases/download/birdcode-1.0.0/birdcode-both-scopes-v1.zip",
                sha256="815cf37c3442897537440d5a0cbd40f6219ddce8f8a4d592196839ea9b385c97",
                required_files=BIRDCODE_BUNDLE_FILES,
            ),
            birdnet_bundle=ModelBundle(
                name="birdnet",
                default_directory=Path("data/ckpt-birdnet"),
                config_section="hawkears",
                config_key="birdnet_checkpoint",
                version="3.1",
                url=BIRDNET_RECORD,
                sha256="c7d3b1506a579a50c306a8cfd620b6a122d074d4d52169d88de242fa8390b825",
                required_files=(BIRDNET_CHECKPOINT, BIRDNET_LABELS, BIRDNET_TERMS),
            ),
        )
    }
)


def default_package_region() -> PackageRegion:
    """Return the package region used by the current public API."""
    return PACKAGE_REGIONS[DEFAULT_PACKAGE_REGION]


def package_resources(package_region: PackageRegion) -> Traversable:
    """Return a region's resources, with an editable-source fallback."""
    try:
        return package_files(package_region.resource_package)
    except ModuleNotFoundError:
        source_directory = (
            Path(__file__).resolve().parents[3] / "install" / package_region.name
        )
        if source_directory.is_dir():
            return source_directory
        raise


def ensemble_weights_resource(region: PackageRegion) -> Traversable:
    """The wheel bundles the source region's weights alongside its mappings."""
    packaged = package_resources(region).joinpath("data", "ensemble-weights.json")
    if packaged.is_file():
        return packaged
    return (
        Path(__file__).resolve().parents[3]
        / "region-data"
        / region.name
        / packaged.name
    )


def regional_catalog_rows(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    """Use current model identities for a legacy Canadian catalog."""
    data = package_resources(default_package_region()).joinpath("data")
    # Early 2.4 catalogs left mammal alternate codes blank. Fill only
    # missing values for known Canadian codes, preserving local edits.
    if any(not row["AltCode"] for row in rows):
        with data.joinpath("classes.csv").open("r", encoding="utf-8-sig") as stream:
            alternates = {row["Code"]: row["AltCode"] for row in csv.DictReader(stream)}
        rows = [
            (
                {**row, "AltCode": alternates[row["Code"]]}
                if not row["AltCode"] and row["Code"] in alternates
                else row
            )
            for row in rows
        ]
    codes = {row["Code"].strip() for row in rows}
    legacy = {"Canine", "Squirrel"} <= codes
    resource = data.joinpath(
        "classes.csv" if legacy else "birdcode-class-additions.csv"
    )
    if not resource.is_file():
        return rows
    with resource.open("r", encoding="utf-8-sig") as stream:
        packaged = list(csv.DictReader(stream))
    if legacy:
        # A changed model code can still identify the same eBird species.
        by_ebird = {row["AltCode"]: row for row in packaged if row["AltCode"]}
        current = {row["Code"] for row in packaged}
        rows = [
            by_ebird.get(row["AltCode"], row) if row["Code"] not in current else row
            for row in rows
        ]
        codes = {row["Code"] for row in rows}
    return rows + [row for row in packaged if row["Code"] not in codes]
