"""Model family selection, regional resources, and score combination."""

import csv
from hashlib import file_digest
import json
import math
from pathlib import Path

import numpy as np
from scipy.special import expit, logit

from britekit.core.exceptions import InferenceError

from hawkears.core.package_regions import default_package_region, package_resources

_FAMILY_ALIASES = {"he": "hawkears", "bc": "birdcode", "bn": "birdnet"}


def parse_model_mode(value):
    parts = value.strip().lower().split("+")
    if parts == ["combined"]:
        return ("hawkears", "birdcode")
    families = [_FAMILY_ALIASES.get(part, part) for part in parts]
    allowed = tuple(_FAMILY_ALIASES.values())
    if len(set(families)) != len(families) or set(families) - set(allowed):
        raise ValueError(
            f"Invalid model mode: {value}. Use hawkears (he), birdcode (bc), "
            "or birdnet (bn), joined with +."
        )
    return tuple(family for family in allowed if family in families)


def _region_data():
    return package_resources(default_package_region()).joinpath("data")


def _local_or_packaged(path, default_filename):
    path = Path(path)
    if path.is_file():
        return path
    if path.name == default_filename and path.parent.name == "data":
        resource = _region_data().joinpath(default_filename)
        if resource.is_file():
            return resource
    raise InferenceError(f"Could not find {path}")


def regional_class_rows(cfg):
    catalog = _local_or_packaged(cfg.hawkears.class_catalog, "classes.csv")
    with catalog.open("r", encoding="utf-8-sig") as stream:
        rows = {row["Code"]: row for row in csv.DictReader(stream)}
    additions = _region_data().joinpath("birdcode-class-additions.csv")
    if additions.is_file():
        with additions.open("r", encoding="utf-8-sig") as stream:
            for row in csv.DictReader(stream):
                rows.setdefault(row["Code"], row)
    return [
        (row["Name"], code, row["AltName"], row["AltCode"])
        for code, row in rows.items()
    ]


def load_birdcode(cfg, class_codes):
    from britekit import BirdCodePredictor, util

    checkpoint = Path(cfg.hawkears.birdcode_checkpoint)
    if not all(
        (checkpoint / path).is_file()
        for path in ("config.json", "checkpoint/best_model.pt", "checkpoint/labels.txt")
    ):
        raise InferenceError(
            f"BirdCODE checkpoint is incomplete or missing: {checkpoint}"
        )
    path = _local_or_packaged(
        cfg.hawkears.birdcode_mapping_file, "birdcode-mapping.json"
    )
    mapping = json.loads(path.read_bytes())
    if mapping["format_version"] != 1:
        raise InferenceError("Unsupported BirdCODE mapping format")
    return (
        BirdCodePredictor(
            checkpoint,
            class_codes,
            mapping["classes"],
            device=util.get_device(),
            batch_size=cfg.hawkears.birdcode_batch_size,
            frame_rate=cfg.train.sed_fps,
            output_labels=sorted(
                {
                    label
                    for entry in mapping["classes"].values()
                    if entry["enabled"]
                    for label in entry["labels"]
                }
            ),
        ),
        mapping,
    )


def validate_birdnet_snapshot(checkpoint, labels_path, mapping):
    source = mapping["birdnet"]
    for path, key in (
        (checkpoint, "checkpoint_sha256"),
        (labels_path, "labels_sha256"),
    ):
        with path.open("rb") as stream:
            if file_digest(stream, "sha256").hexdigest() != source[key]:
                raise ValueError(
                    f"Artifact does not match the regional mapping: {path}"
                )
    with labels_path.open(encoding="utf-8-sig", newline="") as stream:
        labels = list(csv.DictReader(stream, delimiter=";"))

    indices = {}
    for code, entry in mapping["classes"].items():
        if entry["enabled"]:
            (match,) = entry["labels"]
            index = match["index"]
            if not 0 <= index < len(labels):
                raise ValueError(f"BirdNET index {index} out of range for {code}")
            label = labels[index]
            if (
                int(label["idx"]) != index
                or int(label["id"]) != match["id"]
                or label["sci_name"] != match["scientific_name"]
            ):
                raise ValueError(
                    f"BirdNET label file disagrees with mapping for {code}"
                )
            indices[code] = index
    return len(labels), indices


def prepare_birdnet(cfg):
    path = _local_or_packaged(cfg.hawkears.birdnet_mapping_file, "birdnet-mapping.json")
    mapping = json.loads(path.read_bytes())
    if mapping["format_version"] != 1:
        raise InferenceError("Unsupported BirdNET mapping format")
    directory = Path(cfg.hawkears.birdnet_checkpoint)
    checkpoint = directory / mapping["birdnet"]["checkpoint"]
    labels_path = directory / mapping["birdnet"]["labels_file"]
    try:
        count, indices = validate_birdnet_snapshot(checkpoint, labels_path, mapping)
    except OSError as exc:
        raise InferenceError(
            f"Could not read BirdNET checkpoint or labels: {exc}"
        ) from exc
    return checkpoint, mapping, count, indices


def load_birdnet(cfg, class_codes, snapshot):
    from britekit import BirdNetPredictor, util

    checkpoint, mapping, count, indices = snapshot
    return (
        BirdNetPredictor(
            checkpoint,
            class_codes,
            indices,
            label_count=count,
            device=util.get_device(),
            batch_size=cfg.hawkears.birdnet_batch_size,
            frame_rate=cfg.train.sed_fps,
            overlap_seconds=cfg.hawkears.birdnet_overlap_seconds,
        ),
        mapping,
    )


def calibration(cfg, family):
    values = tuple(
        getattr(cfg.hawkears, f"{family}_platt_{key}")
        for key in ("slope", "intercept", "epsilon")
    )
    slope, _, epsilon = values
    if not all(map(math.isfinite, values)) or slope <= 0 or not 0 < epsilon < 0.5:
        raise ValueError(f"Invalid {family} Platt scaling parameters")
    return values


def scale_scores(scores, parameters):
    slope, intercept, epsilon = parameters
    if (slope, intercept) == (1.0, 0.0):
        return scores
    logits = logit(np.clip(scores.astype(np.float64), epsilon, 1 - epsilon))
    return expit(slope * logits + intercept).astype(scores.dtype)


def combine_scores(maps, *, first_frame=0):
    """Average enabled scores with one vote per available model family."""
    scores = np.zeros_like(maps[0][0])
    counts = np.zeros(scores.shape, dtype=np.uint8)
    for values, frame_coverage, class_coverage in maps:
        if (
            values.shape != scores.shape
            or frame_coverage.shape != (scores.shape[0],)
            or class_coverage.shape != (scores.shape[1],)
        ):
            raise InferenceError("Model family frame maps do not share a grid")
        present = frame_coverage[:, None] & class_coverage
        present[:first_frame] = False
        np.add(scores, values, out=scores, where=present)
        counts += present
    available = counts > 0
    np.divide(scores, counts, out=scores, where=available)
    return scores, available
