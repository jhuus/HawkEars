"""Model family selection, regional resources, and score combination."""

import csv
from hashlib import file_digest
import json
import math
from pathlib import Path

import numpy as np
from scipy.special import expit, logit

from britekit.core.exceptions import InferenceError

from hawkears.core.package_regions import (
    default_package_region,
    ensemble_weights_resource,
    package_resources,
    regional_catalog_rows,
)

BIRDNET_OVERLAP_POOLING = "logit"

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
        rows = regional_catalog_rows(list(csv.DictReader(stream)))
    return [(row["Name"], row["Code"], row["AltName"], row["AltCode"]) for row in rows]


def regional_birdcode_mapping(cfg):
    path = _local_or_packaged(
        cfg.hawkears.birdcode_mapping_file, "birdcode-mapping.json"
    )
    return json.loads(path.read_bytes())


def load_birdcode(cfg, class_codes, *, device=None, mapping=None, full_head=False):
    from britekit import BirdCodePredictor, util

    checkpoint = Path(cfg.hawkears.birdcode_checkpoint)
    if not all(
        (checkpoint / path).is_file()
        for path in ("config.json", "checkpoint/best_model.pt", "checkpoint/labels.txt")
    ):
        raise InferenceError(
            f"BirdCODE checkpoint is incomplete or missing: {checkpoint}"
        )
    if mapping is None:
        mapping = regional_birdcode_mapping(cfg)
    if mapping["format_version"] != 1:
        raise InferenceError("Unsupported BirdCODE mapping format")
    return (
        BirdCodePredictor(
            checkpoint,
            class_codes,
            mapping["classes"],
            device=device or util.get_device(),
            batch_size=cfg.hawkears.birdcode_batch_size,
            frame_rate=cfg.train.sed_fps,
            output_labels=(
                None
                if full_head
                else sorted(
                    {
                        label
                        for entry in mapping["classes"].values()
                        if entry["enabled"]
                        for label in entry["labels"]
                    }
                )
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
            matches = entry["labels"]
            method = entry.get("aggregation", "direct")
            if not (
                (method == "direct" and len(matches) == 1)
                or (method == "maximum" and len(matches) > 1)
            ):
                raise ValueError(f"Invalid BirdNET aggregation for {code}")
            sources = []
            for match in matches:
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
                sources.append(index)
            indices[code] = sources[0] if method == "direct" else sources
    return len(labels), indices


def regional_birdnet_mapping(cfg):
    path = _local_or_packaged(cfg.hawkears.birdnet_mapping_file, "birdnet-mapping.json")
    return json.loads(path.read_bytes())


def prepare_birdnet(cfg, mapping=None):
    if mapping is None:
        mapping = regional_birdnet_mapping(cfg)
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


def load_birdnet(cfg, class_codes, snapshot, *, device=None):
    from britekit import BirdNetPredictor, util

    checkpoint, mapping, count, indices = snapshot
    return (
        BirdNetPredictor(
            checkpoint,
            class_codes,
            indices,
            label_count=count,
            device=device or util.get_device(),
            batch_size=cfg.hawkears.birdnet_batch_size,
            frame_rate=cfg.train.sed_fps,
            overlap_seconds=cfg.hawkears.birdnet_overlap_seconds,
            overlap_pooling=BIRDNET_OVERLAP_POOLING,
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
    if (
        family == "hawkears"
        and values[:2] != (1.0, 0.0)
        and (cfg.infer.scaling_coefficient != 1.0 or cfg.infer.scaling_intercept != 0.0)
    ):
        raise ValueError(
            "HawkEars ensemble Platt scaling requires identity per-checkpoint scaling."
        )
    return values


def scale_scores(scores, parameters):
    slope, intercept, epsilon = parameters
    if (slope, intercept) == (1.0, 0.0):
        return scores
    logits = logit(np.clip(scores.astype(np.float64), epsilon, 1 - epsilon))
    return expit(slope * logits + intercept).astype(scores.dtype)


def load_weight_overrides(cfg, families, *, scope="canada"):
    """Read the regional weights once for a multi-family run."""
    if len(families) == 1:
        return {}
    region = default_package_region()
    path = Path(cfg.hawkears.ensemble_weights_file)
    if scope == "global" and path.parts[-2:] == ("data", "ensemble-weights.json"):
        from hawkears.core.global_scope import resource

        path = resource("ensemble-weights.json")
    elif not path.is_file() and path.parts[-2:] == ("data", "ensemble-weights.json"):
        path = ensemble_weights_resource(region)
    try:
        data = json.loads(path.read_bytes())
    except (OSError, ValueError) as exc:
        raise ValueError(f"Unable to load ensemble weights from {path}: {exc}") from exc
    if not isinstance(data, dict) or data.get("format_version") != 1:
        raise ValueError(f"Unsupported ensemble weights format in {path}")
    if data.get("region", scope) != scope:
        raise ValueError(f"Ensemble weights region mismatch in {path}")
    weights = data.get("weights")
    if not isinstance(weights, dict):
        raise ValueError(f"Expected a weights object in {path}")
    for code, entries in weights.items():
        if not code.strip() or not isinstance(entries, dict):
            raise ValueError(f"Invalid ensemble weights for {code!r} in {path}")
        for family, weight in entries.items():
            if family not in _FAMILY_ALIASES.values():
                raise ValueError(f"Unknown model family {family!r} in {path}")
            if (
                type(weight) not in (float, int)
                or not 0 <= weight <= np.finfo(np.float32).max
            ):
                raise ValueError(f"Invalid weight for {code}/{family} in {path}")
    return weights


def ensemble_metadata(families, codes, weights_by_code):
    overrides = {}
    if len(families) > 1:
        for code in codes:
            selected = {
                family: weight
                for family, weight in weights_by_code.get(code, {}).items()
                if family in families
            }
            if selected:
                overrides[code] = selected
    return {
        "ensemble_method": "species_weighted_mean_probability",
        "weight_overrides": overrides,
    }


def family_weights(families, codes, weights_by_code):
    if len(families) == 1:
        return None
    return [
        np.array(
            [weights_by_code.get(code, {}).get(family, 1) for code in codes],
            dtype=np.float32,
        )
        for family in families
    ]


def supported_codes(
    families,
    codes,
    overrides,
    *,
    hawkears_codes=(),
    birdcode_mapping=None,
    birdnet_codes=(),
    global_catalog=None,
) -> set[str]:
    """Return requested classes with at least one mapped, positive-weight vote."""
    codes = sorted(codes)
    weights = family_weights(families, codes, overrides)
    supported: set[str] = set()
    for i, family in enumerate(families):
        if family == "birdnet":
            covered = birdnet_codes
        elif family == "birdcode":
            entries = birdcode_mapping["classes"]
            covered = {code for code in codes if entries.get(code, {}).get("enabled")}
        elif global_catalog is not None:
            projection = global_catalog.projection(hawkears_codes)
            covered = {
                code
                for code in codes
                if code in global_catalog.indices
                and projection.coverage[global_catalog.indices[code]]
            }
        else:
            covered = set(hawkears_codes)
        supported.update(
            code
            for j, code in enumerate(codes)
            if code in covered and (weights is None or weights[i][j] > 0)
        )
    return supported


def combine_scores(maps, *, weights=None, first_frame=0):
    """Average calibrated scores using the available positive weights on each frame."""
    scores = np.zeros_like(maps[0][0])
    counts = np.zeros_like(scores)
    for (values, frame_coverage, class_coverage), weight in zip(
        maps, weights if weights is not None else [1] * len(maps), strict=True
    ):
        if (
            values.shape != scores.shape
            or frame_coverage.shape != (scores.shape[0],)
            or class_coverage.shape != (scores.shape[1],)
        ):
            raise InferenceError("Model family frame maps do not share a grid")
        present = frame_coverage[:, None] & class_coverage
        present &= np.asarray(weight) > 0
        present[:first_frame] = False
        np.add(scores, values * weight, out=scores, where=present)
        np.add(counts, weight, out=counts, where=present)
    available = counts > 0
    np.divide(scores, counts, out=scores, where=available)
    return scores, available
