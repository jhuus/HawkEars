#!/usr/bin/env python3
"""Fit one global Platt transform on mapped, uncalibrated BirdCODE 4 Hz scores."""

import argparse
from collections import defaultdict
import csv
from hashlib import sha256
import json
from pathlib import Path
import re

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.model_selection import GroupKFold

from britekit import BirdCodePredictor


FRAME_RATE = 4
EPSILON = 1e-7
BOUNDARY_GUARD = 0.125
MAX_POSITIVE_SPAN = 15.0
AUDIO_SUFFIXES = {".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac", ".wma"}


def read_annotations(path):
    annotations = defaultdict(lambda: defaultdict(list))
    blank_rows = 0
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            code = row["class"].strip()
            if not code:
                blank_rows += 1
                continue
            start, end = float(row["start_time"]), float(row["end_time"])
            if not np.isfinite([start, end]).all() or not 0 <= start < end:
                raise ValueError(f"Invalid annotation: {row}")
            annotations[row["recording"]][code].append((start, end))
    return annotations, blank_rows


def recording_group(stem):
    """Recognize shared sources in CombinedTestBig recording names."""
    site = re.search(r"(?:2MA\d+|EBCAM\d+|HNCAM\d+|HNCSW\d+|Site_\d+)", stem)
    if site:
        return site[0]
    source = re.match(r"(Recording_\d+|[A-Z]*\d+)(?:[A-Z]?$|[-_])", stem)
    return source[1] if source else stem


def make_targets(midpoints, intervals):
    """Return boolean targets and which targets can be used for calibration."""
    positive = np.zeros(len(midpoints), dtype=bool)
    uncertain = positive.copy()
    for start, end in intervals:
        if end - start <= MAX_POSITIVE_SPAN:
            positive |= (midpoints >= start + BOUNDARY_GUARD) & (
                midpoints < end - BOUNDARY_GUARD
            )
        uncertain |= (midpoints >= start - BOUNDARY_GUARD) & (
            midpoints < end + BOUNDARY_GUARD
        )
    return positive, positive | ~uncertain


def fit(logits, truth):
    if not truth.any() or truth.all():
        raise ValueError("Calibration requires both positive and negative examples")

    def loss(coefficients):
        z = coefficients[0] * logits + coefficients[1]
        residual = expit(z) - truth
        return (
            np.mean(np.logaddexp(0, z) - truth * z),
            np.array([np.mean(residual * logits), residual.mean()]),
        )

    result = minimize(
        loss,
        [1.0, 0.0],
        jac=True,
        method="L-BFGS-B",
        bounds=[(1e-6, None), (None, None)],
        options={"ftol": 1e-12},
    )
    if not result.success or not np.isfinite(result.x).all():
        raise RuntimeError(f"Platt fit failed: {result.message}")
    return result.x


def metrics(logits, truth):
    probabilities = expit(logits)
    return {
        "log_loss": float(np.mean(np.logaddexp(0, logits) - truth * logits)),
        "brier_score": float(np.mean((probabilities - truth) ** 2)),
        "mean_probability": float(probabilities.mean()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--mapping", type=Path, required=True)
    parser.add_argument("--recordings", type=Path, required=True)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=1)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output path")

    mapping_bytes = args.mapping.read_bytes()
    mapping = json.loads(mapping_bytes)
    checkpoint = json.loads((args.checkpoint / "provenance.json").read_bytes())
    if checkpoint["mapping_sha256"] != sha256(mapping_bytes).hexdigest():
        parser.error("Checkpoint and mapping provenance disagree")
    annotations, blank_rows = read_annotations(args.annotations)
    recordings = {}
    for path in args.recordings.iterdir():
        if path.suffix.lower() in AUDIO_SUFFIXES and path.stem in annotations:
            if path.stem in recordings:
                parser.error(f"Duplicate audio for {path.stem}")
            recordings[path.stem] = path
    if missing := annotations.keys() - recordings.keys():
        parser.error(f"Could not find audio for {', '.join(sorted(missing))}")
    class_codes = sorted({code for labels in annotations.values() for code in labels})
    for code in class_codes:
        if not mapping["classes"].get(code, {}).get("enabled", False):
            parser.error(f"Annotation class {code} is unavailable in BirdCODE")

    predictor = BirdCodePredictor(
        args.checkpoint,
        class_codes,
        mapping["classes"],
        device=args.device,
        batch_size=args.batch_size,
        frame_rate=FRAME_RATE,
    )
    columns = {code: i for i, code in enumerate(class_codes)}
    scores, targets, groups = [], [], []
    included_recordings, included_codes = set(), set()
    for index, (name, path) in enumerate(sorted(recordings.items()), 1):
        result = predictor.get_frame_map(path)
        midpoints = (np.arange(len(result.scores)) + 0.5) / FRAME_RATE
        group = recording_group(name)
        for code, intervals in annotations[name].items():
            truth, usable = make_targets(midpoints, intervals)
            usable &= result.frame_coverage
            if not truth[usable].any():
                continue
            values = result.scores[usable, columns[code]]
            scores.append(values)
            targets.append(truth[usable])
            groups.extend([group] * len(values))
            included_recordings.add(name)
            included_codes.add(code)
        if index % 10 == 0 or index == len(recordings):
            print(f"Scored {index}/{len(recordings)} recordings", flush=True)

    truth = np.concatenate(targets)
    logits = logit(
        np.clip(np.concatenate(scores).astype(np.float64), EPSILON, 1 - EPSILON)
    )
    held_logits = np.empty_like(logits)
    folds = []
    groups = np.asarray(groups)
    for train, held in GroupKFold(n_splits=5).split(logits, truth, groups):
        slope, intercept = fit(logits[train], truth[train])
        held_logits[held] = slope * logits[held] + intercept
        folds.append(
            {
                "groups": sorted(set(groups[held])),
                "slope": float(slope),
                "intercept": float(intercept),
                "examples": len(held),
                "positives": int(truth[held].sum()),
                "raw": metrics(logits[held], truth[held]),
                "calibrated": metrics(held_logits[held], truth[held]),
            }
        )

    slope, intercept = fit(logits, truth)
    artifact = {
        "schema_version": 1,
        "method": "global_logit_platt",
        "status": "provisional",
        "slope": float(slope),
        "intercept": float(intercept),
        "epsilon": EPSILON,
        "frame_rate": FRAME_RATE,
        "temporal_pooling": "duration_weighted_mean_then_class_aggregation",
        "region": mapping["region"],
        "checkpoint": checkpoint,
        "dataset": args.recordings.name,
        "annotations_sha256": sha256(args.annotations.read_bytes()).hexdigest(),
        "target_policy": {
            "scope": "annotated species within each recording with usable positives",
            "target": "frame midpoint inside a retained annotation",
            "boundary_guard_seconds": BOUNDARY_GUARD,
            "max_positive_span_seconds": MAX_POSITIVE_SPAN,
            "outside_annotations": "presumed negative for included recording and class pairs",
            "blank_rows_excluded": blank_rows,
        },
        "validation": {
            "examples": len(truth),
            "positives": int(truth.sum()),
            "recordings": len(included_recordings),
            "classes": sorted(included_codes),
            "raw": metrics(logits, truth),
            "out_of_fold": metrics(held_logits, truth),
            "folds": folds,
        },
    }
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(artifact, stream, indent=2)
        stream.write("\n")
    print(f"Saved calibration to {args.output}")


if __name__ == "__main__":
    main()
