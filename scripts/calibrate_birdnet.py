#!/usr/bin/env python3
"""Fit one global Platt transform on BirdNET Preview 3.1 frame maps."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.special import logit
from sklearn.model_selection import GroupKFold

from britekit import BirdNetPredictor
from hawkears.core.config import HawkEarsConfig
from hawkears.core.model_modes import BIRDNET_OVERLAP_POOLING, validate_birdnet_snapshot
from calibrate_birdcode import (
    AUDIO_SUFFIXES,
    BOUNDARY_GUARD,
    EPSILON,
    FRAME_RATE,
    MAX_POSITIVE_SPAN,
    fit,
    make_targets,
    metrics,
    read_annotations,
    recording_group,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in (
        "checkpoint",
        "labels",
        "mapping",
        "recordings",
        "annotations",
        "output",
    ):
        parser.add_argument(f"--{option}", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument(
        "--overlap-seconds", type=float, default=HawkEarsConfig.birdnet_overlap_seconds
    )
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output path")

    mapping_bytes = args.mapping.read_bytes()
    mapping = json.loads(mapping_bytes)
    label_count, indices = validate_birdnet_snapshot(
        args.checkpoint, args.labels, mapping
    )
    annotations, blank_rows = read_annotations(args.annotations)
    codes = sorted({code for labels in annotations.values() for code in labels})
    if unknown := set(codes) - mapping["classes"].keys():
        parser.error(f"Unknown annotation codes: {', '.join(sorted(unknown))}")
    excluded = set(codes) - indices.keys()
    codes = [code for code in codes if code in indices]
    recordings = {}
    for path in args.recordings.iterdir():
        if path.suffix.lower() in AUDIO_SUFFIXES and path.stem in annotations:
            if path.stem in recordings:
                parser.error(f"Duplicate audio for {path.stem}")
            recordings[path.stem] = path
    if missing := annotations.keys() - recordings.keys():
        parser.error(f"Could not find audio for {', '.join(sorted(missing))}")

    predictor = BirdNetPredictor(
        args.checkpoint,
        codes,
        indices,
        label_count=label_count,
        device=args.device,
        batch_size=args.batch_size,
        frame_rate=FRAME_RATE,
        overlap_seconds=args.overlap_seconds,
        overlap_pooling=BIRDNET_OVERLAP_POOLING,
    )
    columns = {code: i for i, code in enumerate(codes)}
    scores, targets, groups = [], [], []
    included_recordings, included_codes = set(), set()
    for index, (name, path) in enumerate(sorted(recordings.items()), 1):
        result = predictor.get_frame_map(path)
        midpoints = (np.arange(len(result.scores)) + 0.5) / FRAME_RATE
        group = recording_group(name)
        for code, intervals in annotations[name].items():
            if code in excluded:
                continue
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

    if not scores:
        raise ValueError("No usable BirdNET calibration targets")
    probabilities = np.concatenate(scores).astype(np.float64)
    if (
        not np.isfinite(probabilities).all()
        or ((probabilities < 0) | (probabilities > 1)).any()
    ):
        raise ValueError("Expected finite probabilities between zero and one")
    logits = logit(np.clip(probabilities, EPSILON, 1 - EPSILON))
    truth = np.concatenate(targets)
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
        "model_family": "BirdNET",
        "slope": float(slope),
        "intercept": float(intercept),
        "epsilon": EPSILON,
        "frame_rate": FRAME_RATE,
        "segment_seconds": 3.0,
        "overlap_seconds": predictor.overlap_seconds,
        "temporal_pooling": f"duration_weighted_{BIRDNET_OVERLAP_POOLING}_mean_of_covering_segments",
        "region": mapping["region"],
        "checkpoint": mapping["birdnet"],
        "mapping_sha256": sha256(mapping_bytes).hexdigest(),
        "dataset": args.recordings.name,
        "annotations_sha256": sha256(args.annotations.read_bytes()).hexdigest(),
        "target_policy": {
            "scope": "annotated supported classes within each recording with usable positives",
            "target": "frame midpoint inside a retained annotation",
            "boundary_guard_seconds": BOUNDARY_GUARD,
            "max_positive_span_seconds": MAX_POSITIVE_SPAN,
            "outside_annotations": "presumed negative for included recording and class pairs",
            "blank_rows_excluded": blank_rows,
            "unavailable_annotation_codes": sorted(excluded),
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
