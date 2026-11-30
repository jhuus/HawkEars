#!/usr/bin/env python3
"""Fit ensemble Platt scaling from hawkears analyze --rtype frames exports."""

import argparse
from hashlib import file_digest, sha256
import json
from pathlib import Path

import numpy as np
from scipy.special import logit
import yaml

from calibrate_birdcode import (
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
    parser.add_argument("--frames", type=Path, required=True)
    parser.add_argument("--checkpoints", type=Path, required=True)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--reference-fit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output path")

    manifest = yaml.safe_load((args.frames / "manifest.yaml").read_bytes())
    infer = manifest["inference"]
    if (infer["scaling_coefficient"], infer["scaling_intercept"]) != (1, 0):
        parser.error("Expected a run with identity per-checkpoint scaling")
    checkpoints = sorted(args.checkpoints.glob("*.ckpt"))
    if len(checkpoints) != infer["max_models"] or any(
        f"model {i}" not in manifest for i in range(1, len(checkpoints) + 1)
    ):
        parser.error("Expected scores from the full checkpoint directory")
    reference_bytes = args.reference_fit.read_bytes()
    reference = json.loads(reference_bytes)
    annotation_hash = sha256(args.annotations.read_bytes()).hexdigest()
    policy = reference["target_policy"]
    if (
        reference["annotations_sha256"] != annotation_hash
        or reference["frame_rate"] != FRAME_RATE
        or policy["boundary_guard_seconds"] != BOUNDARY_GUARD
        or policy["max_positive_span_seconds"] != MAX_POSITIVE_SPAN
    ):
        parser.error("The reference fit uses a different dataset or target policy")
    group_to_fold = {
        group: fold
        for fold, info in enumerate(reference["validation"]["folds"])
        for group in info["groups"]
    }

    annotations, _ = read_annotations(args.annotations)
    codes = [entry["code"] for entry in manifest["classes"]]
    columns = {code: i for i, code in enumerate(codes)}
    scores, targets, folds = [], [], []
    seen_recordings, seen_classes = set(), set()
    for recording, intervals_by_class in sorted(annotations.items()):
        path = args.frames / f"{recording}_frames.npz"
        with np.load(path, allow_pickle=False) as frame:
            if (
                frame["frame_rate"].item() != FRAME_RATE
                or frame["class_codes"].tolist() != codes
            ):
                raise ValueError(f"Frame rate or class order disagrees: {path}")
            values = frame["scores"]
            coverage = frame["frame_coverage"]
        if coverage.shape != (len(values),) or coverage.dtype != bool:
            raise ValueError(f"Invalid frame coverage: {path}")
        midpoints = (np.arange(len(values)) + 0.5) / FRAME_RATE
        for code, intervals in intervals_by_class.items():
            truth, usable = make_targets(midpoints, intervals)
            usable &= coverage
            if not truth[usable].any():
                continue
            fold = group_to_fold[recording_group(recording)]
            scores.append(values[usable, columns[code]])
            targets.append(truth[usable])
            folds.append(np.full(usable.sum(), fold))
            seen_classes.add(code)
            seen_recordings.add(recording)

    probabilities = np.concatenate(scores).astype(np.float64)
    if (
        not np.isfinite(probabilities).all()
        or ((probabilities < 0) | (probabilities > 1)).any()
    ):
        raise ValueError("Expected finite probabilities between zero and one")
    logits = logit(np.clip(probabilities, EPSILON, 1 - EPSILON))
    truth = np.concatenate(targets)
    fold_indexes = np.concatenate(folds)
    held_logits = np.empty_like(logits)
    fold_results = []
    for i, ref_fold in enumerate(reference["validation"]["folds"]):
        held = fold_indexes == i
        slope, intercept = fit(logits[~held], truth[~held])
        held_logits[held] = slope * logits[held] + intercept
        fold_results.append(
            {
                "groups": ref_fold["groups"],
                "slope": float(slope),
                "intercept": float(intercept),
                "examples": int(held.sum()),
                "raw": metrics(logits[held], truth[held]),
                "calibrated": metrics(held_logits[held], truth[held]),
            }
        )
    slope, intercept = fit(logits, truth)
    models = []
    for model in checkpoints:
        with model.open("rb") as stream:
            models.append(
                {
                    "name": model.name,
                    "sha256": file_digest(stream, "sha256").hexdigest(),
                }
            )
    artifact = {
        "schema_version": 1,
        "method": "global_logit_platt",
        "status": "provisional",
        "model_family": "HawkEars",
        "scores": "overlapping ensemble probabilities before heuristics and filtering",
        "slope": float(slope),
        "intercept": float(intercept),
        "epsilon": EPSILON,
        "frame_rate": FRAME_RATE,
        "checkpoints": models,
        "audio": manifest["audio"],
        "inference": infer,
        "dataset": reference["dataset"],
        "annotations_sha256": annotation_hash,
        "reference_fit_sha256": sha256(reference_bytes).hexdigest(),
        "target_policy": policy,
        "validation": {
            "examples": len(truth),
            "positives": int(truth.sum()),
            "recordings": len(seen_recordings),
            "classes": sorted(seen_classes),
            "raw": metrics(logits, truth),
            "out_of_fold": metrics(held_logits, truth),
            "folds": fold_results,
        },
    }
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(artifact, stream, indent=2)
        stream.write("\n")
    print(f"Saved calibration to {args.output}")


if __name__ == "__main__":
    main()
