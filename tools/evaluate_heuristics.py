"""Replay Canadian --rtype frames against recording,class,start_time,end_time CSV.

One row per annotated interval, or an empty class for an explicit negative.
Only recordings in the CSV are scored. Report matched intervals and species
minutes before label merging. Unmarked minutes can include background birds.
Use the same data root and model mode as the frame export. This tool isolates
acoustic adjustments and community checks from low-band and location filtering.
"""

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from copy import deepcopy
from pathlib import Path

import numpy as np

from hawkears.core.class_manager import ClassManager
from hawkears.core.config_loader import get_config
from hawkears.heuristics.canada.main import CanadaHeuristicsManager


def measure(scores, intervals, fps, threshold, selected):
    step = round(fps * 60)
    positive = (
        np.maximum.reduceat(scores, np.arange(0, len(scores), step), axis=0)
        >= threshold
    )
    truth = np.zeros_like(positive)
    matched = 0
    for index, start, end in intervals:
        left = max(0, math.floor(start * fps))
        right = min(len(scores), math.ceil(end * fps))
        if right <= left:
            raise ValueError(f"Invalid interval {start}–{end}")
        truth[left // step : (right - 1) // step + 1, index] = True
        matched += int((scores[left:right, index] >= threshold).any())
    return Counter(
        intervals=len(intervals),
        matched=matched,
        matched_minutes=int((positive & truth).sum()),
        unmarked_minutes=int((positive[:, selected] & ~truth[:, selected]).sum()),
    )


def evaluate(args):
    cfg = deepcopy(get_config(data_root=args.data_root))
    cfg.hawkears.low_band_classifier = False
    cfg.hawkears.model_mode = args.mode
    cfg.infer.min_score = args.threshold
    classes = ClassManager(cfg)
    manager = CanadaHeuristicsManager(cfg, classes, None, None)
    expected = [i.model_code for i in classes.all_classes()]
    selected = [i.index for i in classes.included_classes()]
    annotations = defaultdict(list)
    with args.annotations.open(encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            intervals = annotations[row["recording"]]
            code = row["class"].strip()
            if not code:
                continue
            info = classes.class_info_by_code(code)
            if info is None:
                raise ValueError(f"Unknown species code {code}")
            if info.include:
                intervals.append(
                    (info.index, float(row["start_time"]), float(row["end_time"]))
                )
    totals = {"raw": Counter(), "acoustic": Counter(), "adjusted": Counter()}
    for recording, intervals in annotations.items():
        path = args.frames / (recording + "_frames.npz")
        with np.load(path) as data:
            codes = data["class_codes"].tolist()
            if codes != expected or data["frame_rate"] != cfg.train.sed_fps:
                raise ValueError(f"Model codes or frame rate mismatch for {path}")
            raw = data["scores"]
            coverage = data["coverage"] if "coverage" in data else None
        acoustic = raw.copy()
        evidence = manager.community.observe(recording, raw, coverage)
        if len(raw):
            manager.process_acoustic(recording, acoustic, 0)
        adjusted = acoustic.copy()
        manager.community.apply(recording, adjusted, evidence)
        for key, scores in (
            ("raw", raw),
            ("acoustic", acoustic),
            ("adjusted", adjusted),
        ):
            totals[key].update(
                measure(scores, intervals, cfg.train.sed_fps, args.threshold, selected)
            )
    print(
        json.dumps(
            dict(recordings=len(annotations), threshold=args.threshold, **totals),
            indent=2,
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_root", type=Path)
    parser.add_argument("frames", type=Path)
    parser.add_argument("annotations", type=Path)
    parser.add_argument("--mode", default="he")
    parser.add_argument("--threshold", type=float, default=0.70)
    evaluate(parser.parse_args())
