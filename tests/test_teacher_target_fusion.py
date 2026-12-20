"""End-to-end comparison with the separate teacher outputs on a local training clip."""

import csv
import json
import pickle
import sqlite3
from pathlib import Path

import numpy as np
import pytest
import yaml

from britekit.core.indexed_store import read_store
from hawkears.commands._teacher_targets import teacher_targets


def test_local_teacher_merges_and_weights(tmp_path):
    root = Path(__file__).resolve().parents[1]
    data = root / "data"
    db = data / "training.db"
    if not (
        db.is_file()
        and list((data / "ckpt").glob("*.ckpt"))
        and (data / "ckpt-birdnet").is_dir()
        and (data / "ckpt-birdcode").is_dir()
    ):
        pytest.skip("Requires local HawkEars, BirdNET, BirdCODE and training data")
    codes = [
        "YEWA",
        "WECE",
        "WHIM",
        "AGOS",
        "ANMU",
        "NHWR",
        "SPGR",
        "HERG",
        "BFAL",
        "RBSA",
        "ABOW",
        "RNSA",
        "WEFL",
    ]
    # These reference mappings expose each native label in its own column.
    birdnet_pairs = {
        "AGOS": ("Astur atricapillus", "Astur gentilis"),
        "NHWR": ("Troglodytes aedon", "Troglodytes musculus"),
        "WHIM": ("Numenius hudsonicus", "Numenius phaeopus"),
        "ABOW": ("Tyto furcata", "Tyto alba"),
        "HERG": ("Larus smithsonianus", "Larus argentatus"),
        "YEWA": ("Setophaga aestiva", "Setophaga petechia"),
    }
    birdcode_pairs = {"WEFL": ("Empidonax difficilis", "Empidonax occidentalis")}
    with sqlite3.connect(f"{db.as_uri()}?mode=ro", uri=True) as con:
        sample = con.execute("""
            SELECT s.ID, r.ID, v.Value, r.Path FROM Class c
            JOIN SegmentClass sc ON sc.ClassID=c.ID JOIN Segment s ON s.ID=sc.SegmentID
            JOIN Recording r ON r.ID=s.RecordingID JOIN SpecValue v ON v.SegmentID=s.ID
            WHERE c.Code='YEWA' AND s.Offset>=0 AND r.Seconds>=s.Offset+3 LIMIT 1
        """).fetchone()
    if not sample or not Path(sample[3]).is_file():
        pytest.skip("Requires a labeled YEWA clip with local audio")

    from britekit.core.util import get_device

    def export(mode, columns, cfg_path=None):
        source = tmp_path / f"{mode}.pkl"
        source.write_bytes(
            pickle.dumps(
                dict(
                    class_codes=columns,
                    spec_values=[sample[2]],
                    spec_segment_ids=[sample[0]],
                    spec_recording_ids=[sample[1]],
                )
            )
        )
        output = tmp_path / mode
        teacher_targets(
            str(source),
            str(output),
            db_path=str(db),
            model_mode=mode,
            data_root=str(root),
            checkpoint_path=str(data / "ckpt"),
            cfg_path=cfg_path,
            # Compare fusion before output clipping discards low single-family scores.
            clip=0,
            device=get_device(),
        )
        result = read_store(str(output), "teacher-targets")
        return (
            result["frame_probabilities"][0].astype(float),
            result["probabilities"][0],
        )

    he, _ = export("he", codes)
    refs = []
    for family, mode, pairs in [
        ("birdcode", "bc", birdcode_pairs),
        ("birdnet", "bn", birdnet_pairs),
    ]:
        mapping = json.loads(
            (root / "install/canada/data" / f"{family}-mapping.json").read_text()
        )
        if family == "birdnet":
            labels = data / "ckpt-birdnet" / mapping[family]["labels_file"]
            with labels.open(encoding="utf-8-sig") as f:
                native = {
                    r["sci_name"]: dict(
                        id=int(r["id"]),
                        index=int(r["idx"]),
                        scientific_name=r["sci_name"],
                    )
                    for r in csv.DictReader(f, delimiter=";")
                }
        columns = []
        for code in codes:
            for name in pairs.get(code, (code,)):
                columns.append(name)
                if code in pairs:
                    mapping["classes"][name] = dict(
                        enabled=True,
                        aggregation="direct",
                        labels=[native[name] if family == "birdnet" else name],
                    )
        path = tmp_path / f"{family}.json"
        path.write_text(json.dumps(mapping))
        cfg = tmp_path / f"{family}.yaml"
        cfg.write_text(
            yaml.safe_dump({"hawkears": {f"{family}_mapping_file": str(path)}})
        )
        separate, _ = export(mode, columns, str(cfg))
        refs.append(
            np.stack(
                [
                    separate[[columns.index(n) for n in pairs.get(c, (c,))]].max(axis=0)
                    for c in codes
                ]
            )
        )
    bc, bn = refs
    overrides = json.loads(
        (root / "region-data/canada/ensemble-weights.json").read_text()
    )["weights"]
    weights = np.array(
        [
            [overrides.get(code, {}).get(family, 1) for code in codes]
            for family in ("hawkears", "birdcode", "birdnet")
        ]
    )
    for mode, selected in [
        ("he+bc", [0, 1]),
        ("he+bn", [0, 2]),
        ("bc+bn", [1, 2]),
        ("he+bc+bn", [0, 1, 2]),
    ]:
        frames, segments = export(mode, codes)
        w = weights[selected, :, None]
        expected = (np.stack([he, bc, bn])[selected] * w).sum(axis=0) / w.sum(axis=0)
        # Single-family exports store float16 frames. Combined exports pool before rounding.
        np.testing.assert_allclose(frames, expected, atol=5e-4, rtol=0)
        p = expected.clip(1e-7, 1 - 1e-7)
        logits = np.log(p / (1 - p))
        pooled = 0.5 * (
            np.logaddexp.reduce(logits / 0.5, axis=1) - np.log(logits.shape[1])
        )
        np.testing.assert_allclose(
            segments, 1 / (1 + np.exp(-pooled)), atol=1e-3, rtol=0
        )
