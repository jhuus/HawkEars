#!/usr/bin/env python3
"""Prepare one full BirdCODE checkpoint with both Canada/Northern USA and Global scopes."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path
import re
import shutil
from tempfile import TemporaryDirectory

from huggingface_hub import snapshot_download
import torch

from prune_birdcode import (
    DEFAULT_MAPPING,
    CONFIG_PATH,
    LABELS_PATH,
    WEIGHTS_PATH,
    _write_backbone_config,
    write_json,
)
from hawkears.core.birdcode_bundle import BIRDCODE_MODEL_FILES, validate_birdcode_bundle


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def prepare(mapping_path: Path, output: Path) -> None:
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}")
    mapping = json.loads(mapping_path.read_bytes())
    source = mapping["birdcode"]
    if (
        mapping["format_version"] != 1
        or mapping["region"] != "canada"
        or not re.fullmatch(r"[a-f0-9]{40}", source["revision"])
    ):
        raise ValueError("Expected the Canada/Northern USA BirdCODE mapping")
    snapshot = Path(
        snapshot_download(
            repo_id=source["repo_id"],
            revision=source["revision"],
            allow_patterns=[CONFIG_PATH, LABELS_PATH, WEIGHTS_PATH],
        )
    )
    labels = (snapshot / LABELS_PATH).read_text(encoding="utf-8").splitlines()
    if sha256(snapshot / LABELS_PATH) != source["labels_sha256"]:
        raise ValueError("Source labels do not match the pinned mapping")
    requested = {
        label
        for entry in mapping["classes"].values()
        if entry["enabled"]
        for label in entry["labels"]
    }
    if requested - set(labels):
        raise ValueError("Regional mapping requests labels absent from the full model")
    state = torch.load(
        snapshot / WEIGHTS_PATH, weights_only=True, mmap=True, map_location="cpu"
    )
    state = state.get("model_state_dict", state)
    weight, bias, prototypes = (
        state["classifier.weight"],
        state["classifier.bias"],
        state["encoder.prototype_vectors"],
    )
    config = json.loads((snapshot / CONFIG_PATH).read_bytes())
    if (
        weight.ndim != 2
        or weight.shape[0] != len(labels)
        or weight.shape[1] == 0
        or bias.shape != (len(labels),)
        or prototypes.ndim != 4
        or prototypes.shape[0] != weight.numel()
        or config["encoder"]["num_prototypes"] != prototypes.shape[0]
    ):
        raise ValueError("Unexpected BirdCODE classifier or prototype dimensions")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".birdcode-full-", dir=output.parent) as temporary:
        staging = Path(temporary) / "snapshot"
        (staging / "checkpoint").mkdir(parents=True)
        for name in (CONFIG_PATH, LABELS_PATH, WEIGHTS_PATH):
            shutil.copyfile(snapshot / name, staging / name)
        backbone = _write_backbone_config(staging / "convnext-config.json")
        write_json(
            staging / "scopes.json",
            {
                "format_version": 1,
                "scopes": {
                    "canada": {
                        "description": "Canada and Northern USA",
                        "labels": [label for label in labels if label in requested],
                        "mapping_version": mapping["mapping_version"],
                        "mapping_sha256": sha256(mapping_path),
                    },
                    "global": {"labels": LABELS_PATH},
                },
            },
        )
        write_json(
            staging / "provenance.json",
            {
                "format_version": 2,
                "source": source,
                "source_label_count": len(labels),
                "backbone_config": backbone,
                "files": {
                    name: sha256(staging / name) for name in BIRDCODE_MODEL_FILES
                },
                "modification": "Full upstream weights; regional groups selected in memory.",
            },
        )
        validate_birdcode_bundle(staging)
        staging.rename(output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mapping", type=Path, default=DEFAULT_MAPPING)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.mapping, args.output)
    print(f"Prepared both BirdCODE scopes in {args.output}")


if __name__ == "__main__":
    main()
