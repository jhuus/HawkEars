#!/usr/bin/env python3
"""Build a regional BirdCODE checkpoint from a pinned Hugging Face snapshot.

Requires PyTorch and huggingface_hub. From a HawkEars checkout:

    python scripts/prune_birdcode.py --output /path/to/birdcode-canada

Use --mapping for another regional mapping. The output directory must be new.
"""

import argparse
import hashlib
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory

from huggingface_hub import hf_hub_download, snapshot_download
import torch


DEFAULT_MAPPING = (
    Path(__file__).resolve().parents[1] / "region-data/canada/birdcode-mapping.json"
)
LABELS_PATH = "checkpoint/labels.txt"
WEIGHTS_PATH = "checkpoint/best_model.pt"
CONFIG_PATH = "config.json"
BACKBONE_CONFIG_PATH = "convnext-config.json"
BACKBONE_REPO = "facebook/convnext-base-224-22k"
BACKBONE_REVISION = "a801e9ad0e52947a4583a14696afbe20decbf89e"
BACKBONE_SOURCE_SHA256 = (
    "aae81bea8a908d02f855ac5c654394a4198cb358bae0f2c0481748f8af8c1a4b"
)


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def write_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def _write_backbone_config(path: Path) -> dict:
    source = Path(
        hf_hub_download(BACKBONE_REPO, CONFIG_PATH, revision=BACKBONE_REVISION)
    ).read_bytes()
    if sha256(source) != BACKBONE_SOURCE_SHA256:
        raise ValueError("ConvNeXt configuration does not match its pinned SHA-256")
    config = json.loads(source)
    # The image-classification vocabulary is unused by the audio backbone.
    config.pop("id2label", None)
    config.pop("label2id", None)
    write_json(path, config)
    return {
        "repo_id": BACKBONE_REPO,
        "revision": BACKBONE_REVISION,
        "source_config_sha256": BACKBONE_SOURCE_SHA256,
        "path": path.name,
        "sha256": sha256(path.read_bytes()),
    }


def prune_birdcode(mapping_path: Path, output: Path) -> tuple[int, int]:
    """Save a pruned FrameDetector snapshot and return the two label counts."""
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Output already exists: {output}")

    mapping_bytes = mapping_path.read_bytes()
    mapping = json.loads(mapping_bytes)
    if mapping["format_version"] != 1:
        raise ValueError("Unsupported BirdCODE mapping format")
    source = mapping["birdcode"]
    if not re.fullmatch(r"[a-f0-9]{40}", source["revision"]):
        raise ValueError("The BirdCODE revision must be a full commit hash")
    if source["labels_path"] != LABELS_PATH:
        raise ValueError("Unsupported BirdCODE label file location")

    enabled_labels = set()
    for code, entry in mapping["classes"].items():
        if not entry["enabled"]:
            continue
        labels = entry["labels"]
        if (
            not isinstance(labels, list)
            or not labels
            or any(not isinstance(label, str) or not label for label in labels)
        ):
            raise ValueError(f"Enabled class {code} needs valid BirdCODE labels")
        enabled_labels.update(labels)
    if not enabled_labels:
        raise ValueError("The mapping enables no BirdCODE labels")

    snapshot = Path(
        snapshot_download(
            repo_id=source["repo_id"],
            revision=source["revision"],
            allow_patterns=[CONFIG_PATH, LABELS_PATH, WEIGHTS_PATH],
        )
    )
    source_label_bytes = (snapshot / LABELS_PATH).read_bytes()
    if sha256(source_label_bytes) != source["labels_sha256"]:
        raise ValueError("BirdCODE labels do not match the mapping's SHA-256")
    source_labels = source_label_bytes.decode("utf-8").splitlines()
    if len(set(source_labels)) != len(source_labels) or not all(source_labels):
        raise ValueError("Expected unique, nonempty labels in the BirdCODE checkpoint")
    config = json.loads((snapshot / CONFIG_PATH).read_bytes())
    if config["labels"] != source_labels:
        raise ValueError("BirdCODE config and checkpoint labels disagree")
    if config["encoder"]["type"] != "audioprotopnet_frame":
        raise ValueError("Expected an AudioProtoPNet frame detector")

    missing = enabled_labels.difference(source_labels)
    if missing:
        raise ValueError(f"Labels missing from BirdCODE: {', '.join(sorted(missing))}")
    # Keep the upstream order regardless of the order of regional classes.
    indices = torch.tensor(
        [i for i, label in enumerate(source_labels) if label in enabled_labels]
    )
    retained_labels = [source_labels[i] for i in indices.tolist()]
    state = torch.load(
        snapshot / WEIGHTS_PATH, map_location="cpu", weights_only=True, mmap=True
    )
    weight = state["classifier.weight"]
    bias = state["classifier.bias"]
    prototypes = state["encoder.prototype_vectors"]
    source_count = len(source_labels)
    if (
        weight.ndim != 2
        or weight.shape[0] != source_count
        or weight.shape[1] == 0
        or bias.shape != (source_count,)
        or prototypes.ndim != 4
        or prototypes.shape[0] != weight.numel()
        or config["encoder"]["num_prototypes"] != prototypes.shape[0]
    ):
        raise ValueError("Unexpected BirdCODE classifier or prototype dimensions")

    # AudioProtoPNet uses consecutive, independent prototype groups per output.
    # Slice the groups and classifier together; the backbone is shared.
    prototypes_per_label = weight.shape[1]
    prototype_indices = (
        indices[:, None] * prototypes_per_label + torch.arange(prototypes_per_label)
    ).flatten()
    state["classifier.weight"] = weight.index_select(0, indices)
    state["classifier.bias"] = bias.index_select(0, indices)
    state["encoder.prototype_vectors"] = prototypes.index_select(0, prototype_indices)
    config["labels"] = retained_labels
    config["encoder"]["num_prototypes"] = len(prototype_indices)

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".birdcode-", dir=output.parent) as directory:
        staging = Path(directory) / "snapshot"
        (staging / "checkpoint").mkdir(parents=True)
        torch.save(state, staging / WEIGHTS_PATH)
        label_bytes = ("\n".join(retained_labels) + "\n").encode("utf-8")
        (staging / LABELS_PATH).write_bytes(label_bytes)
        write_json(staging / CONFIG_PATH, config)
        backbone = _write_backbone_config(staging / BACKBONE_CONFIG_PATH)
        write_json(
            staging / "provenance.json",
            {
                "format_version": 1,
                "region": mapping["region"],
                "mapping_version": mapping["mapping_version"],
                "mapping_sha256": sha256(mapping_bytes),
                "source": source,
                "backbone_config": backbone,
                "source_label_count": source_count,
                "retained_label_count": len(retained_labels),
                "retained_labels_sha256": sha256(label_bytes),
                "modification": "Selected classifier rows and their prototype groups.",
            },
        )
        staging.rename(output)

    return source_count, len(retained_labels)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--mapping", type=Path, default=DEFAULT_MAPPING)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    source_count, retained_count = prune_birdcode(args.mapping, args.output)
    print(f"Saved {retained_count} of {source_count} BirdCODE labels to {args.output}")


if __name__ == "__main__":
    main()
