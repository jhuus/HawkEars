"""Validation of offline BirdCODE bundles containing both model scopes."""

from hashlib import file_digest
import json
from pathlib import Path

BIRDCODE_MODEL_FILES = (
    "config.json",
    "convnext-config.json",
    "checkpoint/best_model.pt",
    "checkpoint/labels.txt",
    "scopes.json",
)


def file_sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def validate_birdcode_bundle(directory: Path) -> dict:
    """Validate scope metadata and content hashes without importing the ML runtime."""
    try:
        provenance = json.loads((directory / "provenance.json").read_bytes())
        config = json.loads((directory / "config.json").read_bytes())
        scopes = json.loads((directory / "scopes.json").read_bytes())
        labels = (
            (directory / "checkpoint/labels.txt")
            .read_text(encoding="utf-8")
            .splitlines()
        )
        if (
            provenance["format_version"] != 2
            or scopes["format_version"] != 1
            or set(scopes["scopes"]) != {"canada", "global"}
            or not labels
            or not all(labels)
            or len(set(labels)) != len(labels)
            or config["labels"] != labels
            or provenance["source_label_count"] != len(labels)
            or provenance["source"]["labels_sha256"]
            != file_sha256(directory / "checkpoint/labels.txt")
        ):
            raise ValueError("Global labels or scope metadata disagree")
        regional = scopes["scopes"]["canada"]["labels"]
        if (
            not isinstance(regional, list)
            or not regional
            or len(set(regional)) != len(regional)
            or not set(regional).issubset(labels)
            or scopes["scopes"]["global"]["labels"] != "checkpoint/labels.txt"
        ):
            raise ValueError("Invalid Canada/Northern USA label selection")
        for name in BIRDCODE_MODEL_FILES:
            if file_sha256(directory / name) != provenance["files"][name]:
                raise ValueError(f"Content hash disagrees for {name}")
        backbone = json.loads((directory / "convnext-config.json").read_bytes())
        if (
            config["encoder"]["type"] != "audioprotopnet_frame"
            or config["encoder"]["num_prototypes"] <= 0
            or config["encoder"]["num_prototypes"] % len(labels)
            or backbone["model_type"] != "convnext"
        ):
            raise ValueError("Invalid BirdCODE encoder configuration")
    except (OSError, KeyError, TypeError, ValueError) as exc:
        raise ValueError(
            "Invalid BirdCODE bundle. Install a full bundle containing both Canada/"
            f"Northern USA and Global scopes: {exc}"
        ) from exc
    return scopes
