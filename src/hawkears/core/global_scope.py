"""Global analysis resources are independent of the installation region."""

from collections import Counter
import csv
from copy import deepcopy
from importlib.resources import files
import json
from pathlib import Path

import numpy as np
from britekit.core.exceptions import InferenceError

from hawkears.core.app_paths import default_data_directory
from hawkears.core.birdcode_bundle import file_sha256


def resource(name):
    packaged = files("hawkears").joinpath("global_data", name)
    if packaged.is_file():
        return packaged
    return Path(__file__).resolve().parents[3] / "region-data" / "global" / name


def full_checkpoint(configured, expected_hash):
    """Allow a checkout with the legacy Canada head to use the installed full bundle."""
    path = Path(configured)
    candidates = [path]
    if path.parts[-2:] == ("data", "ckpt-birdcode"):
        candidates.append(default_data_directory() / "data/ckpt-birdcode")
    for candidate in candidates:
        labels = candidate / "checkpoint/labels.txt"
        if labels.is_file() and file_sha256(labels) == expected_hash:
            return candidate
    raise InferenceError(
        "Global BirdCODE requires the full 9,422-label checkpoint. "
        "Run 'hawkears init --models birdcode' or set hawkears.birdcode_checkpoint."
    )


class GlobalCatalog:
    def __init__(self):
        self.rows = list(self.read_rows())
        self.indices = {row[1]: i for i, row in enumerate(self.rows)}
        self.hawkears = self.mapping("hawkears")

    @staticmethod
    def read_rows():
        """Read the ordered catalog without loading inference mappings."""
        with resource("classes.csv").open("r", encoding="utf-8") as stream:
            catalog = list(csv.DictReader(stream))
        counts = Counter(row["Name"] for row in catalog)
        seen = set()
        for i, row in enumerate(catalog):
            code = row["Code"]
            if (
                int(row["BirdNETIndex"]) != i
                or code != "BN-" + row["BirdNETID"]
                or code in seen
            ):
                raise InferenceError("Global catalog index or ID mismatch")
            seen.add(code)
            name = row["Name"]
            if counts[name] > 1:
                name = f"{name} [{code}]"
            yield name, code, row["AltName"], row["AltCode"] or code

    @staticmethod
    def label_config(cfg):
        """Translate public label choices without changing catalog keys or manifests."""
        # The catalog stores BirdNET IDs in Code and eBird codes in AltCode.
        fields = {"codes": "alt_codes", "alt_codes": "codes"}
        field = cfg.infer.label_field
        if field not in fields:
            return cfg
        label_cfg = deepcopy(cfg)
        label_cfg.infer.label_field = fields[field]
        return label_cfg

    def mapping(self, family):
        data = json.loads(resource(f"{family}-mapping.json").read_bytes())
        if (
            data["format_version"] != 1
            or data["region"] != "global"
            or list(data["classes"]) != list(self.indices)
        ):
            raise InferenceError(f"Invalid global {family} mapping")
        return data

    def birdnet_mapping(self):
        # Use the same pinned label/index validation as regional BirdNET.
        classes = {}
        for i, (_, code, scientific, _) in enumerate(self.rows):
            label = dict(index=i, id=int(code[3:]), scientific_name=scientific)
            classes[code] = dict(enabled=True, labels=[label])
        return dict(
            format_version=1,
            region="global",
            mapping_version=1,
            birdnet=self.hawkears["birdnet"],
            classes=classes,
        )

    def projection(self, checkpoint_codes):
        positions = {code: i for i, code in enumerate(checkpoint_codes)}
        source, target = [], []
        for code, entry in self.hawkears["classes"].items():
            if entry["enabled"]:
                (label,) = entry["labels"]
                if label in positions:
                    source.append(positions[label])
                    target.append(self.indices[code])
        if not source:
            raise InferenceError(
                "No HawkEars checkpoint classes match the global catalog"
            )
        return Projection(len(self.rows), source, target)


class Projection:
    def __init__(self, size, source, target):
        self.source = source
        self.target = target
        self.coverage = np.zeros(size, dtype=bool)
        self.coverage[target] = True

    def apply(self, scores):
        result = np.zeros((len(scores), len(self.coverage)), dtype=scores.dtype)
        result[:, self.target] = scores[:, self.source]
        return result
