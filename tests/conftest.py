"""Small offline model bundles for installer tests."""

from hashlib import sha256
import json

import pytest

from hawkears.core.birdcode_bundle import BIRDCODE_MODEL_FILES
from hawkears.core.package_regions import BIRDCODE_BUNDLE_FILES


@pytest.fixture
def birdcode_files():
    def encoded(value):
        return json.dumps(value).encode()

    files = {name: b"license" for name in BIRDCODE_BUNDLE_FILES}
    files.update(
        {
            "config.json": encoded(
                {
                    "labels": ["regional", "global-only"],
                    "encoder": {"type": "audioprotopnet_frame", "num_prototypes": 4},
                }
            ),
            "convnext-config.json": encoded({"model_type": "convnext"}),
            "checkpoint/labels.txt": b"regional\nglobal-only\n",
            "checkpoint/best_model.pt": b"test weights",
            "scopes.json": encoded(
                {
                    "format_version": 1,
                    "scopes": {
                        "canada": {"labels": ["regional"]},
                        "global": {"labels": "checkpoint/labels.txt"},
                    },
                }
            ),
        }
    )
    files["provenance.json"] = encoded(
        {
            "format_version": 2,
            "source_label_count": 2,
            "source": {
                "labels_sha256": sha256(files["checkpoint/labels.txt"]).hexdigest()
            },
            "files": {
                name: sha256(files[name]).hexdigest() for name in BIRDCODE_MODEL_FILES
            },
        }
    )
    return files


@pytest.fixture
def install_song_files():
    """Create the complete packaged model layout without downloading weights."""
    from hawkears.core.package_regions import SONGS_ONLY_DIRECTORY, SONGS_ONLY_FILES

    def install(root):
        directory = root / SONGS_ONLY_DIRECTORY
        for name in SONGS_ONLY_FILES:
            path = directory / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()
        return directory

    return install
