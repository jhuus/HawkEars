from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import zipfile

import pytest

from hawkears.core.birdcode_bundle import validate_birdcode_bundle
from hawkears.core.package_regions import BIRDCODE_BUNDLE_FILES


def package_module():
    spec = importlib.util.spec_from_file_location(
        "package_birdcode",
        Path(__file__).resolve().parents[1] / "scripts/package_birdcode.py",
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def write_bundle(directory, files):
    for name, content in files.items():
        path = directory / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)


def test_package_is_reproducible_and_includes_both_scopes(tmp_path, birdcode_files):
    checkpoint = tmp_path / "checkpoint"
    write_bundle(checkpoint, birdcode_files)
    packager = package_module()
    first, second = tmp_path / "first.zip", tmp_path / "second.zip"
    packager.package(checkpoint, first)
    packager.package(checkpoint, second)
    assert first.read_bytes() == second.read_bytes()
    assert (
        first.with_suffix(".zip.sha256").read_text().split()[0]
        == sha256(first.read_bytes()).hexdigest()
    )
    with zipfile.ZipFile(first) as archive:
        assert set(archive.namelist()) == set(BIRDCODE_BUNDLE_FILES)
        scopes = json.loads(archive.read("scopes.json"))
        assert set(scopes["scopes"]) == {"canada", "global"}


def test_packager_rejects_altered_checkpoint(tmp_path, birdcode_files):
    checkpoint = tmp_path / "checkpoint"
    birdcode_files["checkpoint/best_model.pt"] = b"changed after preparation"
    write_bundle(checkpoint, birdcode_files)
    with pytest.raises(ValueError, match="Content hash disagrees"):
        package_module().package(checkpoint, tmp_path / "invalid.zip")
    assert not (tmp_path / "invalid.zip").exists()


@pytest.mark.parametrize(
    "scopes",
    [
        {"canada": {"labels": ["regional"]}},
        {
            "canada": {"labels": ["missing"]},
            "global": {"labels": "checkpoint/labels.txt"},
        },
    ],
)
def test_validator_rejects_missing_global_or_invalid_regional_selection(
    tmp_path, birdcode_files, scopes
):
    birdcode_files["scopes.json"] = json.dumps(
        {"format_version": 1, "scopes": scopes}
    ).encode()
    write_bundle(tmp_path, birdcode_files)
    with pytest.raises(ValueError, match="both Canada/"):
        validate_birdcode_bundle(tmp_path)
