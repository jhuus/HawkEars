from pathlib import Path
from hashlib import sha256
import io
import json
import ssl
import sys
from types import SimpleNamespace
import zipfile

from britekit import OccurrencePickleProvider
from click.testing import CliRunner
import pytest

from hawkears.commands import _init
from hawkears.core import initializer
from hawkears.core.package_regions import BIRDCODE_BUNDLE_FILES


@pytest.mark.parametrize(
    "filename",
    ["birdcode-mapping.json", "birdnet-mapping.json", "ensemble-weights.json"],
)
def test_init_installs_canadian_model_resources(tmp_path, filename):
    initializer.initialize(tmp_path, downloader=lambda *_: None)

    source = Path(__file__).resolve().parents[1] / "region-data" / "canada" / filename
    installed = tmp_path / "data" / filename
    assert installed.read_bytes() == source.read_bytes()


def test_init_installs_local_birdcode_and_preserves_hawkears_manifest(
    tmp_path, birdcode_files
):
    root = tmp_path / "app"
    initializer.initialize(root, downloader=lambda *_: None)
    prior = json.loads((root / "data" / "models.json").read_text())["bundles"]
    archive = tmp_path / "birdcode-canada-test.zip"
    with zipfile.ZipFile(archive, "w") as zipped:
        for name, content in birdcode_files.items():
            zipped.writestr(name, content)
    digest = sha256(archive.read_bytes()).hexdigest()
    archive.with_suffix(".zip.sha256").write_text(f"{digest}  {archive.name}\n")

    result = CliRunner().invoke(
        _init._init_cmd,
        [
            "--dest",
            str(root),
            "--models",
            "birdcode",
            "--no-install-dependencies",
            "--birdcode-archive",
            str(archive),
        ],
    )

    assert result.exit_code == 0, result.output
    checkpoint = root / "data" / "ckpt-birdcode"
    for name in BIRDCODE_BUNDLE_FILES:
        assert (checkpoint / name).read_bytes() == birdcode_files[name]
    installed = json.loads((root / "data" / "models.json").read_text())["bundles"]
    assert installed["birdcode"]["sha256"] == digest
    assert installed["main"] == prior["main"]
    assert installed["low_band"] == prior["low_band"]
    assert installed["songs_only"] == prior["songs_only"]
    assert (root / "data" / "licenses" / "BirdCODE-MIT.txt").is_file()

    initializer.initialize(root, downloader=lambda *_: None)
    assert (
        json.loads((root / "data" / "models.json").read_text())["bundles"] == installed
    )


def test_incomplete_birdcode_archive_preserves_existing_bundle(tmp_path):
    archive = tmp_path / "incomplete.zip"
    with zipfile.ZipFile(archive, "w") as zipped:
        zipped.writestr("config.json", "{}")
    root = tmp_path / "app"
    existing = root / "data" / "ckpt-birdcode" / "config.json"
    existing.parent.mkdir(parents=True)
    existing.write_text("existing data")

    result = CliRunner().invoke(
        _init._init_cmd,
        [
            "--dest",
            str(root),
            "--models",
            "birdcode",
            "--no-install-dependencies",
            "--birdcode-archive",
            str(archive),
            "--birdcode-sha256",
            sha256(archive.read_bytes()).hexdigest(),
        ],
    )

    assert result.exit_code == 1
    assert "Model archive is missing" in result.output
    assert existing.read_text() == "existing data"


@pytest.fixture
def windows_download(monkeypatch):
    contexts = []

    def create_context(protocol):
        context = ssl.SSLContext(protocol)
        contexts.append(context)
        return context

    monkeypatch.setattr(initializer, "sys", SimpleNamespace(platform="win32"))
    monkeypatch.setitem(
        sys.modules, "truststore", SimpleNamespace(SSLContext=create_context)
    )
    return contexts


@pytest.mark.parametrize("length", [None, "70000"])
def test_windows_download_streams_with_verified_context(
    tmp_path, monkeypatch, windows_download, length
):
    payload = b"x" * 70000
    response = io.BytesIO(payload)
    response.headers = {} if length is None else {"Content-Length": length}

    def open_url(url, *, context):
        assert context is windows_download[0]
        assert context.verify_mode == ssl.CERT_REQUIRED
        assert context.check_hostname
        return response

    monkeypatch.setattr(initializer.urllib.request, "urlopen", open_url)
    progress = []
    destination = tmp_path / "download.zip"
    initializer._download_archive(
        "https://example.com/models.zip",
        destination,
        reporthook=initializer._download_reporter("models", progress.append, None),
    )

    assert destination.read_bytes() == payload
    assert progress[0].completed == 0
    assert progress[-1].completed == len(payload)
    assert progress[-1].total == (None if length is None else int(length))
    assert response.closed


def test_windows_download_rejects_truncation(tmp_path, monkeypatch, windows_download):
    response = io.BytesIO(b"short")
    response.headers = {"Content-Length": "100"}
    monkeypatch.setattr(
        initializer.urllib.request, "urlopen", lambda *args, **kwargs: response
    )
    with pytest.raises(initializer.urllib.error.ContentTooShortError):
        initializer._download_archive(
            "https://example.com/models.zip",
            tmp_path / "download.zip",
            reporthook=lambda *args: None,
        )
    assert response.closed


def test_windows_download_cancellation_cleans_staging(
    tmp_path, monkeypatch, windows_download
):
    response = io.BytesIO(b"x" * 70000)
    response.headers = {}
    monkeypatch.setattr(
        initializer.urllib.request, "urlopen", lambda *args, **kwargs: response
    )
    with pytest.raises(initializer.InitializationCancelled):
        initializer.download_and_extract(
            "https://example.com/models.zip",
            tmp_path / "ckpt",
            cancellation_callback=lambda: response.tell() > 0,
        )
    assert response.closed
    assert list(tmp_path.iterdir()) == []


def test_windows_certificate_failure_preserves_existing_models(
    tmp_path, monkeypatch, windows_download
):
    destination = tmp_path / "ckpt"
    destination.mkdir()
    (destination / "old.ckpt").write_bytes(b"old model")
    calls = []

    def fail_verification(*args, **kwargs):
        calls.append(kwargs)
        raise initializer.urllib.error.URLError(
            ssl.SSLCertVerificationError("unable to get local issuer certificate")
        )

    monkeypatch.setattr(initializer.urllib.request, "urlopen", fail_verification)
    with pytest.raises(initializer.urllib.error.URLError):
        initializer.download_and_extract("https://example.com/models.zip", destination)
    assert len(calls) == 1
    assert (destination / "old.ckpt").read_bytes() == b"old model"
    assert list(tmp_path.iterdir()) == [destination]


def test_init_installs_compact_occurrence_and_location_catalog(tmp_path, monkeypatch):
    downloads = []

    def record_download(url: str, destination: Path, **kwargs) -> None:
        downloads.append((url, destination, kwargs))

    monkeypatch.setattr(initializer, "download_and_extract", record_download)

    _init.init(tmp_path)

    occurrence_path = tmp_path / "data" / "occurrence.pkl"
    location_path = tmp_path / "data" / "locations.db"
    assert occurrence_path.is_file()
    assert location_path.is_file()
    assert OccurrencePickleProvider(occurrence_path).format_version == 2
    assert len(downloads) == 3
    assert all(download[2]["expected_sha256"] for download in downloads)
    manifest = json.loads((tmp_path / "data" / "models.json").read_text())
    assert manifest["format_version"] == 2
    assert manifest["package_region"] == "canada"
    assert manifest["bundles"]["main"]["version"] == "2.4.1"
    assert manifest["bundles"]["main"]["path"] == "data/ckpt"
    assert manifest["bundles"]["low_band"]["version"] == "2.4.0"
    assert manifest["bundles"]["low_band"]["path"] == "data/ckpt-low-band"


def test_api_init_adopts_complete_legacy_models_without_downloading(
    tmp_path, monkeypatch, install_song_files
):
    install_song_files(tmp_path)
    for name in ("ckpt", "ckpt-low-band"):
        directory = tmp_path / "data" / name
        directory.mkdir(parents=True)
        (directory / "model.ckpt").touch()
    downloads = []
    monkeypatch.setattr(
        initializer,
        "download_and_extract",
        lambda *args, **kwargs: downloads.append((args, kwargs)),
    )

    initializer.initialize(tmp_path)

    assert downloads == []
    manifest = json.loads((tmp_path / "data" / "models.json").read_text())
    assert manifest["format_version"] == 2


def test_upgrade_from_240_refreshes_only_main_models(tmp_path, install_song_files):
    install_song_files(tmp_path)
    data = tmp_path / "data"
    for name in ("ckpt", "ckpt-low-band"):
        directory = data / name
        directory.mkdir(parents=True)
        (directory / "model.ckpt").touch()
    manifest = data / "models.json"
    initializer.initialize(tmp_path, downloader=lambda *_: None)
    installed = json.loads(manifest.read_text())
    installed["bundles"]["main"]["version"] = "2.4.0"
    manifest.write_text(json.dumps(installed))
    assert initializer.get_initialization_status(tmp_path).outdated_bundles == ("main",)
    downloads = []

    def record_download(url, destination):
        downloads.append((url, destination))

    initializer.initialize(tmp_path, downloader=record_download)
    initializer.initialize(tmp_path, downloader=record_download)
    assert downloads == [
        (
            "https://github.com/jhuus/HawkEars/releases/download/2.4.1-main-models/main-models-2.4.1.zip",
            data / "ckpt",
        )
    ]


def test_cli_init_replaces_existing_models(tmp_path, monkeypatch):
    for name in ("ckpt", "ckpt-low-band"):
        directory = tmp_path / "data" / name
        directory.mkdir(parents=True)
        (directory / "model.ckpt").touch()
    downloads = []

    def record_download(url: str, destination: Path, **kwargs) -> None:
        downloads.append(destination)

    monkeypatch.setattr(initializer, "download_and_extract", record_download)

    _init.init(tmp_path, force=True)

    assert downloads == [
        tmp_path / "data" / "ckpt",
        tmp_path / "data" / "ckpt-low-band",
        tmp_path / "data" / "ckpt-songs-only",
    ]


def test_init_uses_explicit_checkpoint_directories(tmp_path, monkeypatch):
    downloads = []

    def record_download(url: str, destination: Path, **kwargs) -> None:
        downloads.append(destination)

    monkeypatch.setattr(initializer, "download_and_extract", record_download)
    main = tmp_path / "external" / "main"

    initializer.initialize(
        tmp_path,
        checkpoint_directories={"main": main},
    )

    assert downloads == [
        main,
        tmp_path / "data" / "ckpt-low-band",
        tmp_path / "data" / "ckpt-songs-only",
    ]
    manifest = json.loads((tmp_path / "data" / "models.json").read_text())
    assert manifest["bundles"]["main"]["path"] == "external/main"


def test_model_download_replaces_directory_after_valid_extraction(tmp_path):
    archive_path = tmp_path / "models.zip"
    with zipfile.ZipFile(archive_path, "w") as archive:
        archive.writestr("models/model.ckpt", b"checkpoint")
    destination = tmp_path / "ckpt"
    destination.mkdir()
    (destination / "old.ckpt").touch()

    initializer.download_and_extract(archive_path.as_uri(), destination)

    assert (destination / "model.ckpt").read_bytes() == b"checkpoint"
    assert not (destination / "old.ckpt").exists()


def test_model_download_checks_available_extraction_space(tmp_path, monkeypatch):
    archive_path = tmp_path / "models.zip"
    with zipfile.ZipFile(archive_path, "w") as archive:
        archive.writestr("models/model.ckpt", b"checkpoint")
    monkeypatch.setattr(
        initializer.shutil,
        "disk_usage",
        lambda path: SimpleNamespace(free=0),
    )

    with pytest.raises(OSError, match="Not enough disk space"):
        initializer.download_and_extract(archive_path.as_uri(), tmp_path / "ckpt")


def test_model_download_rejects_unexpected_digest(tmp_path):
    archive_path = tmp_path / "models.zip"
    with zipfile.ZipFile(archive_path, "w") as archive:
        archive.writestr("models/model.ckpt", b"checkpoint")

    with pytest.raises(ValueError, match="SHA-256"):
        initializer.download_and_extract(
            archive_path.as_uri(),
            tmp_path / "ckpt",
            expected_sha256="0" * 64,
        )


def test_additive_install_preserves_user_resources_and_repeated_install_skips(
    tmp_path, monkeypatch, birdcode_files
):
    root = tmp_path / "app"
    initializer.initialize(root, downloader=lambda *_: None)
    paths = (
        "yaml/default.yaml",
        "data/taxonomy.csv",
        "data/exclude.txt",
        "data/occurrence.pkl",
        "data/models.json",
    )
    before = {}
    for name in paths:
        path = root / name
        if name != "data/models.json":
            # Preserve a valid local configuration; other files need not be parsed here.
            if name == "yaml/default.yaml":
                path.write_text(path.read_text() + "\n# user settings\n")
            else:
                path.write_bytes(b"user content")
        before[name] = path.read_bytes()
    archive = tmp_path / "full.zip"
    with zipfile.ZipFile(archive, "w") as zipped:
        for name, content in birdcode_files.items():
            zipped.writestr(name, content)
    digest = sha256(archive.read_bytes()).hexdigest()
    initializer.initialize(
        root, models="birdcode", birdcode_archive=archive, birdcode_sha256=digest
    )
    for name in paths[:-1]:
        assert (root / name).read_bytes() == before[name]
    old_manifest = json.loads(before["data/models.json"])
    manifest = json.loads((root / "data/models.json").read_bytes())
    for family in ("main", "low_band", "songs_only"):
        assert manifest["bundles"][family] == old_manifest["bundles"][family]

    def unexpected(*args, **kwargs):
        pytest.fail("A verified repeated installation must not download")

    monkeypatch.setattr(initializer, "download_and_extract", unexpected)
    initializer.initialize(
        root, models="birdcode", birdcode_archive=archive, birdcode_sha256=digest
    )


@pytest.mark.parametrize("corruption", ["hash", "regional-only", "traversal", "cancel"])
def test_failed_birdcode_update_preserves_installed_bundle_and_manifest(
    tmp_path, birdcode_files, corruption
):
    root = tmp_path / "app"
    existing = root / "data/ckpt-birdcode/old.pt"
    existing.parent.mkdir(parents=True)
    existing.write_bytes(b"existing model")
    manifest = root / "data/models.json"
    manifest.write_text('{"bundles": {"custom": {"version": "mine"}}}')
    original_manifest = manifest.read_bytes()
    if corruption == "hash":
        birdcode_files["checkpoint/best_model.pt"] = b"corrupt"
    elif corruption == "regional-only":
        birdcode_files.pop("scopes.json")
    elif corruption == "traversal":
        birdcode_files["../../escape"] = b"unsafe"
    archive = tmp_path / "bad.zip"
    with zipfile.ZipFile(archive, "w") as zipped:
        for name, content in birdcode_files.items():
            zipped.writestr(name, content)
    with pytest.raises((ValueError, initializer.InitializationCancelled)):
        initializer.initialize(
            root,
            models="birdcode",
            birdcode_archive=archive,
            birdcode_sha256=sha256(archive.read_bytes()).hexdigest(),
            cancellation_callback=lambda: corruption == "cancel",
        )
    assert existing.read_bytes() == b"existing model"
    assert manifest.read_bytes() == original_manifest
    assert not list((root / "data").glob(".ckpt-birdcode-*"))
    assert not (tmp_path / "escape").exists()


def test_complete_birdcode_without_manifest_is_verified_and_adopted(
    tmp_path, birdcode_files
):
    archive = tmp_path / "full.zip"
    with zipfile.ZipFile(archive, "w") as zipped:
        for name, content in birdcode_files.items():
            zipped.writestr(name, content)
    root = tmp_path / "app"
    checkpoint = root / "data/ckpt-birdcode"
    for name, content in birdcode_files.items():
        path = checkpoint / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    initializer.initialize(
        root,
        models="birdcode",
        birdcode_archive=archive,
        birdcode_sha256=sha256(archive.read_bytes()).hexdigest(),
    )
    manifest = json.loads((root / "data/models.json").read_bytes())
    assert manifest["bundles"]["birdcode"]["scopes"] == ["canada", "global"]


def test_hosted_bundle_configuration_uses_same_dual_scope_validation(
    tmp_path, monkeypatch, birdcode_files
):
    from dataclasses import replace
    from hawkears.core.package_regions import ModelBundle, default_package_region

    archive = tmp_path / "hosted.zip"
    with zipfile.ZipFile(archive, "w") as zipped:
        for name, content in birdcode_files.items():
            zipped.writestr(name, content)
    bundle = ModelBundle(
        name="birdcode",
        default_directory=Path("data/ckpt-birdcode"),
        config_section="hawkears",
        config_key="birdcode_checkpoint",
        version="dual-scope-v1",
        url=archive.as_uri(),
        sha256=sha256(archive.read_bytes()).hexdigest(),
    )
    region = replace(default_package_region(), birdcode_bundle=bundle)
    monkeypatch.setattr(initializer, "default_package_region", lambda: region)
    root = tmp_path / "app"
    initializer.initialize(root, models="birdcode")
    manifest = json.loads((root / "data/models.json").read_bytes())
    assert manifest["bundles"]["birdcode"]["version"] == "dual-scope-v1"
    assert manifest["bundles"]["birdcode"]["scopes"] == ["canada", "global"]


def test_birdnet_install_verifies_both_files_and_preserves_previous_install(
    tmp_path, monkeypatch
):
    from dataclasses import replace
    from urllib.parse import unquote, urlsplit

    region = initializer.default_package_region()
    bundle = region.birdnet_bundle
    checkpoint, labels, terms = bundle.required_files
    fixture_files = {
        checkpoint: b"test checkpoint",
        labels: b"idx;id;sci_name\n0;1;Geothlypis trichas\n",
        terms: b"test terms",
    }
    source = {
        "checkpoint": checkpoint,
        "labels_file": labels,
        "checkpoint_sha256": sha256(fixture_files[checkpoint]).hexdigest(),
        "labels_sha256": sha256(fixture_files[labels]).hexdigest(),
    }
    resources = tmp_path / "resources"
    (resources / "data").mkdir(parents=True)
    (resources / "data/birdnet-mapping.json").write_text(
        json.dumps(
            {
                "birdnet": source,
                "classes": {
                    "COYE": {
                        "enabled": True,
                        "labels": [
                            {
                                "index": 0,
                                "id": 1,
                                "scientific_name": "Geothlypis trichas",
                            }
                        ],
                    }
                },
            }
        )
    )
    region = replace(
        region, birdnet_bundle=replace(bundle, sha256=source["checkpoint_sha256"])
    )
    monkeypatch.setattr(initializer, "default_package_region", lambda: region)
    monkeypatch.setattr(initializer, "package_resources", lambda _: resources)
    monkeypatch.setattr(
        initializer, "BIRDNET_TERMS_SHA256", sha256(fixture_files[terms]).hexdigest()
    )

    downloaded = []

    def download(url, path, *, reporthook):
        assert url.startswith(f"{bundle.url}/files/")
        name = unquote(urlsplit(url).path.rsplit("/", 1)[-1])
        downloaded.append(name)
        path.write_bytes(fixture_files[name])

    monkeypatch.setattr(initializer, "_download_archive", download)
    root = tmp_path / "run"
    (root / "data").mkdir(parents=True)
    manifest = root / "data/models.json"
    existing = {"birdcode": {"version": "1.0.0"}}
    manifest.write_text(json.dumps({"package_region": "canada", "bundles": existing}))
    result = CliRunner().invoke(
        _init._init_cmd, ["--dest", str(root), "--models", "birdnet"]
    )
    assert result.exit_code == 0, result.output
    assert downloaded == [terms, labels, checkpoint]
    assert (
        json.loads(manifest.read_bytes())["bundles"]["birdcode"] == existing["birdcode"]
    )
    directory = root / bundle.default_directory
    assert {
        path.name: path.read_bytes() for path in directory.iterdir()
    } == fixture_files

    downloaded.clear()
    initializer.initialize(root, models="birdnet")
    assert not downloaded

    before = manifest.read_bytes()
    fixture_files[labels] = b"invalid labels"
    with pytest.raises(ValueError, match="does not match the regional mapping"):
        initializer.initialize(root, models="birdnet", force=True)
    assert (directory / labels).read_bytes() != fixture_files[labels]
    assert manifest.read_bytes() == before


def test_upgrade_installs_only_missing_or_stale_song_bundle(tmp_path, monkeypatch):
    from hawkears.core.package_regions import SONGS_ONLY_DIRECTORY, SONGS_ONLY_FILES

    data = tmp_path / "data"
    for name in ("ckpt", "ckpt-low-band"):
        (data / name).mkdir(parents=True)
        (data / name / "legacy.ckpt").write_bytes(b"custom")
    archive = tmp_path / "songs.zip"
    with zipfile.ZipFile(archive, "w") as stream:
        for name in SONGS_ONLY_FILES:
            stream.writestr(f"ckpt-songs-only/{name}", b"weights")
    downloads = []

    original = initializer.download_and_extract

    def install(url, destination, **kwargs):
        downloads.append((url, destination, kwargs["expected_sha256"]))
        original(archive.as_uri(), destination, required_files=kwargs["required_files"])

    monkeypatch.setattr(initializer, "download_and_extract", install)
    initializer.initialize(tmp_path)
    directory = tmp_path / SONGS_ONLY_DIRECTORY
    assert downloads == [
        (
            "https://github.com/jhuus/HawkEars/releases/download/2.4.0-songs-only/ckpt-songs-only.zip",
            directory,
            "c924de7fe4ef9a84ab9931e4fe090b8d421e7cd0ebd3c18cc94328e95734850d",
        )
    ]
    assert initializer.is_initialized(tmp_path)
    manifest_path = data / "models.json"
    manifest = json.loads(manifest_path.read_text())
    bundle = manifest["bundles"]["songs_only"]
    assert bundle["path"] == "data/ckpt-songs-only"
    assert bundle["version"] == "2.4.0"
    initializer.initialize(tmp_path)
    assert len(downloads) == 1
    bundle["sha256"] = "old"
    manifest_path.write_text(json.dumps(manifest))
    assert initializer.get_initialization_status(tmp_path).outdated_bundles == (
        "songs_only",
    )
    initializer.initialize(tmp_path)
    (directory / SONGS_ONLY_FILES[-1]).unlink()
    assert initializer.get_initialization_status(tmp_path).missing_bundles == (
        "songs_only",
    )
    initializer.initialize(tmp_path)
    assert downloads == [downloads[0]] * 3
    assert initializer.is_initialized(tmp_path)
