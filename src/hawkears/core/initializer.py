"""Reusable installation of HawkEars data files and model bundles."""

from __future__ import annotations

from dataclasses import dataclass, replace
import hashlib
from importlib.resources.abc import Traversable
import json
import logging
from pathlib import Path
import re
import shutil
import ssl
import sys
import tempfile
from typing import Callable, Iterator, Mapping
import urllib.parse
import urllib.request
import zipfile

from hawkears.core.birdcode_bundle import validate_birdcode_bundle
from hawkears.core.app_paths import resolve_application_paths
from hawkears.core.package_regions import (
    BIRDCODE_BUNDLE_FILES,
    BIRDNET_TERMS_SHA256,
    ModelBundle,
    PackageRegion,
    default_package_region,
    ensemble_weights_resource,
    package_resources,
)


@dataclass(frozen=True)
class InitializationProgress:
    """One initialization status update suitable for CLI or GUI presentation."""

    stage: str
    detail: str
    completed: int | None = None
    total: int | None = None


class InitializationCancelled(Exception):
    """Raised after a cooperative initialization cancellation request."""


ProgressCallback = Callable[[InitializationProgress], None]
DownloadFunction = Callable[[str, Path], None]
CancellationCallback = Callable[[], bool]


def installation_resources() -> Traversable:
    """Return resources for the default package region."""
    return package_resources(default_package_region())


@dataclass(frozen=True)
class InitializationStatus:
    """The readiness of a HawkEars application data root."""

    ready: bool
    data_root: Path
    package_region: str
    missing_resources: tuple[str, ...]
    missing_bundles: tuple[str, ...]
    outdated_bundles: tuple[str, ...]


def get_initialization_status(
    data_root: Path | str | None = None,
    *,
    checkpoint_directories: Mapping[str, Path | str] | None = None,
) -> InitializationStatus:
    """Return installation readiness without downloading or changing files."""
    root = resolve_application_paths(data_root).data_root
    package_region = default_package_region()
    bundle_paths = _bundle_paths(root, package_region, checkpoint_directories)
    manifest = _read_model_manifest(root)

    required_resources = (
        Path("yaml/default.yaml"),
        Path("data/classes.csv"),
        Path("data/locations.db"),
    )
    missing_resources = tuple(
        str(path) for path in required_resources if not (root / path).is_file()
    )
    missing_bundles: list[str] = []
    outdated_bundles: list[str] = []

    for bundle in package_region.bundles:
        directory = bundle_paths[bundle.name]
        if not _has_bundle_files(directory, bundle):
            missing_bundles.append(bundle.name)
            continue
        if manifest is not None and not _manifest_bundle_is_current(
            manifest, bundle, directory, root
        ):
            outdated_bundles.append(bundle.name)

    return InitializationStatus(
        ready=not (missing_resources or missing_bundles or outdated_bundles),
        data_root=root,
        package_region=package_region.name,
        missing_resources=missing_resources,
        missing_bundles=tuple(missing_bundles),
        outdated_bundles=tuple(outdated_bundles),
    )


def is_initialized(data_root: Path | str | None = None) -> bool:
    """Return whether HawkEars is ready at the resolved application data root."""
    return get_initialization_status(data_root).ready


def _iter_files(
    root: Traversable, prefix: tuple[str, ...] = ()
) -> Iterator[tuple[tuple[str, ...], Traversable]]:
    for child in root.iterdir():
        if child.is_dir():
            yield from _iter_files(child, prefix + (child.name,))
        else:
            yield prefix + (child.name,), child


def initialize(
    destination: Path,
    *,
    checkpoint_directories: Mapping[str, Path | str] | None = None,
    force: bool = False,
    downloader: DownloadFunction | None = None,
    progress_callback: ProgressCallback | None = None,
    cancellation_callback: CancellationCallback | None = None,
    models: str = "hawkears",
    birdcode_archive: Path | None = None,
    birdcode_sha256: str | None = None,
) -> None:
    """Install resources and any missing or outdated model bundles."""
    package_region = default_package_region()
    bundles = _select_bundles(package_region, models, birdcode_archive, birdcode_sha256)
    package_region = replace(package_region, bundles=bundles)
    destination.mkdir(parents=True, exist_ok=True)
    resources = package_resources(package_region)
    bundle_paths = _bundle_paths(destination, package_region, checkpoint_directories)
    previous_manifest = _read_model_manifest(destination)

    resource_files = _iter_files(resources)
    if not resources.joinpath("data", "ensemble-weights.json").is_file():
        from itertools import chain

        weights = ensemble_weights_resource(package_region)
        resource_files = chain(resource_files, [(("data", weights.name), weights)])
    for relative_parts, resource in resource_files:
        _check_cancelled(cancellation_callback)
        relative_path = Path(*relative_parts)
        output_path = destination / relative_path
        output_path.parent.mkdir(parents=True, exist_ok=True)
        # Install missing defaults only. Model installation must never reset user data.
        if output_path.exists():
            continue
        output_path.write_bytes(resource.read_bytes())
        _report(progress_callback, "resources", str(relative_path))

        if output_path.suffix.lower() == ".zip":
            try:
                _extract_zip(output_path, output_path.parent, overwrite=False)
                output_path.unlink()
            except zipfile.BadZipFile:
                logging.warning("Invalid packaged zip file: %s", output_path)

    for bundle in package_region.bundles:
        model_directory = bundle_paths[bundle.name]
        if bundle.name == "birdnet" and downloader is None:
            _install_birdnet(
                package_region,
                bundle,
                model_directory,
                force,
                progress_callback,
                cancellation_callback,
            )
            continue
        if not force and _has_bundle_files(model_directory, bundle):
            if (previous_manifest is None and bundle.name != "birdcode") or (
                previous_manifest is not None
                and _manifest_bundle_is_current(
                    previous_manifest, bundle, model_directory, destination
                )
            ):
                _report(progress_callback, "models-skipped", bundle.name)
                continue
        _check_cancelled(cancellation_callback)
        _report(progress_callback, "models", bundle.url)
        if downloader is None:
            download_and_extract(
                bundle.url,
                model_directory,
                expected_sha256=bundle.sha256,
                progress_callback=progress_callback,
                cancellation_callback=cancellation_callback,
                required_files=bundle.required_files,
                validator=(
                    validate_birdcode_bundle if bundle.name == "birdcode" else None
                ),
            )
        else:
            downloader(bundle.url, model_directory)
    _write_model_manifest(destination, package_region, bundle_paths, previous_manifest)
    _report(progress_callback, "complete", str(destination))


def download_and_extract(
    url: str,
    extract_directory: Path,
    *,
    expected_sha256: str | None = None,
    progress_callback: ProgressCallback | None = None,
    cancellation_callback: CancellationCallback | None = None,
    required_files: tuple[str, ...] = (),
    validator: Callable[[Path], object] | None = None,
) -> None:
    """Download a model archive and atomically replace its destination."""
    extract_directory.parent.mkdir(parents=True, exist_ok=True)
    staging_directory = Path(
        tempfile.mkdtemp(
            prefix=f".{extract_directory.name}-",
            dir=extract_directory.parent,
        )
    )
    with tempfile.NamedTemporaryFile(suffix=".zip", delete=False) as temporary:
        archive_path = Path(temporary.name)
    try:
        logging.info("Downloading %s ...", url)
        _download_archive(
            url,
            archive_path,
            reporthook=_download_reporter(
                url, progress_callback, cancellation_callback
            ),
        )
        _check_cancelled(cancellation_callback)
        if expected_sha256 is not None:
            _report(progress_callback, "verify", url)
            actual_sha256 = _sha256(archive_path, cancellation_callback)
            if actual_sha256 != expected_sha256.casefold():
                raise ValueError(
                    "The downloaded model archive failed its SHA-256 integrity check."
                )
        with zipfile.ZipFile(archive_path, "r") as archive:
            required_space = sum(
                member.file_size for member in archive.infolist() if not member.is_dir()
            )
            available_space = shutil.disk_usage(extract_directory.parent).free
            if required_space > available_space:
                raise OSError(
                    "Not enough disk space to install HawkEars models. "
                    f"Required: {_format_bytes(required_space)}; "
                    f"available: {_format_bytes(available_space)}."
                )
            _extract_archive_members(
                archive,
                staging_directory,
                cancellation_callback=cancellation_callback,
            )
            missing = [
                name
                for name in required_files
                if not (staging_directory / name).is_file()
            ]
            if missing:
                raise ValueError(f"Model archive is missing: {', '.join(missing)}")

        _check_cancelled(cancellation_callback)
        if validator is not None:
            _report(progress_callback, "validate", str(extract_directory))
            validator(staging_directory)
        _check_cancelled(cancellation_callback)
        _replace_model_directory(staging_directory, extract_directory)
        logging.info("Extracted to %s", extract_directory)
    finally:
        archive_path.unlink(missing_ok=True)
        if staging_directory.exists():
            shutil.rmtree(staging_directory)


def _replace_model_directory(staging_directory: Path, extract_directory: Path) -> None:
    # Keep the previous directory in a unique sibling until activation succeeds.
    backup = Path(
        tempfile.mkdtemp(
            prefix=f".{extract_directory.name}-backup-", dir=extract_directory.parent
        )
    )
    previous_directory = backup / "previous"
    try:
        if extract_directory.exists():
            extract_directory.replace(previous_directory)
        try:
            staging_directory.replace(extract_directory)
        except BaseException:
            if previous_directory.exists() and not extract_directory.exists():
                previous_directory.replace(extract_directory)
            raise
        shutil.rmtree(backup)
    finally:
        # A failed rollback leaves the previous model available for recovery.
        if backup.exists() and not previous_directory.exists():
            backup.rmdir()


def _install_birdnet(
    region: PackageRegion,
    bundle: ModelBundle,
    directory: Path,
    force: bool,
    progress_callback: ProgressCallback | None,
    cancellation_callback: CancellationCallback | None,
) -> None:
    from hawkears.core.model_modes import validate_birdnet_snapshot

    mapping = json.loads(
        package_resources(region).joinpath("data", "birdnet-mapping.json").read_bytes()
    )
    source = mapping["birdnet"]
    checkpoint, labels, terms = bundle.required_files
    if (source["checkpoint"], source["labels_file"], source["checkpoint_sha256"]) != (
        checkpoint,
        labels,
        bundle.sha256,
    ):
        raise ValueError("BirdNET release and packaged regional mapping disagree")

    def validate(path: Path) -> None:
        _check_cancelled(cancellation_callback)
        if _sha256(path / terms, cancellation_callback) != BIRDNET_TERMS_SHA256:
            raise ValueError(
                "BirdNET terms of use failed their SHA-256 integrity check"
            )
        validate_birdnet_snapshot(path / checkpoint, path / labels, mapping)
        _check_cancelled(cancellation_callback)

    if not force:
        try:
            validate(directory)
        except (OSError, ValueError):
            pass
        else:
            _report(progress_callback, "models-skipped", bundle.name)
            return

    directory.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix=f".{directory.name}-", dir=directory.parent
    ) as temporary:
        staging = Path(temporary)
        for name in (terms, labels, checkpoint):
            _check_cancelled(cancellation_callback)
            url = f"{bundle.url}/files/{urllib.parse.quote(name)}?download=1"
            _report(progress_callback, "models", url)
            logging.info("Downloading %s ...", url)
            _download_archive(
                url,
                staging / name,
                reporthook=_download_reporter(
                    url, progress_callback, cancellation_callback
                ),
            )
        _report(progress_callback, "validate", str(directory))
        validate(staging)
        _replace_model_directory(staging, directory)


def _download_archive(url: str, destination: Path, *, reporthook) -> None:
    """Use Windows certificate-chain validation for Windows downloads."""
    if sys.platform != "win32":
        urllib.request.urlretrieve(url, destination, reporthook=reporthook)
        return

    # Native validation can fetch missing intermediates and uses Windows-managed
    # trust, including organization certificates. Keep this context local rather
    # than replacing SSL behavior process-wide.
    import truststore

    context = truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    with urllib.request.urlopen(url, context=context) as response:
        size_header = response.headers.get("Content-Length")
        total = int(size_header) if size_header is not None else -1
        completed = 0
        reporthook(0, 1, total)
        with destination.open("wb") as output:
            while chunk := response.read(64 * 1024):
                output.write(chunk)
                completed += len(chunk)
                reporthook(completed, 1, total)
        if total >= 0 and completed < total:
            raise urllib.error.ContentTooShortError(
                f"Download incomplete: received {completed} of {total} bytes",
                None,
            )


def _extract_zip(
    archive_path: Path, destination: Path, *, overwrite: bool = True
) -> None:
    with zipfile.ZipFile(archive_path, "r") as archive:
        _extract_archive_members(archive, destination, overwrite=overwrite)


def _extract_archive_members(
    archive: zipfile.ZipFile,
    destination: Path,
    *,
    cancellation_callback: CancellationCallback | None = None,
    overwrite: bool = True,
) -> None:
    members = archive.infolist()
    names = [member.filename for member in members if member.filename]
    top_directories = {name.split("/")[0] for name in names}
    strip_prefix = (
        f"{next(iter(top_directories))}/" if len(top_directories) == 1 else ""
    )
    destination_resolved = destination.resolve()

    for member in members:
        _check_cancelled(cancellation_callback)
        relative = member.filename
        if strip_prefix and relative.startswith(strip_prefix):
            relative = relative[len(strip_prefix) :]
        if not relative:
            continue
        output_path = destination / relative
        if not output_path.resolve().is_relative_to(destination_resolved):
            raise ValueError(f"Archive member escapes destination: {member.filename}")
        if member.is_dir():
            output_path.mkdir(parents=True, exist_ok=True)
        else:
            if not overwrite and output_path.exists():
                continue
            output_path.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(member) as source, output_path.open("wb") as target:
                while block := source.read(1024 * 1024):
                    _check_cancelled(cancellation_callback)
                    target.write(block)


def _report(callback: ProgressCallback | None, stage: str, detail: str) -> None:
    if callback is not None:
        callback(InitializationProgress(stage, detail))


def _check_cancelled(callback: CancellationCallback | None) -> None:
    if callback is not None and callback():
        raise InitializationCancelled("HawkEars setup was cancelled.")


def _download_reporter(
    url: str,
    progress_callback: ProgressCallback | None,
    cancellation_callback: CancellationCallback | None,
):
    def report(block_count: int, block_size: int, total_size: int) -> None:
        _check_cancelled(cancellation_callback)
        completed = block_count * block_size
        total = total_size if total_size > 0 else None
        if total is not None:
            completed = min(completed, total)
        if progress_callback is not None:
            progress_callback(InitializationProgress("download", url, completed, total))

    return report


def _write_model_manifest(
    destination: Path,
    package_region: PackageRegion,
    bundle_paths: Mapping[str, Path],
    previous_manifest: dict | None = None,
) -> None:
    manifest_path = destination / "data" / "models.json"
    temporary_path = manifest_path.with_suffix(".json.tmp")
    previous_bundles = {}
    if (
        previous_manifest
        and previous_manifest.get("package_region", "canada") == package_region.name
    ):
        previous = previous_manifest.get("bundles")
        if isinstance(previous, dict):
            previous_bundles = previous
    manifest = {
        "format_version": 2,
        "package_region": package_region.name,
        "bundles": {
            **previous_bundles,
            **{
                bundle.name: {
                    "version": bundle.version,
                    "path": _stored_path(bundle_paths[bundle.name], destination),
                    "url": bundle.url,
                    "sha256": bundle.sha256,
                    **(
                        {"scopes": ["canada", "global"]}
                        if bundle.name == "birdcode"
                        else {}
                    ),
                }
                for bundle in package_region.bundles
            },
        },
    }
    temporary_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    temporary_path.replace(manifest_path)


def _bundle_paths(
    data_root: Path,
    package_region: PackageRegion,
    overrides: Mapping[str, Path | str] | None,
) -> dict[str, Path]:
    unknown = set(overrides or ()) - {bundle.name for bundle in package_region.bundles}
    if unknown:
        names = ", ".join(sorted(unknown))
        raise ValueError(f"Unknown model bundle checkpoint directories: {names}")

    configured_paths: dict[str, Path] = {}
    try:
        # Imported lazily to keep config loading independent of initialization.
        from hawkears.core.config_loader import get_config

        config = get_config(data_root=data_root)
        configured_paths = {
            bundle.name: Path(
                getattr(getattr(config, bundle.config_section), bundle.config_key)
            )
            for bundle in package_region.bundles
            if bundle.config_key is not None
        }
    except (AttributeError, TypeError, ValueError):
        # Structured defaults below remain usable while diagnosing bad local config.
        configured_paths = {}

    result: dict[str, Path] = {}
    for bundle in package_region.bundles:
        path = Path(
            (overrides or {}).get(
                bundle.name,
                configured_paths.get(bundle.name, bundle.default_directory),
            )
        )
        result[bundle.name] = path if path.is_absolute() else data_root / path
    return result


def _has_models(directory: Path) -> bool:
    return directory.is_dir() and any(
        item.is_file() and item.suffix.casefold() in {".ckpt", ".onnx"}
        for item in directory.iterdir()
    )


def _has_bundle_files(directory: Path, bundle: ModelBundle) -> bool:
    if bundle.name == "birdcode":
        try:
            validate_birdcode_bundle(directory)
        except ValueError:
            return False
    if bundle.required_files:
        return all((directory / name).is_file() for name in bundle.required_files)
    return _has_models(directory)


def _select_bundles(
    region: PackageRegion,
    models: str,
    archive: Path | None,
    digest: str | None,
) -> tuple[ModelBundle, ...]:
    if models not in {"hawkears", "birdcode", "birdnet", "both"}:
        raise ValueError(f"Invalid model selection: {models}")
    if models in {"hawkears", "birdnet"}:
        if archive is not None or digest is not None:
            raise ValueError(
                "BirdCODE archive options require --models birdcode or both."
            )
        if models == "birdnet":
            if region.birdnet_bundle is None:
                raise ValueError("No BirdNET release is configured")
            return (region.birdnet_bundle,)
        return region.bundles

    if archive is None:
        if digest is not None:
            raise ValueError("--birdcode-sha256 requires --birdcode-archive.")
        if region.birdcode_bundle is None:
            raise ValueError(
                "Use --birdcode-archive to install from a local BirdCODE release archive."
            )
        birdcode = replace(region.birdcode_bundle, required_files=BIRDCODE_BUNDLE_FILES)
    else:
        archive = archive.resolve()
        if not archive.is_file():
            raise ValueError(f"BirdCODE archive not found: {archive}")
        if digest is None:
            sidecar = archive.with_name(archive.name + ".sha256")
            if not sidecar.is_file():
                raise ValueError(
                    "Provide a BirdCODE .sha256 sidecar or --birdcode-sha256."
                )
            digest = next(iter(sidecar.read_text(encoding="utf-8").split()), "")
        if not re.fullmatch(r"[0-9a-fA-F]{64}", digest):
            raise ValueError(
                "BirdCODE archive SHA-256 must have 64 hexadecimal digits."
            )
        birdcode = ModelBundle(
            name="birdcode",
            default_directory=Path("data/ckpt-birdcode"),
            config_section="hawkears",
            config_key="birdcode_checkpoint",
            version=archive.stem,
            url=archive.as_uri(),
            sha256=digest.lower(),
            required_files=BIRDCODE_BUNDLE_FILES,
        )
    return (*region.bundles, birdcode) if models == "both" else (birdcode,)


def _read_model_manifest(data_root: Path) -> dict | None:
    path = data_root / "data" / "models.json"
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return None
    return value if isinstance(value, dict) else None


def _manifest_bundle_is_current(
    manifest: dict,
    bundle: ModelBundle,
    directory: Path,
    data_root: Path,
) -> bool:
    if manifest.get("package_region", "canada") != default_package_region().name:
        return False
    bundles = manifest.get("bundles")
    if not isinstance(bundles, dict):
        return False
    installed = bundles.get(bundle.name)
    if not isinstance(installed, dict) or installed.get("version") != bundle.version:
        return False
    if bundle.required_files and installed.get("sha256") != bundle.sha256:
        return False
    stored_path = installed.get("path")
    if stored_path is None:  # Version 1 used the default directories.
        expected_path = data_root / bundle.default_directory
    else:
        expected_path = Path(stored_path)
        if not expected_path.is_absolute():
            expected_path = data_root / expected_path
    return expected_path.absolute() == directory.absolute()


def _stored_path(path: Path, data_root: Path) -> str:
    absolute_path = path.absolute()
    try:
        return absolute_path.relative_to(data_root.absolute()).as_posix()
    except ValueError:
        return str(absolute_path)


def _sha256(path: Path, cancellation_callback: CancellationCallback | None) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(1024 * 1024):
            _check_cancelled(cancellation_callback)
            digest.update(block)
    return digest.hexdigest()


def _format_bytes(value: int) -> str:
    amount = float(value)
    for unit in ("bytes", "KB", "MB", "GB", "TB"):
        if amount < 1024 or unit == "TB":
            if unit == "bytes":
                return f"{int(amount)} bytes"
            return f"{amount:.1f} {unit}"
        amount /= 1024
    raise AssertionError("unreachable")
