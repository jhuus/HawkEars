"""Check selected model assets and target coverage without starting inference."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from inspect import signature
import json
import sys
from pathlib import Path

from britekit.core.exceptions import InferenceError

from hawkears.core.class_manager import ClassManager
from hawkears.core.config_loader import get_config
from hawkears.core.global_scope import GlobalCatalog, full_checkpoint
from hawkears.core.model_modes import (
    load_weight_overrides,
    parse_model_mode,
    prepare_birdnet,
    regional_birdcode_mapping,
    regional_birdnet_mapping,
    regional_class_rows,
    supported_codes,
)
from hawkears.gui.database.records import Species, validate_scope


@dataclass(frozen=True)
class ModelCheck:
    unsupported: tuple[Species, ...] = ()
    missing: frozenset[str] = frozenset()
    runtime_error: str = ""
    error: str = ""

    @property
    def ready(self) -> bool:
        return not (
            self.unsupported or self.missing or self.runtime_error or self.error
        )


def birdcode_runtime_error(scope: str) -> str:
    """Check the actual patched API, including editable and frozen installations."""
    try:
        from sound_event_detection.models import FrameDetector
        from sound_event_detection.models.frame_detector import (
            create_detector_from_config,
        )

        loader = (
            FrameDetector.from_checkpoint_dir
            if scope == "global"
            else create_detector_from_config
        )
        if "backbone_config_path" not in signature(loader).parameters:
            return "Missing local ConvNeXt configuration support."
        # librosa's kaiser_best path needs the filter data as well as the
        # Python module. The Windows build bundles these separately.
        import resampy

        resampy.filters.get_filter("kaiser_best")
    except Exception as exc:
        return str(exc) or type(exc).__name__
    return ""


def birdcode_runtime_help(root: Path) -> str:
    """Nuitka and frozen apps ship the loader and cannot repair it via pip."""
    from PySide6.QtCore import QCoreApplication

    tr = QCoreApplication.translate
    if getattr(sys, "frozen", False) or "__compiled__" in globals():
        return tr(
            "BirdCODE",
            "Repair or reinstall the HawkEars application to restore the bundled BirdCODE runtime.",
        )
    return tr(
        "BirdCODE",
        "In the virtual environment used by HawkEars, run the following commands and restart the app.\n"
        'hawkears init --models birdcode --dest "%1"\n'
        'python -m pip install "resampy>=0.4.3,<0.5"',
    ).replace("%1", str(root))


def _checkpoint_rows(folder: Path, count: int, openvino: bool):
    """Read only metadata. Do not construct models or allocate their tensors."""
    import torch

    paths = sorted(folder.glob("*.ckpt"))
    if not paths:
        return None
    if openvino:
        models = sorted(folder.glob("*.onnx"))[:count]
        if not models or any(not path.stat().st_size for path in models):
            return None
        # The first checkpoint supplies the CLI catalog. Validate the selected
        # ONNX companions against it as well.
        paths = list(
            dict.fromkeys([paths[0], *(p.with_suffix(".ckpt") for p in models)])
        )
        if not all(path.is_file() for path in paths):
            return None
    else:
        paths = paths[:count]
    rows = None
    for path in paths:
        metadata = torch.load(path, map_location="meta", weights_only=True)[
            "hyper_parameters"
        ]
        current = list(
            zip(
                metadata["train_class_names"],
                metadata["train_class_codes"],
                metadata["train_class_alt_names"],
                metadata["train_class_alt_codes"],
                strict=True,
            )
        )
        if not current or (rows is not None and rows != current):
            raise ValueError(f"Inconsistent HawkEars class metadata in {path.name}")
        rows = current
    return rows


def _birdcode_available(directory: Path, mapping: dict, scope: str) -> bool:
    if mapping.get("format_version") != 1:
        raise ValueError("Unsupported BirdCODE mapping format")
    if scope == "global":
        try:
            directory = full_checkpoint(directory, mapping["birdcode"]["labels_sha256"])
        except InferenceError:
            return False
    files = (
        "checkpoint/best_model.pt",
        "checkpoint/labels.txt",
        "config.json",
        "convnext-config.json",
    )
    if not all(
        (directory / name).is_file() and (directory / name).stat().st_size
        for name in files
    ):
        return False
    labels = (
        (directory / "checkpoint/labels.txt").read_text(encoding="utf-8").splitlines()
    )
    try:
        config = json.loads((directory / "config.json").read_bytes())
    except ValueError:
        return False
    required = {
        label
        for entry in mapping["classes"].values()
        if entry["enabled"]
        for label in entry["labels"]
    }
    return config.get("labels") == labels and required.issubset(labels)


def check_models(
    data_root: Path,
    settings: Mapping[str, object],
    species: Sequence[Species],
    *,
    openvino: bool,
    preview: bool = False,
) -> ModelCheck:
    """Run on a worker thread. Model checks can read large files and import PyTorch."""
    scope = validate_scope(settings.get("scope", "canada"))
    families = parse_model_mode(str(settings.get("model_mode", "hawkears")))
    cfg = get_config(data_root=data_root)
    catalog = GlobalCatalog() if scope == "global" else None
    missing: set[str] = set()
    runtime_error = ""
    errors: list[str] = []
    birdcode = None
    birdnet_codes: set[str] = set()
    if "birdcode" in families:
        birdcode = (
            catalog.mapping("birdcode") if catalog else regional_birdcode_mapping(cfg)
        )
        if not preview:
            if not _birdcode_available(
                Path(cfg.hawkears.birdcode_checkpoint), birdcode, scope
            ):
                missing.add("birdcode")
            runtime_error = birdcode_runtime_error(scope)
    if "birdnet" in families:
        mapping = (
            catalog.birdnet_mapping() if catalog else regional_birdnet_mapping(cfg)
        )
        if preview:
            # The picker can preview optional models before the user installs them.
            birdnet_codes = {
                code for code, entry in mapping["classes"].items() if entry["enabled"]
            }
        else:
            try:
                birdnet_codes = set(prepare_birdnet(cfg, mapping)[3])
            except (InferenceError, ValueError) as exc:
                missing.add("birdnet")
                # A first install has no snapshot yet. Preserve diagnostics
                # for corrupt snapshots and permission failures.
                if not isinstance(exc.__cause__, FileNotFoundError):
                    errors.append(str(exc))
    rows = None
    if "hawkears" in families:
        rows = _checkpoint_rows(
            Path(cfg.misc.ckpt_folder),
            int(str(settings.get("max_models", 4))),
            openvino,
        )
        if not rows:
            missing.add("hawkears")
    if missing:
        return ModelCheck(
            missing=frozenset(missing),
            runtime_error=runtime_error,
            error="\n".join(errors),
        )

    if not species:
        return ModelCheck(runtime_error=runtime_error)

    # Match the labels passed to analyze(). In Canada a combined run uses the
    # installed HE classes, while external-only runs use the regional CSV.
    if catalog:
        codes = [
            item.canonical_key.removeprefix("birdnet:") if item.canonical_key else ""
            for item in species
        ]
    else:
        manager = ClassManager(cfg, (), class_rows=rows or regional_class_rows(cfg))
        codes = []
        for item in species:
            info = manager.class_info_by_name(item.class_name or item.common_name)
            codes.append(info.model_code if info else "")
    supported = supported_codes(
        families,
        set(codes) - {""},
        load_weight_overrides(cfg, families, scope=scope),
        hawkears_codes=[row[1] for row in rows or ()],
        birdcode_mapping=birdcode,
        birdnet_codes=birdnet_codes,
        global_catalog=catalog,
    )
    return ModelCheck(
        unsupported=tuple(
            item
            for item, code in zip(species, codes, strict=True)
            if code not in supported
        ),
        runtime_error=runtime_error,
    )
