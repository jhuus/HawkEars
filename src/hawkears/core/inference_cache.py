"""Resolve the score-producing inputs independently of label and filter settings."""

from importlib.util import find_spec
from pathlib import Path

from britekit import util

from hawkears.core.package_regions import SONGS_ONLY_DIRECTORY
from hawkears.core.config_loader import load_auxiliary_config
from hawkears.core.frame_cache import (
    CacheConfig,
    FrameCache,
    checkpoint_identity,
    _digest,
)
from hawkears.core.model_modes import BIRDNET_OVERLAP_POOLING
from hawkears.core.worker_models import main_model_options


def _models(directory, count, backend):
    folder = Path(directory)
    checkpoints = sorted(folder.glob("*.ckpt"))
    files = checkpoints[:count]
    if backend == "openvino":
        files = checkpoints[:1] + sorted(folder.glob("*.onnx"))[:count]
    elif backend == "coreml":
        files = files + [
            item
            for path in files
            for item in sorted(path.with_suffix(".mlpackage").rglob("*"))
            if item.is_file()
        ]
    return [checkpoint_identity(path) for path in files]


def _hawkears_backend(cfg, device):
    if cfg.infer.coreml:
        return "coreml", {
            "coreml_compute_units": cfg.infer.coreml_compute_units,
            "coreml_block_size": cfg.infer.coreml_block_size,
        }
    if device == "cpu" and find_spec("openvino") is not None:
        return "openvino", {"openvino_block_size": cfg.infer.openvino_block_size}
    return device, {}


def create_cache(analyzer, root, start_seconds):
    cfg = analyzer.cfg
    settings = cfg.hawkears
    families = analyzer.model_families
    checkpoints = {}
    mappings = {}
    calibration = dict(analyzer._external_platt)
    device = util.get_device()
    inference = {
        "backends": {family: device for family in families},
        "audio": util.cfg_to_pure(cfg.audio),
        **{
            key: getattr(cfg.infer, key, None)
            for key in (
                "autocast",
                "audio_power",
                "staggered_hop_seconds",
                "overlap",
                "scaling_coefficient",
                "scaling_intercept",
                "block_size",
            )
        },
    }
    count = 0
    if "hawkears" in families:
        backend, options = _hawkears_backend(cfg, device)
        inference["backends"]["hawkears"] = backend
        inference.update(options)
        inference["hawkears_preprocessing"] = main_model_options(cfg)
        count = cfg.infer.max_models or 0
        checkpoints["hawkears"] = _models(cfg.misc.ckpt_folder, count, backend)
        calibration["hawkears"] = analyzer._hawk_platt
        if analyzer.global_catalog:
            mappings["hawkears"] = _digest(analyzer.global_catalog.hawkears)
    if "birdnet" in families:
        # prepare_birdnet already checked the model and labels against these hashes.
        mapping = analyzer._birdnet_snapshot[1]
        checkpoints["birdnet"] = mapping["birdnet"]
        mappings["birdnet"] = _digest(mapping)
        inference["birdnet_batch_size"] = settings.birdnet_batch_size
        inference["birdnet_overlap_seconds"] = settings.birdnet_overlap_seconds
        inference["birdnet_overlap_pooling"] = BIRDNET_OVERLAP_POOLING
    if "birdcode" in families:
        inference["birdcode_batch_size"] = settings.birdcode_batch_size
        directory = Path(settings.birdcode_checkpoint)
        checkpoints["birdcode"] = [
            checkpoint_identity(directory / path)
            for path in (
                "config.json",
                "checkpoint/best_model.pt",
                "checkpoint/labels.txt",
            )
        ]
        mappings["birdcode"] = _digest(analyzer._birdcode_mapping)
    low_codes = ()
    # External-only modes never produce auxiliary scores. Keep the same
    # HawkEars cache identity when a YAML override bypasses postprocessing.
    if (
        not analyzer.global_catalog
        and "hawkears" in families
        and settings.low_band_classifier
    ):
        low_codes = ("RUGR", "SPGR")
        checkpoints["low_band"] = _models(settings.low_band_ckpt_folder, None, backend)
        auxiliary = load_auxiliary_config(
            "low_band.yaml", data_root=Path(settings.occurrence_pickle).parent.parent
        )
        inference["low_band"] = util.cfg_to_pure(auxiliary)

    return FrameCache(
        root,
        CacheConfig(
            scope="global" if analyzer.global_catalog else "canada",
            model_mode=analyzer.model_mode,
            model_count=count,
            checkpoints=checkpoints,
            class_codes=tuple(c.model_code for c in analyzer.class_mgr.all_classes()),
            frame_rate=cfg.train.sed_fps,
            weights=analyzer._weight_overrides,
            calibration=calibration,
            mappings=mappings,
            inference=inference,
            start_seconds=float(start_seconds),
            low_band_codes=low_codes,
        ),
    )


def create_song_cache(cache: FrameCache, data_root: Path, cfg):
    from hawkears.core.frame_cache import SongCache
    from hawkears.core.songs_only import song_thresholds

    # Song filtering uses a HawkEars model even in BirdCODE/BirdNET-only runs.
    backend, options = _hawkears_backend(cfg, util.get_device())

    def identity():
        folder = data_root / SONGS_ONLY_DIRECTORY
        return {"backend": backend, **options, "models": _models(folder, None, backend)}

    return SongCache(cache, tuple(song_thresholds()), identity)
