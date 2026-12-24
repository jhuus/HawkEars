#!/usr/bin/env python3

import logging
from copy import deepcopy
from pathlib import Path
from typing import Optional, cast

import numpy as np
from britekit import Audio
from omegaconf import OmegaConf

from hawkears.core.class_manager import ClassManager
from hawkears.core.config import HawkEarsBaseConfig
from hawkears.core.config_loader import load_auxiliary_config, resolve_config_paths
from hawkears.core.occurrence_manager import OccurrenceManager
from hawkears.core.worker_models import Predictor

from .rules import LOW_BAND_MINIMUM, uses_hawkears


def selected_grouse(class_mgr: ClassManager):
    """Use embedded codes after resolving include, exclude and taxonomy settings."""
    return [
        info
        for info in class_mgr.included_classes()
        if info.model_code in LOW_BAND_MINIMUM
    ]


class LowBandHeuristics:
    """
    Handler for the low-band model used to detect RUGR drumming and SPGR wing claps.
    """

    def __init__(
        self,
        cfg: HawkEarsBaseConfig,
        class_mgr: ClassManager,
        occur_mgr: OccurrenceManager,
        audio: Audio | None,
        device: str,
        *,
        defer_predictor=False,
    ):
        self.enabled = False
        if not uses_hawkears(cfg) or not cfg.hawkears.low_band_classifier:
            return
        selected = selected_grouse(class_mgr)
        if not selected:
            return

        self.enabled = True
        self.cfg = self._init_config(cfg)
        if not self.enabled:
            return

        if not self.cfg.hawkears.low_band_classifier:
            self.enabled = False
            return

        folder = Path(self.cfg.misc.ckpt_folder)
        if not any(folder.glob("*.ckpt")):
            logging.warning(
                "Low-band checkpoints not found in %s; skipping low-band heuristic.",
                folder,
            )
            self.enabled = False
            return

        # Get indexes of RUGR and SPGR in low-band and main models
        # Taxonomy overrides are keyed to the main model's embedded codes. The
        # low-band classifier is an internal score source with a different class
        # set, so public taxonomy must not be applied to it.
        low_band_class_mgr = ClassManager(self.cfg, apply_taxonomy=False)
        self.class_indexes = []
        for main_info in selected:
            low_band_info = low_band_class_mgr.class_info_by_code(main_info.model_code)
            if low_band_info is None:
                logging.error("%s missing from low-band model.", main_info.model_code)
                continue
            self.class_indexes.append(
                (
                    low_band_info.index,
                    main_info.index,
                    LOW_BAND_MINIMUM[main_info.model_code],
                )
            )

        logging.debug(f"LowBandHeuristics::__init__ {self.class_indexes=}")

        if len(self.class_indexes) == 0:
            self.enabled = False
            return

        self.device = device
        self.predictor = None
        self.cache_indexes = [
            (
                low_band_class_mgr.class_info_by_code(code).index
                if low_band_class_mgr.class_info_by_code(code)
                else None
            )
            for code in ("RUGR", "SPGR")
        ]
        if not defer_predictor:
            self.predictor = Predictor(self.cfg.misc.ckpt_folder, device, self.cfg)

        self.shared_audio = audio is not None
        if audio is not None and self.predictor is not None:
            self.predictor.audio = audio

    def __call__(
        self,
        recording_path: str,
        frame_map: Optional[np.ndarray],
        start_seconds: float,
        *,
        coverage: np.ndarray | None = None,
    ):
        """
        Use the low-band model to get a frame map for the given recording.
        Then update the input frame map using the max score for RUGR and SPGR.
        """
        assert frame_map is not None
        if not self.enabled:
            return

        scores = self.predict(recording_path, start_seconds)
        if scores is not None:
            self.apply(frame_map, scores, coverage)

    def predict(self, recording_path, start_seconds, audio=None):
        if self.predictor is None:
            self.predictor = Predictor(self.cfg.misc.ckpt_folder, self.device, self.cfg)
        if audio is not None:
            self.predictor.audio = audio
            self.shared_audio = True
        if self.shared_audio:
            # Resample with the checkpoint settings resolved by Predictor.
            # The inherited main-model config can enable dB conversion here.
            self.predictor.audio.set_config(self.predictor.cfg)
        _, low_band_frame_map, _ = self.predictor.get_recording_scores(
            recording_path, start_seconds, use_loaded_audio=self.shared_audio
        )
        if low_band_frame_map is None:
            logging.warning(
                "No low-band predictions for %s; using main model scores",
                recording_path,
            )
            return

        return low_band_frame_map

    def cache_scores(self, recording_path, start_seconds, audio):
        scores = self.predict(recording_path, start_seconds, audio)
        if scores is None:
            return None
        return np.column_stack(
            [
                (
                    scores[:, index]
                    if index is not None
                    else np.zeros(len(scores), dtype=scores.dtype)
                )
                for index in self.cache_indexes
            ]
        )

    def apply(self, frame_map, low_band_frame_map, coverage, *, cached=False):
        # Use the common time span because the models can differ by a frame
        # or two. The species minimum gates only the auxiliary contribution.
        # The merge can raise a main-model score or leave it unchanged.
        num_frames = min(frame_map.shape[0], low_band_frame_map.shape[0])
        for from_idx, to_idx, minimum in self.class_indexes:
            if cached:
                # Cached columns are always [RUGR, SPGR], regardless of the
                # auxiliary checkpoint's class order or current selection.
                from_idx = self.cache_indexes.index(from_idx)
            assert (
                to_idx < frame_map.shape[1] and from_idx < low_band_frame_map.shape[1]
            )
            low_band_scores = low_band_frame_map[:num_frames, from_idx]
            target_scores = frame_map[:num_frames, to_idx]
            merge = low_band_scores >= minimum
            if coverage is not None:
                merge &= coverage[:num_frames, to_idx]
            np.maximum(
                target_scores,
                low_band_scores,
                out=target_scores,
                where=merge,
            )

    def _init_config(self, cfg: HawkEarsBaseConfig):
        """Create low-band model config object from main config object."""
        low_band_cfg = deepcopy(cfg)
        low_band_cfg.misc.ckpt_folder = cfg.hawkears.low_band_ckpt_folder

        data_root = Path(cfg.hawkears.occurrence_pickle).parent.parent
        yaml_cfg = load_auxiliary_config("low_band.yaml", data_root=data_root)
        if yaml_cfg is None:
            logging.error("File low_band.yaml not found. Skipping low-band classifier.")
            self.enabled = False
            return cfg

        low_band_cfg = cast(
            HawkEarsBaseConfig,
            OmegaConf.merge(low_band_cfg, OmegaConf.create(yaml_cfg)),
        )
        resolve_config_paths(low_band_cfg, data_root=data_root)

        return low_band_cfg
