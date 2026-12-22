#!/usr/bin/env python3

from britekit import Audio
from britekit.core.util import get_device

from hawkears.core.class_manager import ClassManager
from hawkears.core.config import HawkEarsBaseConfig
from hawkears.core.occurrence_manager import OccurrenceManager
from hawkears.heuristics.base import HeuristicsManager
from hawkears.heuristics.canada.boost_scores import BoostScoreHeuristics
from hawkears.heuristics.canada.low_band import LowBandHeuristics
from hawkears.heuristics.canada.lower_scores import LowerScoreHeuristics
from hawkears.heuristics.canada.soundalike import SoundAlikeHeuristics

from typing import Optional
import numpy as np


class CanadaHeuristicsManager(HeuristicsManager):
    """Special logic for some Canadian species."""

    def __init__(
        self,
        cfg: HawkEarsBaseConfig,
        class_mgr: ClassManager,
        occur_mgr: OccurrenceManager,
        audio: Audio | None,
        *,
        cache=False,
    ):
        super().__init__()
        self.cfg = cfg
        self.class_mgr = class_mgr
        self.device = get_device()

        self.low_band = LowBandHeuristics(
            cfg, class_mgr, occur_mgr, audio, self.device, defer_predictor=cache
        )
        self.soundalike = SoundAlikeHeuristics(
            cfg, class_mgr, occur_mgr, audio, self.device
        )
        self.boost = BoostScoreHeuristics(cfg, class_mgr, occur_mgr, audio, self.device)
        self.lower = LowerScoreHeuristics(cfg, class_mgr, occur_mgr, audio, self.device)

    def process_recording(
        self,
        recording_path: str,
        frame_map: Optional[np.ndarray],
        start_seconds: float,
    ):
        self.process_recording_with_coverage(
            recording_path, frame_map, start_seconds, None
        )

    def process_recording_with_coverage(
        self,
        recording_path: str,
        frame_map: Optional[np.ndarray],
        start_seconds: float,
        coverage: np.ndarray | None,
    ):
        if frame_map is None or not len(frame_map):
            return

        # The sequence matters: add low-band evidence before checking soundalikes.
        self.low_band(recording_path, frame_map, start_seconds, coverage=coverage)
        self.process_remaining(recording_path, frame_map, start_seconds, coverage)

    def populate_low_band(
        self, data, recording_path, start_seconds, audio, uses_hawkears
    ):
        """Compute both grouse columns only when at least one is requested."""
        if not self.low_band.enabled or data.low_band is not None:
            return False
        if uses_hawkears and audio is None:
            # Reproduce the shared-audio resampling path on a main-cache hit.
            audio = Audio(cfg=self.cfg)
            audio.use_sparse_mel = True
            audio.load(recording_path)
            if audio.signal is None:
                return False
        data.low_band = self.low_band.cache_scores(recording_path, start_seconds, audio)
        return data.low_band is not None

    def process_cached(self, recording_path, data, start_seconds):
        if self.low_band.enabled and data.low_band is not None:
            self.low_band.apply(data.scores, data.low_band, data.coverage, cached=True)
        self.process_remaining(
            recording_path, data.scores, start_seconds, data.coverage
        )

    def process_remaining(self, recording_path, frame_map, start_seconds, coverage):
        self.soundalike(recording_path, frame_map, start_seconds, coverage=coverage)
        self.boost(recording_path, frame_map, start_seconds)
        self.lower(recording_path, frame_map, start_seconds)
