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
    ):
        super().__init__()
        self.cfg = cfg
        self.class_mgr = class_mgr
        self.device = get_device()

        self.low_band = LowBandHeuristics(cfg, class_mgr, occur_mgr, audio, self.device)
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
        self.soundalike(recording_path, frame_map, start_seconds, coverage=coverage)
        self.boost(recording_path, frame_map, start_seconds)
        self.lower(recording_path, frame_map, start_seconds)
