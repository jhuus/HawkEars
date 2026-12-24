#!/usr/bin/env python3
from typing import Optional

import numpy as np
from britekit import Audio
from scipy.ndimage import maximum_filter1d

from hawkears.core.class_manager import ClassManager
from hawkears.core.config import HawkEarsBaseConfig
from hawkears.core.model_modes import parse_model_mode
from hawkears.core.occurrence_manager import OccurrenceManager

from . import rules


class BoostScoreHeuristics:
    """
    Handler to boost scores when presence is confirmed.
    """

    def __init__(
        self,
        cfg: HawkEarsBaseConfig,
        class_mgr: ClassManager,
        occur_mgr: OccurrenceManager,
        audio: Audio | None,
        device: str,
    ):
        self.radius = round(rules.BOOST_RADIUS_SECONDS * cfg.train.sed_fps)
        self.class_indexes = []
        self.class_codes = []  # handy for debugging
        families = parse_model_mode(cfg.hawkears.model_mode)
        self.boost_above = (
            rules.HE_BN_BOOST_ABOVE
            if families == ("hawkears", "birdnet")
            else rules.BOOST_ABOVE
        )
        if "hawkears" not in families:
            return
        excluded = rules.BOOST_EXEMPT | rules.BACKGROUND_CLASSES
        for info in class_mgr.included_classes():
            if info.include and info.model_code not in excluded:
                self.class_indexes.append(info.index)
                self.class_codes.append(info.model_code)

    def __call__(
        self,
        recording_path: str,
        frame_map: Optional[np.ndarray],
        start_seconds: float,
    ):
        if frame_map is None or not len(frame_map):
            return

        for index in self.class_indexes:
            scores = frame_map[:, index]
            hi_mask = scores > rules.CONFIRMATION_SCORE
            # The qualifying frames can come from several separate calls.
            if hi_mask.sum() >= rules.CONFIRMATION_FRAMES:
                # Confirmation is recording-wide, but only the original strong
                # frames can anchor a boost. Newly boosted frames cannot spread it.
                nearby = maximum_filter1d(hi_mask, 2 * self.radius + 1, mode="constant")
                boost_mask = nearby & (scores > self.boost_above)
                scores[boost_mask] **= rules.BOOST_EXPONENT
