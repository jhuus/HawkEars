#!/usr/bin/env python3
from typing import Optional

import numpy as np
from britekit import Audio

from hawkears.core.class_manager import ClassManager
from hawkears.core.config import HawkEarsBaseConfig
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
        self.class_indexes = []
        self.class_codes = []  # handy for debugging
        for info in class_mgr.included_classes():
            if info.include and info.model_code not in rules.BOOST_EXEMPT:
                self.class_indexes.append(info.index)
                self.class_codes.append(info.model_code)

    def __call__(
        self,
        recording_path: str,
        frame_map: Optional[np.ndarray],
        start_seconds: float,
    ):
        if frame_map is None:
            return

        for index in self.class_indexes:
            scores = frame_map[:, index]
            hi_mask = scores > rules.CONFIRMATION_SCORE
            if hi_mask.sum() >= rules.CONFIRMATION_FRAMES:
                boost_mask = scores > rules.BOOST_ABOVE
                scores[boost_mask] **= rules.BOOST_EXPONENT
