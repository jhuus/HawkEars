#!/usr/bin/env python3

from typing import Optional

import numpy as np
from britekit import Audio

from hawkears.core.class_manager import ClassManager
from hawkears.core.config import HawkEarsBaseConfig
from hawkears.core.occurrence_manager import OccurrenceManager

from .rules import PENALTY_BASE, uses_hawkears


class LowerScoreHeuristics:
    """
    Handler to lower scores of common false positive species.
    """

    def __init__(
        self,
        cfg: HawkEarsBaseConfig,
        class_mgr: ClassManager,
        occur_mgr: OccurrenceManager,
        audio: Audio | None,
        device: str,
    ):
        self.cfg = cfg
        self.class_mgr = class_mgr
        self.occur_mgr = occur_mgr

        self.class_indexes = []
        self.class_codes = []  # useful for debugging
        self.base_values = []
        if not uses_hawkears(cfg):
            return
        for code, base in PENALTY_BASE.items():
            info = self.class_mgr.class_info_by_code(code)
            if info is None or not info.include:
                continue  # omitted from output anyway

            self.class_indexes.append(info.index)
            self.class_codes.append(code)
            self.base_values.append(base)

    def __call__(
        self,
        recording_path: str,
        frame_map: Optional[np.ndarray],
        start_seconds: float,
    ):
        if frame_map is None:
            return

        # Raising a score between 0 and 1 to a power above 1 lowers it.
        # The cubic term fades near 1, leaving the species-specific base.
        for i, index in enumerate(self.class_indexes):
            scores = frame_map[:, index]
            base_value = self.base_values[i]
            exponent = base_value + (1 - scores) ** 3.0
            frame_map[:, index] = scores**exponent
