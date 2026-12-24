#!/usr/bin/env python3

import numpy as np
from scipy.ndimage import maximum_filter1d

from hawkears.core.class_manager import ClassManager
from hawkears.core.config import HawkEarsBaseConfig

from . import rules


class SoundAlikeHeuristics:
    """
    Handler for groups of species that sound alike.
    """

    def __init__(
        self,
        cfg: HawkEarsBaseConfig,
        class_mgr: ClassManager,
    ):
        self.cfg = cfg
        self.fps = cfg.train.sed_fps
        self.targets = {}
        if rules.uses_hawkears(cfg):
            for target, source in rules.ACOUSTIC_PAIRS.items():
                bird = class_mgr.class_info_by_code(target)
                competitor = class_mgr.class_info_by_code(source)
                if bird is not None and bird.include and competitor is not None:
                    self.targets[target] = (bird.index, competitor.index)

    def acoustic(self, frame_map):
        """Only remove locally explained evidence. A separate call can survive."""
        for code, (index, source) in self.targets.items():
            scores = frame_map[:, index]
            peak = scores.max()
            if peak < max(self.cfg.infer.min_score, rules.ACOUSTIC_FLOOR):
                continue
            other = frame_map[:, source]
            if code == "SWTH":
                self._peepers(scores, other)
                continue

            if peak >= rules.STRONG or other.max() < rules.ACOUSTIC_FLOOR:
                continue
            radius = round(rules.WTSP_RADIUS_SECONDS * self.fps)
            # The models can place the same sound a few frames apart.
            # Compare each target frame with the best nearby WTSP score.
            near = maximum_filter1d(other, 2 * radius + 1, mode="constant")
            active = scores >= rules.ACOUSTIC_FLOOR
            covered = active & (near >= rules.ACOUSTIC_FLOOR)
            if (
                np.count_nonzero(active & ~covered)
                >= rules.WTSP_INDEPENDENT_SECONDS * self.fps
            ):
                continue
            if covered.sum() < rules.WTSP_MIN_OVERLAP * active.sum():
                continue
            if code == "VATH":
                # WTSP must also win locally. The hawk confusion often has
                # lower WTSP scores, so only the overlap test applies there.
                covered &= (near >= rules.STRONG) & (
                    near >= scores + rules.DOMINANCE_MARGIN
                )
            scores[covered] = 0

    def _peepers(self, scores, other):
        high = other >= rules.ACOUSTIC_FLOOR
        minimum = round(rules.PEEPER_MIN_SECONDS * self.fps)
        if high.sum() < minimum:
            return
        radius = round(rules.PEEPER_RADIUS_SECONDS * self.fps)
        # Count Spring Peeper frames in a window centered on each potential
        # Swainson's Thrush frame. The required duration can be intermittent.
        counts = np.convolve(high, np.ones(2 * radius + 1), mode="full")
        nearby = counts[radius : radius + len(scores)] >= minimum
        scores[nearby & (scores >= rules.ACOUSTIC_FLOOR)] = 0
