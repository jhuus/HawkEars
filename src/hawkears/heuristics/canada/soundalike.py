#!/usr/bin/env python3

import numpy as np
from scipy.ndimage import maximum_filter1d

from hawkears.core.class_manager import ClassManager
from hawkears.core.config import HawkEarsBaseConfig

from . import rules


def _runs(mask, min_frames=1):
    """Half-open intervals of consecutive true frames, including either edge."""
    edges = np.flatnonzero(np.diff(mask, prepend=False, append=False))
    runs = edges.reshape(-1, 2)
    return runs[runs[:, 1] - runs[:, 0] >= min_frames]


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
            other = frame_map[:, source]
            if code == "FLOW":
                if peak >= rules.FLOW_SUPPORT:
                    self._mourning_doves(scores, other)
                continue
            if code in ("VIRA", "AMBI"):
                # Judge each call separately, even in a recording containing
                # a high-confidence detection of the same species elsewhere.
                if peak >= rules.WEAK_ACTIVE:
                    self._marsh_calls(code, scores, other)
                continue
            if peak < max(self.cfg.infer.min_score, rules.ACOUSTIC_FLOOR):
                continue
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
            elif code == "BWHA":
                # A sparrow near one end can cover the whole hawk call after
                # dilation. Look for a quiet stretch in the original WTSP scores.
                for start, end in _runs(
                    scores >= rules.BWHA_SUPPORT, rules.BWHA_MIN_SECONDS * self.fps
                ):
                    quiet = other[start:end] < rules.ACOUSTIC_FLOOR
                    if len(_runs(quiet, rules.BWHA_CLEAR_SECONDS * self.fps)):
                        covered[start:end] = False
            scores[covered] = 0

    def _mourning_doves(self, owl, dove):
        # Require repeated, unambiguous dove evidence before accepting even
        # weak local dove scores. The same coo can score much higher as FLOW.
        evidence = np.flatnonzero(
            (dove >= rules.FLOW_MODO_MIN) & (owl < rules.FLOW_MAX_AT_MODO)
        )
        spacing = round(rules.FLOW_MODO_SPACING_SECONDS * self.fps)
        pos = 0
        for _ in range(rules.FLOW_MODO_COUNT - 1):
            if pos == len(evidence):
                return
            pos = np.searchsorted(evidence, evidence[pos] + spacing)
        if pos == len(evidence):
            return

        # Protect each strong owl phrase independently, even if another
        # phrase in this recording can be explained by a dove.
        radius = round(rules.FLOW_MODO_RADIUS_SECONDS * self.fps)
        for start, end in _runs(owl >= rules.FLOW_SUPPORT):
            if owl[start:end].max() >= rules.FLOW_PROTECT:
                continue
            nearby = dove[max(0, start - radius) : end + radius]
            if nearby.max() >= rules.FLOW_MODO_LOCAL:
                owl[start:end] = 0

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
        # A chorus can continue between genuine thrush calls. Protect only
        # repeated phrases that stand out while the peeper score is low.
        runs = _runs(
            (scores >= rules.WEAK_ACTIVE) & ~high, rules.SWTH_MIN_SECONDS * self.fps
        )
        if len(runs) >= 2:
            starts = runs[:, 0]
            lo, hi = rules.SWTH_REPEAT_SECONDS

            def has_partner(first, last):
                # Search sorted starts in both directions, without comparing
                # every pair of calls in a long recording.
                return np.searchsorted(
                    starts, starts + first * self.fps
                ) < np.searchsorted(starts, starts + last * self.fps, side="right")

            repeated = has_partner(lo, hi) | has_partner(-hi, -lo)
            for start, end in runs[repeated]:
                nearby[start:end] = False
        scores[nearby & (scores >= rules.ACOUSTIC_FLOOR)] = 0

    def _marsh_calls(self, code, scores, other):
        """Discount brief, moderate runs only where the competing sound occurs."""
        rail = code == "VIRA"
        minimum = rules.VIRA_RWBL_MIN if rail else rules.AMBI_PEEPER_MIN
        if other.max() < minimum:
            return
        # Blackbird pink notes must overlap the rail. For bitterns, look for
        # a nearby peeper chorus even if the frog score dips during the call.
        radius = 0 if rail else round(rules.AMBI_PEEPER_RADIUS_SECONDS * self.fps)
        discount = rules.WEAK_DISCOUNT if rail else rules.AMBI_DISCOUNT
        for start, end in _runs(scores >= rules.ACOUSTIC_FLOOR):
            if end - start >= rules.MARSH_SHORT_SECONDS * self.fps:
                continue
            # A rail phrase cut off by the recording may only appear short.
            if rail and (start == 0 or end == len(scores)):
                continue
            call = scores[start:end]
            if not rules.WEAK_ACTIVE <= call.max() < rules.STRONG:
                continue
            if other[max(0, start - radius) : end + radius].max() >= minimum:
                call *= discount
