#!/usr/bin/env python3

import logging
from types import SimpleNamespace as SN

import numpy as np
from britekit import Audio
from scipy.ndimage import maximum_filter1d

from hawkears.core.class_manager import ClassManager
from hawkears.core.config import HawkEarsBaseConfig
from hawkears.core.occurrence_manager import OccurrenceManager

from . import rules


class SoundAlikeHeuristics:
    """
    Handler for groups of species that sound alike.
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

        self.fps = cfg.train.sed_fps
        self.targets = {}
        if rules.hawkears_only(cfg):
            for target, source in (
                ("BWHA", "WTSP"),
                ("VATH", "WTSP"),
                ("SWTH", "FROG-PEEP"),
            ):
                bird = class_mgr.class_info_by_code(target)
                competitor = class_mgr.class_info_by_code(source)
                if bird is not None and bird.include and competitor is not None:
                    self.targets[target] = (bird.index, competitor.index)

        # Location-dependent cases. If the "key" species is rare and
        # the soundalike is common, occurrences of the key species will be
        # replaced with the soundalike.
        self.max_rare = 0.001  # main species occurrence < this?
        self.min_common = 0.01  # soundalike species occurrence > this?
        self.with_location = {
            code: [SN(soundalike=other, enabled=True) for other in others]
            for code, others in rules.LOCATION_PAIRS.items()
        }

        for code, defns in self.with_location.items():
            for defn in defns:
                self._check_definition(code, defn)

    def _check_definition(self, code, defn):
        info = self.class_mgr.class_info_by_code(code)
        if info is None:
            logging.error(
                f"{code} not found in models. Skipping soundalike handling for it."
            )
            defn.enabled = False

        other_info = self.class_mgr.class_info_by_code(defn.soundalike)
        if other_info is None:
            logging.error(
                f"{defn.soundalike} not found in models. Skipping soundalike handling for it."
            )
            defn.enabled = False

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
        counts = np.convolve(high, np.ones(2 * radius + 1), mode="full")
        nearby = counts[radius : radius + len(scores)] >= minimum
        scores[nearby & (scores >= rules.ACOUSTIC_FLOOR)] = 0

    def geographic(self, frame_map, recording_path, coverage=None):
        """
        Handle cases where one species is frequently mistaken for another, using location/date processing.
        This handles cases where a relatively common species is sometimes misidentified as a rare one.
        For example, Wilson's Snipe songs are similar to some Boreal Owl songs.
        If a Boreal Owl is identified in an area where it is rare and Wilson's Snipe is not,
        and the Wilson's Snipe score is above a threshold, call it a Wilson's Snipe.
        As with the location-independent handling, these are asymmetric, so both directions
        have to be defined to enable symmetric processing (e.g. BOOW-WISN and WISN-BOOW).
        """

        if self.occur_mgr is None:
            return  # location/date processing is disabled

        for code, defns in self.with_location.items():
            enabled_defns = [d for d in defns if d.enabled]
            if not enabled_defns:
                continue

            info = self.class_mgr.class_info_by_code(code)
            if not info.include:
                continue  # omitted from output anyway

            value = self.occur_mgr.get_value(recording_path, info.model_name)
            if value >= self.max_rare:
                continue  # code species is not rare here, skip

            # Collect soundalikes that are common at this location
            candidates = []
            for defn in enabled_defns:
                other_info = self.class_mgr.class_info_by_code(defn.soundalike)
                if not other_info.include:
                    continue
                if (
                    coverage is not None
                    and not (
                        coverage[:, info.index] & coverage[:, other_info.index]
                    ).any()
                ):
                    continue
                other_value = self.occur_mgr.get_value(
                    recording_path, other_info.model_name
                )
                if other_value > self.min_common:
                    candidates.append((other_info, other_value))

            if not candidates:
                continue

            # Pick the best candidate
            if len(candidates) == 1:
                best_info = candidates[0][0]
            else:
                # Sort by occurrence descending to compare top two
                candidates.sort(key=lambda x: x[1], reverse=True)
                if candidates[0][1] >= 10 * candidates[1][1]:
                    # Most common is at least 10x more common than next
                    best_info = candidates[0][0]
                else:
                    # Use highest sum of frame scores
                    best_info = max(
                        candidates,
                        key=lambda x: frame_map[:, x[0].index].sum(),
                    )[0]

            # Set best candidate scores to max of the two, then zero out
            # the original species scores.
            from_idx = info.index
            to_idx = best_info.index
            rows = (
                slice(None)
                if coverage is None
                else coverage[:, from_idx] & coverage[:, to_idx]
            )
            frame_map[rows, to_idx] = np.maximum(
                frame_map[rows, to_idx], frame_map[rows, from_idx]
            )
            frame_map[rows, from_idx] = 0
