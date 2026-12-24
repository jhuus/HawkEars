"""Discount weak predictions in the Canadian HawkEars frame map."""

import numpy as np

from . import rules


class WeakDetectionHeuristics:
    def __init__(self, cfg, class_mgr):
        self.pairs = []
        self.protected_runs = {}
        self.anhu = None
        if not rules.uses_hawkears(cfg):
            return

        # An unselected class still provides evidence in the full frame map.
        lookup = class_mgr.class_info_by_code
        anhu = lookup("ANHU")
        if anhu is not None and anhu.include:
            self.anhu = anhu.index
        for source, targets in rules.CONFUSIONS.items():
            other = lookup(source)
            if other is None:
                continue
            indexes = []
            for code in targets:
                info = lookup(code)
                if info is not None and info.include:
                    indexes.append(info.index)
                    seconds = rules.PROTECTED_RUN_SECONDS.get((source, code))
                    if seconds is not None:
                        self.protected_runs[other.index, info.index] = round(
                            seconds * cfg.train.sed_fps
                        )
            if indexes:
                self.pairs.append((other.index, indexes))

    def __call__(self, frame_map):
        if not len(frame_map):
            return

        if self.anhu is not None:
            scores = frame_map[:, self.anhu]
            if rules.WEAK_ACTIVE <= scores.max() < rules.STRONG:
                active = scores >= rules.WEAK_ACTIVE
                # An ANHU spike is isolated only if neither adjacent frame
                # reaches WEAK_ACTIVE. A stronger neighbour also counts.
                isolated = active & (scores < rules.ANHU_CEILING)
                isolated[1:] &= ~active[:-1]
                isolated[:-1] &= ~active[1:]
                scores[isolated] *= rules.WEAK_DISCOUNT

        # Decide before editing so multiple competitors cannot compound a
        # penalty or change the evidence available to another rule.
        discounts = {}
        for source, targets in self.pairs:
            other = frame_map[:, source]
            if other.max() < rules.STRONG:
                continue
            for index in targets:
                scores = frame_map[:, index]
                if not rules.WEAK_ACTIVE <= scores.max() < rules.STRONG:
                    continue
                # Leave sustained evidence for the existing boost rule.
                if (
                    np.count_nonzero(scores > rules.CONFIRMATION_SCORE)
                    >= rules.CONFIRMATION_FRAMES
                ):
                    continue
                active = scores >= rules.WEAK_ACTIVE
                dominant = (other >= rules.STRONG) & (
                    other >= scores + rules.DOMINANCE_MARGIN
                )
                if (
                    np.count_nonzero(dominant & active)
                    < rules.MIN_DOMINANT_FRACTION * active.sum()
                ):
                    continue

                # Test dominance twice. The recording-wide check above
                # measures overall overlap. Requiring the same fraction
                # within each run protects a separate call by the weaker bird.
                edges = np.flatnonzero(np.diff(active, prepend=False, append=False))
                protect = self.protected_runs.get((source, index))
                for start, end in edges.reshape(-1, 2):
                    if protect is not None and end - start >= protect:
                        continue
                    if dominant[start:end].mean() >= rules.MIN_DOMINANT_FRACTION:
                        discounts.setdefault(index, set()).add((start, end))

        for index, intervals in discounts.items():
            for start, end in intervals:
                frame_map[start:end, index] *= rules.WEAK_DISCOUNT
