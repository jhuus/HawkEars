"""Resolve simultaneous Canadian soundalikes only with independent support."""

import logging
from math import log

import numpy as np

from . import rules

logger = logging.getLogger(__name__)


class SoundAlikeResolver:
    def __init__(self, codes, selected, lookup, tables):
        self.codes = codes
        self.selected = selected
        self.lookup = lookup
        self.tables = tables
        ids = {c: j for j, c in enumerate(codes)}
        self.groups = []
        for group in rules.SOUNDALIKE_GROUPS:
            if not all(c in ids for c in group):
                continue
            indices = np.array([ids[c] for c in group])
            if selected[indices].sum() < 2 or (lookup[indices] < 0).any():
                continue
            # A soundalike cannot serve as independent evidence for its
            # own group. Exclude Williamson's Sapsucker (WISA) from that
            # evidence too, although it is outside the three-way decision.
            exclude = indices
            if "YBSA" in group and "WISA" in ids:
                exclude = np.append(indices, ids["WISA"])
            self.groups.append((indices, exclude))

    def observe(self, peaks, raw):
        """Keep raw frames only for groups with two plausible alternatives."""
        if not self.groups:
            return ()
        # Block peaks suffice for finding companions. Testing the overlap of
        # two calls later needs the original frames. NumPy's integer-array
        # indexing here copies just the relevant columns before scores change.
        maxima = peaks.max(axis=0)
        return tuple(
            (group, exclude, raw[:, group])
            for group, exclude in self.groups
            if (maxima[group] >= rules.WEAK_ACTIVE).any()
            and (maxima[group] >= rules.ACOUSTIC_FLOOR).sum() >= 2
        )

    def _winner(self, companions, group, month):
        rows, cols = self.lookup[companions], self.lookup[group]
        indices = np.r_[rows, cols]
        if not self.tables.supported[0, indices].all():
            return None
        # One row per companion and one column per possible ID. Annual
        # log lift measures how much a companion changes each bird's usual
        # reporting rate. This lets a less common bird win on association.
        grid = np.ix_(rows, cols)
        values = self.tables.lift[grid]
        best = values.mean(axis=0).argmax()
        # Subtracting log lifts gives the log of their ratio. Two companions
        # must each favour the winner by >=5x over every rival. Reject a >=5x
        # contrary vote or a geometric mean advantage below 3x over any rival.
        gaps = values[:, best : best + 1] - np.delete(values, best, axis=1)
        if (
            (gaps.min(axis=1) >= log(5)).sum() < 2
            or gaps.min() <= -log(5)
            or gaps.mean(axis=0).min() < log(3)
        ):
            return None
        # Seasonal evidence may veto the annual choice but cannot nominate
        # a different winner. A tie for first in the month is sufficient.
        if month:
            if not self.tables.supported[month, indices].all():
                return None
            season = self.tables.contrast[month][grid].mean(axis=0)
            if season[best] < season.max():
                return None
        return best

    def apply(self, path, scores, peaks, groups, month, threshold):
        if not groups:
            return
        strong = peaks >= rules.STRONG
        counts = strong.sum(axis=0)
        rank = counts + peaks.max(axis=0)
        # A duplicate may be removed only if its replacement is already
        # reportable, even when the user raises the detection threshold.
        cutoff = max(rules.WEAK_ACTIVE, threshold)
        for group, exclude, raw in groups:
            # Require a strong block away from the whole group. For example,
            # Eastern Bluebird and Indigo Bunting can support Yellow-bellied
            # Sapsucker only if each is also heard apart from the sapsuckers.
            independent = peaks[:, exclude].max(axis=1) < rules.ACOUSTIC_FLOOR
            eligible = (counts >= rules.COMPANION_BLOCKS) & (self.lookup >= 0)
            eligible[exclude] = False
            eligible &= strong[independent].any(axis=0)
            companions = np.flatnonzero(eligible)
            if len(companions) < 2:
                continue
            companions = companions[np.argsort(-rank[companions], kind="stable")[:5]]
            best = self._winner(companions, group, month)
            if best is None or not self.selected[group[best]]:
                continue
            # best indexes the small group array. winner indexes the full
            # frame map. The same distinction applies to k and loser below.
            winner = group[best]
            if logger.isEnabledFor(logging.DEBUG):
                self._review_alternatives(path, raw, group, best, cutoff)
            # A boost alone cannot establish coverage. The winner must
            # clear the cutoff both before and after score adjustments.
            covered = (raw[:, best] >= cutoff) & (scores[:, winner] >= cutoff)
            for k, loser in enumerate(group):
                if k == best or not self.selected[loser]:
                    continue
                active = scores[:, loser] >= cutoff
                # Padding handles calls touching either end of the recording.
                # Each [start, end) pair is a separate run above the cutoff.
                edges = np.flatnonzero(np.diff(np.r_[False, active, False]))
                for start, end in edges.reshape(-1, 2):
                    source = raw[start:end, k]
                    target = raw[start:end, best]
                    overlap = covered[start:end]
                    if overlap.mean() < rules.DUPLICATE_OVERLAP:
                        continue
                    # Even with enough overlap, preserve the entire run if
                    # it has an independent strong frame or a much higher
                    # peak than the proposed winner during this run.
                    if (source[~overlap] >= rules.STRONG).any() or (
                        source.max() - target.max() > rules.DUPLICATE_MAX_GAP
                    ):
                        continue
                    scores[start:end, loser] = 0
                    if logger.isEnabledFor(logging.DEBUG):
                        logger.debug(
                            "%s duplicate %s retained %s frames [%d,%d) companions=%s",
                            path,
                            self.codes[loser],
                            self.codes[winner],
                            start,
                            end,
                            [self.codes[j] for j in companions],
                        )

    def _review_alternatives(self, path, raw, group, best, cutoff):
        """Surface near misses for validation only. Never transfer confidence."""
        target = raw[:, best]
        for k, loser in enumerate(group):
            if k == best or not self.selected[loser]:
                continue
            source = raw[:, k]
            active = source >= cutoff
            edges = np.flatnonzero(np.diff(np.r_[False, active, False]))
            for start, end in edges.reshape(-1, 2):
                frame = start + target[start:end].argmax()
                if (
                    source[start:end].max() < rules.COMMUNITY_CEILING
                    and 0.60 <= target[frame] < cutoff
                    and source[frame] - target[frame] <= 0.10
                ):
                    logger.debug(
                        "%s review only %s %.4f alternative %s %.4f frame %d",
                        path,
                        self.codes[loser],
                        source[frame],
                        self.codes[group[best]],
                        target[frame],
                        frame,
                    )
