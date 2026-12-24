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
            exclude = indices
            if "YBSA" in group and "WISA" in ids:
                exclude = np.append(indices, ids["WISA"])
            self.groups.append((indices, exclude))

    def observe(self, peaks, raw):
        """Keep raw frames only for groups with two plausible alternatives."""
        if not self.groups:
            return ()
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
        grid = np.ix_(rows, cols)
        values = self.tables.lift[grid]
        best = values.mean(axis=0).argmax()
        # Two companions must each favour the same bird by 5x over every
        # alternative. A contrary vote or weak average margin vetoes it.
        gaps = values[:, best : best + 1] - np.delete(values, best, axis=1)
        if (
            (gaps.min(axis=1) >= log(5)).sum() < 2
            or gaps.min() <= -log(5)
            or gaps.mean(axis=0).min() < log(3)
        ):
            return None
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
        cutoff = max(rules.WEAK_ACTIVE, threshold)
        for group, exclude, raw in groups:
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
            winner = group[best]
            if logger.isEnabledFor(logging.DEBUG):
                self._review_alternatives(path, raw, group, best, cutoff)
            covered = (raw[:, best] >= cutoff) & (scores[:, winner] >= cutoff)
            for k, loser in enumerate(group):
                if k == best or not self.selected[loser]:
                    continue
                active = scores[:, loser] >= cutoff
                edges = np.flatnonzero(np.diff(np.r_[False, active, False]))
                for start, end in edges.reshape(-1, 2):
                    source = raw[start:end, k]
                    target = raw[start:end, best]
                    overlap = covered[start:end]
                    if overlap.mean() < rules.DUPLICATE_OVERLAP:
                        continue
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
