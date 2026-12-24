"""Discount weak predictions in the Canadian HawkEars frame map."""

import numpy as np

from hawkears.core.model_modes import parse_model_mode
from hawkears.heuristics.canada.boost_scores import (
    CONFIRMATION_FRAMES,
    CONFIRMATION_SCORE,
)

# Strong evidence species -> weaker predictions repeatedly synchronized with it.
# These are directional. Co-presence alone is insufficient to apply the rule.
_CONFUSIONS = {
    "ARTE": ("COTE",),
    "BAIS": ("CCLO", "LARB", "MAGO", "SAVS", "SPPI"),
    "BHVI": ("CAVI",),
    "BRSP": ("WEME",),
    "BTYW": ("HEWA",),
    "CONW": ("NOWA",),
    "GADW": ("MALL",),
    "HESP": ("DICK",),
    "KIWA": ("NAWA",),
    "LOSH": ("NSHR",),
    "MOWA": ("MGWA",),
    "NESP": ("SAVS",),
    "PUFI": ("CAFI",),
    "RUDU": ("PBGR", "YHBL"),
    "SATH": ("BRSP",),
    "SNGO": ("CANG",),
    "SPPI": ("BAIS",),
    "VESP": ("WEME",),
    "WHWO": ("HAWO",),
}

# Fixed operating point from the four-model evaluation. Changing the user's
# reporting threshold should not change which frames count as evidence.
_ACTIVE = 0.70
_STRONG = 0.90


class WeakDetectionHeuristics:
    def __init__(self, cfg, class_mgr):
        self.pairs = []
        self.anhu = None
        if parse_model_mode(cfg.hawkears.model_mode) != ("hawkears",):
            return

        # An unselected class still provides evidence in the full frame map.
        lookup = class_mgr.class_info_by_code
        anhu = lookup("ANHU")
        if anhu is not None and anhu.include:
            self.anhu = anhu.index
        for source, targets in _CONFUSIONS.items():
            other = lookup(source)
            if other is None:
                continue
            indexes = []
            for code in targets:
                info = lookup(code)
                if info is not None and info.include:
                    indexes.append(info.index)
            if indexes:
                self.pairs.append((other.index, indexes))

    def __call__(self, frame_map):
        if not len(frame_map):
            return

        if self.anhu is not None:
            scores = frame_map[:, self.anhu]
            if _ACTIVE <= scores.max() < _STRONG:
                active = scores >= _ACTIVE
                isolated = active & (scores < 0.85)
                isolated[1:] &= ~active[:-1]
                isolated[:-1] &= ~active[1:]
                scores[isolated] *= 0.75

        # Decide before editing so multiple competitors cannot compound a
        # penalty or change the evidence available to another rule.
        discounts = {}
        for source, targets in self.pairs:
            other = frame_map[:, source]
            if other.max() < _STRONG:
                continue
            for index in targets:
                scores = frame_map[:, index]
                if not _ACTIVE <= scores.max() < _STRONG:
                    continue
                # Leave sustained evidence for the existing boost rule.
                if np.count_nonzero(scores > CONFIRMATION_SCORE) >= CONFIRMATION_FRAMES:
                    continue
                active = scores >= _ACTIVE
                dominant = (other >= _STRONG) & (other >= scores + 0.05)
                if np.count_nonzero(dominant & active) < 0.75 * active.sum():
                    continue

                # Preserve independent calls elsewhere in the recording.
                edges = np.flatnonzero(np.diff(active, prepend=False, append=False))
                for start, end in edges.reshape(-1, 2):
                    if dominant[start:end].mean() >= 0.75:
                        discounts.setdefault(index, set()).add((start, end))

        for index, intervals in discounts.items():
            for start, end in intervals:
                frame_map[start:end, index] *= 0.75
