"""Canadian bird community evidence, independent of output selection and cache."""

import logging
from dataclasses import dataclass
from datetime import date
from functools import lru_cache
from io import BytesIO
from pathlib import Path
from threading import Lock

import numpy as np

from hawkears.core.package_regions import default_package_region, package_resources
from hawkears.core.recording_date import extract_recording_date

from . import rules
from .resolution import SoundAlikeResolver

logger = logging.getLogger(__name__)
_table_lock = Lock()


@dataclass(frozen=True)
class Tables:
    # Both matrices use [companion, candidate] in checklist code order.
    # contrast adds a leading period axis (0 = annual, 1..12 = month).
    # A negative contrast means the candidate is reported less often on
    # lists with that companion than on all lists for the same period.
    # lift compares relative reporting rates across soundalike candidates.
    codes: tuple[str, ...]
    contrast: np.ndarray  # log odds ratio
    supported: np.ndarray
    lift: np.ndarray  # annual log relative reporting rates


@lru_cache(maxsize=1)
def load_tables():
    root = package_resources(default_package_region()).joinpath("data", "community-v1")
    with np.load(
        BytesIO(root.joinpath("community.npz").read_bytes()), allow_pickle=False
    ) as src:
        codes = tuple(src["codes"].tolist())
        contrast, supported, lift = src["contrast"], src["supported"], src["lift"]
        n = len(codes)
        if (
            src["version"].item() != 1
            or len(set(codes)) != n
            or n != 383
            or contrast.shape != (13, n, n)
            or supported.shape != (13, n)
            or supported.dtype != np.bool_
            or lift.shape != (n, n)
            or not np.isfinite(contrast).all()
            or not np.isfinite(lift).all()
        ):
            raise ValueError("Incompatible Canadian bird community tables")
    for array in (contrast, supported, lift):
        array.flags.writeable = False
    return Tables(codes, contrast, supported, lift)


def recording_month(value, path):
    """Use an explicit date or the existing filename date convention."""
    if not value or value == "file":
        value = extract_recording_date(Path(path).name)
    if not value:
        return 0
    digits = str(value).replace("-", "")
    if len(digits) == 4:
        digits = "2000" + digits
    if len(digits) != 8 or not digits.isdigit():
        return 0
    try:
        return date(int(digits[:4]), int(digits[4:6]), int(digits[6:])).month
    except ValueError:
        return 0


@dataclass(frozen=True)
class Evidence:
    peaks: np.ndarray  # raw three-second peaks, in model order
    month: int
    groups: tuple


class CommunityHeuristics:
    """Make one-way decisions from raw evidence. No adjusted ID can be a companion."""

    def __init__(self, cfg, classes, occurrence, recording_date=None):
        self.cfg = cfg
        self.occurrence = occurrence
        self.date = recording_date if recording_date is not None else cfg.hawkears.date
        self.block = round(cfg.train.sed_fps * 3)
        self.enabled = False
        if not rules.uses_hawkears(cfg):
            return
        # lru_cache alone can unzip a separate copy per simultaneous first call.
        with _table_lock:
            self.tables = load_tables()
        ids = {code: i for i, code in enumerate(self.tables.codes)}
        self.codes = tuple(i.model_code for i in classes.all_classes())
        # Model order can differ from table order. Never index the tables
        # with -1 (a class outside the bird catalog, e.g. a mammal).
        self.lookup = np.array([ids.get(c, -1) for c in self.codes])
        self.birds = self.lookup >= 0
        # All modeled birds can supply context, even when the user has
        # selected just one species for output. Only selected IDs are edited.
        self.selected = (
            np.array([i.include for i in classes.all_classes()], dtype=bool)
            & self.birds
        )
        self.resolver = SoundAlikeResolver(
            self.codes, self.selected, self.lookup, self.tables
        )
        self.enabled = bool(self.selected.any() and self.birds.sum() > 1)

    def observe(self, path, raw, coverage):
        if not self.enabled or not len(raw):
            return None
        month = recording_month(self.date, path)
        if self.occurrence is not None:
            local, week = self.occurrence.context(path)
            # Avoid penalizing the same ID twice for geography. If local
            # filtering cannot run, a file's date can still protect visitors.
            if local and self.cfg.hawkears.min_occurrence > 0:
                return None
            if week is not None:
                # Occurrence data use four bins per month, numbered 0..47.
                month = week // 4 + 1
        if coverage is not None and not coverage.all():
            # Missing scores cannot establish independent acoustic support.
            return None
        # Count three-second blocks rather than individual high frames so
        # a burst within one block contributes only once. Keep the short tail.
        size = self.block
        stop = len(raw) // size * size
        peaks = raw[:stop].reshape(stop // size, size, raw.shape[1]).max(axis=1)
        if stop != len(raw):
            peaks = np.vstack((peaks, raw[stop:].max(axis=0)))
        peaks.flags.writeable = False
        return Evidence(peaks, month, self.resolver.observe(peaks, raw))

    def apply(self, path, scores, evidence):
        if evidence is None:
            return
        # Twenty blocks span one minute. The candidate and its companions
        # must occur in that same window. left and right are frame indices.
        for start in range(0, len(evidence.peaks), 20):
            peaks = evidence.peaks[start : start + 20]
            strong = peaks >= rules.STRONG
            counts = strong.sum(axis=0)
            eligible = np.flatnonzero(self.birds & (counts >= rules.COMPANION_BLOCKS))
            if not len(eligible):
                continue
            original = peaks.max(axis=0)
            # Rank by number of strong blocks, breaking ties by raw peak.
            order = np.argsort(-(counts[eligible] + original[eligible]), kind="stable")
            ranked = eligible[order]
            left = start * self.block
            right = min(len(scores), left + 20 * self.block)
            window = scores[left:right]
            adjusted = window.max(axis=0)
            # A strong original peak protects the bird even if an acoustic
            # rule lowered its score. A high adjusted peak also protects it.
            candidates = np.flatnonzero(
                self.selected
                & (adjusted >= rules.WEAK_ACTIVE)
                & (adjusted < rules.COMMUNITY_CEILING)
                & (original < rules.STRONG)
            )
            for j in candidates:
                # Abstain if an event could be split by a minute boundary.
                if (
                    left
                    and scores[left - 1, j] >= rules.ACOUSTIC_FLOOR
                    and window[0, j] >= rules.ACOUSTIC_FLOOR
                ) or (
                    right < len(scores)
                    and scores[right, j] >= rules.ACOUSTIC_FLOOR
                    and window[-1, j] >= rules.ACOUSTIC_FLOOR
                ):
                    continue
                # A companion must be strong at least once while the candidate
                # is quiet. Otherwise both IDs might describe the same sound.
                # Check the four highest-ranked birds and keep up to three.
                independent = peaks[:, j] < rules.ACOUSTIC_FLOOR
                companions = ranked[:4]
                companions = companions[
                    (companions != j) & strong[independent][:, companions].any(axis=0)
                ][:3]
                if not len(companions):
                    continue
                if not self.implausible(companions, j, evidence.month):
                    continue
                target = window[:, j]
                active = target >= rules.WEAK_ACTIVE
                target[active] *= rules.WEAK_DISCOUNT
                if logger.isEnabledFor(logging.DEBUG):
                    logger.debug(
                        "%s community %s frames [%d,%d) month=%d companions=%s",
                        path,
                        self.codes[j],
                        left,
                        right,
                        evidence.month,
                        [self.codes[k] for k in companions],
                    )

        # The second pass considers overlapping IDs in specific groups.
        # It can use companions from anywhere in the recording.
        self.resolver.apply(
            path,
            scores,
            evidence.peaks,
            evidence.groups,
            evidence.month,
            self.cfg.infer.min_score,
        )

    def implausible(self, companions, target, month):
        rows = self.lookup[companions]
        col = self.lookup[target]
        limit = rules.COMMUNITY_LIMIT
        if not month:
            limit = (
                rules.SINGLE_COMPANION_LIMIT if len(rows) == 1 else rules.UNDATED_LIMIT
            )
        # More negative means less plausible. With a date, BOTH annual and
        # monthly means must pass. Sparse data in either period veto the edit.
        for period in ((0, month) if month else (0,)):
            supported = self.tables.supported[period]
            if not supported[col] or not supported[rows].all():
                return False
            if self.tables.contrast[period, rows, col].mean() > limit:
                return False
        return True
