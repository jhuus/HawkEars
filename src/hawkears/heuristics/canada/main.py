#!/usr/bin/env python3

import logging
from contextlib import contextmanager
from typing import Optional

import numpy as np
from britekit import Audio
from britekit.core.util import get_device

from hawkears.core.class_manager import ClassManager
from hawkears.core.config import HawkEarsBaseConfig
from hawkears.core.occurrence_manager import OccurrenceManager
from hawkears.core.worker_models import split_stereo
from hawkears.heuristics.base import HeuristicsManager
from hawkears.heuristics.canada.boost_scores import BoostScoreHeuristics
from hawkears.heuristics.canada.low_band import LowBandHeuristics
from hawkears.heuristics.canada.lower_scores import LowerScoreHeuristics
from hawkears.heuristics.canada.soundalike import SoundAlikeHeuristics

from .community import CommunityHeuristics
from .weak_detections import WeakDetectionHeuristics

logger = logging.getLogger(__name__)


class CanadaHeuristicsManager(HeuristicsManager):
    """Special logic for some Canadian species."""

    def __init__(
        self,
        cfg: HawkEarsBaseConfig,
        class_mgr: ClassManager,
        occur_mgr: OccurrenceManager,
        audio: Audio | None,
        *,
        cache=False,
        recording_date=None,
    ):
        super().__init__()
        self.cfg = cfg
        self.class_mgr = class_mgr
        self.device = get_device()

        self.low_band = LowBandHeuristics(
            cfg, class_mgr, occur_mgr, audio, self.device, defer_predictor=cache
        )
        self.community = CommunityHeuristics(cfg, class_mgr, occur_mgr, recording_date)
        self.weak = WeakDetectionHeuristics(cfg, class_mgr)
        self.soundalike = SoundAlikeHeuristics(cfg, class_mgr)
        self.boost = BoostScoreHeuristics(cfg, class_mgr, occur_mgr, audio, self.device)
        self.lower = LowerScoreHeuristics(cfg, class_mgr, occur_mgr, audio, self.device)

    def process_recording(
        self,
        recording_path: str,
        frame_map: Optional[np.ndarray],
        start_seconds: float,
    ):
        self.process_recording_with_coverage(
            recording_path, frame_map, start_seconds, None
        )

    def process_recording_with_coverage(
        self,
        recording_path: str,
        frame_map: Optional[np.ndarray],
        start_seconds: float,
        coverage: np.ndarray | None,
    ):
        if frame_map is None or not len(frame_map):
            return

        if self.low_band.enabled:
            with self._trace("low-band", recording_path, frame_map):
                self.low_band(
                    recording_path, frame_map, start_seconds, coverage=coverage
                )
        self.process_remaining(recording_path, frame_map, start_seconds, coverage)

    def populate_low_band(
        self, data, recording_path, start_seconds, audio, uses_hawkears
    ):
        """Compute both grouse columns only when at least one is requested."""
        if not self.low_band.enabled or data.low_band is not None:
            return False
        if uses_hawkears and audio is None:
            # Reproduce the shared-audio resampling path on a main-cache hit.
            audio = Audio(cfg=self.cfg)
            audio.use_sparse_mel = True
            # Apply the same dead/clipped-channel checks as on a cold run.
            # The low-band models only need the preferred signal.
            audio.load(recording_path, keep_alternate=split_stereo(self.cfg))
            audio.alternate = None
            if audio.signal is None:
                return False
        data.low_band = self.low_band.cache_scores(recording_path, start_seconds, audio)
        return data.low_band is not None

    def process_cached(self, recording_path, data, start_seconds):
        """Return adjusted scores without overwriting either cache array."""
        scores = data.scores.copy()
        if not len(scores):
            return scores
        if self.low_band.enabled and data.low_band is not None:
            with self._trace("low-band", recording_path, scores):
                self.low_band.apply(scores, data.low_band, data.coverage, cached=True)
        self.process_remaining(recording_path, scores, start_seconds, data.coverage)
        return scores

    def process_remaining(self, recording_path, frame_map, start_seconds, coverage):
        """Capture independent evidence after any auxiliary merge, before edits."""
        # Fresh and cached runs meet here. Each row is a time frame and each
        # column is a model class. "Raw" below includes any low-band merge.
        # Capture the evidence now so a later boost cannot turn a weak ID
        # into a strong companion that influences another species.
        evidence = self.community.observe(recording_path, frame_map, coverage)
        self.process_acoustic(recording_path, frame_map, start_seconds)
        if evidence is not None:
            with self._trace("community", recording_path, frame_map):
                self.community.apply(recording_path, frame_map, evidence)

    def process_acoustic(self, recording_path, frame_map, start_seconds):
        # Resolve acoustic confusions before counting the strong frames
        # that qualify a species for a boost. All four stages edit in place.
        with self._trace("weak", recording_path, frame_map):
            self.weak(frame_map)
        with self._trace("soundalike", recording_path, frame_map):
            self.soundalike.acoustic(frame_map)
        with self._trace("boost", recording_path, frame_map):
            self.boost(recording_path, frame_map, start_seconds)
        with self._trace("penalty", recording_path, frame_map):
            self.lower(recording_path, frame_map, start_seconds)

    @contextmanager
    def _trace(self, stage, path, scores):
        """Debug only. Report changed ranges as half-open frame intervals."""
        if not logger.isEnabledFor(logging.DEBUG):
            yield
            return
        before = scores.copy()
        yield
        changes = before != scores
        for j in np.flatnonzero(changes.any(axis=0)):
            code = self.class_mgr.class_info_by_index(j).model_code
            edges = np.flatnonzero(np.diff(changes[:, j], prepend=False, append=False))
            for start, end in edges.reshape(-1, 2):
                logger.debug(
                    "%s %s %s frames [%d,%d) peak %.4f -> %.4f",
                    path,
                    stage,
                    code,
                    start,
                    end,
                    before[start:end, j].max(),
                    scores[start:end, j].max(),
                )
