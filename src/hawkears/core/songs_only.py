"""Canadian song evidence and anchored filtering on the 4 Hz species grid."""

from copy import deepcopy
from functools import lru_cache
import json
from pathlib import Path
from types import MappingProxyType
from typing import Mapping

import numpy as np
from britekit import util
from britekit.core.exceptions import InferenceError

from hawkears.core.class_manager import ClassManager
from hawkears.core.config import HawkEarsBaseConfig
from hawkears.core.frame_cache import Recording, SongCache
from hawkears.core.package_regions import (
    SONGS_ONLY_DIRECTORY,
    default_package_region,
    package_resources,
)
from hawkears.core.worker_models import Predictor


@lru_cache(maxsize=1)
def song_thresholds() -> Mapping[str, float]:
    """The packaged species order also defines the song score array's columns."""
    resource = package_resources(default_package_region()).joinpath(
        "data", "songs-only.json"
    )
    settings = json.loads(resource.read_text(encoding="utf-8"))
    codes = settings["species"]
    overrides = settings["overrides"]
    if len(set(codes)) != len(codes) or overrides.keys() - set(codes):
        raise ValueError("Invalid species in songs-only configuration")
    thresholds = {
        code: overrides.get(code, settings["default_threshold"]) for code in codes
    }
    if not all(0 <= value <= 1 for value in thresholds.values()):
        raise ValueError("Invalid songs-only threshold")
    return MappingProxyType(thresholds)


def song_candidates(
    class_mgr: ClassManager, frame_map: np.ndarray, min_score: float
) -> dict[str, int]:
    """Identify eligible columns in an already occurrence-filtered species map."""
    if not len(frame_map):
        return {}
    thresholds = song_thresholds()
    selected = [
        info for info in class_mgr.included_classes() if info.model_code in thresholds
    ]
    # Scanning each strided column separately is costly on warm cache hits.
    # Keep a narrow selection cheap on long recordings. fmax ignores missing
    # scores, just like the per-frame threshold comparison.
    if len(selected) <= 4:
        return {
            info.model_code: info.index
            for info in selected
            if np.any(frame_map[:, info.index] >= min_score)
        }
    detected = np.fmax.reduce(frame_map, axis=0) >= min_score
    return {info.model_code: info.index for info in selected if detected[info.index]}


class SongDetector:
    """One worker's predictor. Return all supported species for future selections."""

    def __init__(self, data_root: Path, cfg: HawkEarsBaseConfig, device: str):
        folder = data_root / SONGS_ONLY_DIRECTORY
        if not (folder / "songs-only.ckpt").is_file():
            raise FileNotFoundError(f"Missing songs-only checkpoint in {folder}")
        config = deepcopy(cfg)
        config.infer.staggered_hop_seconds = 2.5
        self.predictor = Predictor(str(folder), device=device, cfg=config)
        if self.predictor.cfg.train.sed_fps != 4:
            raise ValueError("Songs-only inference requires four frames per second")
        columns = {code: i for i, code in enumerate(self.predictor.class_codes)}
        try:
            self._columns = np.array(
                [
                    [columns[f"{code}-song"], columns[f"{code}-call"]]
                    for code in song_thresholds()
                ]
            )
        except KeyError as exc:
            raise ValueError(f"Missing songs-only model output {exc}") from exc

    def predict(self, recording_path: str, *, decoded_audio=None) -> np.ndarray:
        """Return (frames, species, song/call) scores from recording time zero."""
        scores = self.predictor.get_overlapping_scores(
            recording_path, [0.0], decoded_audio=decoded_audio
        )
        if scores is None:
            raise ValueError(f"Could not score songs in {recording_path}")
        return scores[:, self._columns]


def filter_songs(
    frame_map: np.ndarray,
    candidates: Mapping[str, int],
    scores: np.ndarray,
    min_score: float,
) -> None:
    """Suppress rejected detections in place on an output map, never on raw scores."""
    thresholds = song_thresholds()
    if scores.shape != (len(frame_map), len(thresholds), 2):
        raise ValueError("Songs-only scores do not match the species frame grid")
    for column, (code, threshold) in enumerate(thresholds.items()):
        if code not in candidates:
            continue
        species = frame_map[:, candidates[code]]
        active = species >= min_score
        song, call = scores[:, column].T
        favors_song = active & (song > call)
        anchors = favors_song & (song >= threshold)
        # Expand from the original anchors only, without wrapping at either end.
        keep = anchors.copy()
        keep[1:] |= anchors[:-1]
        keep[:-1] |= anchors[1:]
        # Bridge up to one second between anchors if the whole gap still
        # favors song. One- and two-frame gaps are already covered above.
        indices = np.flatnonzero(anchors)
        gaps = np.diff(indices) - 1
        for size in (3, 4):
            starts = indices[:-1][gaps == size] + 1
            if starts.size:
                gap = starts[:, None] + np.arange(size)
                keep[gap[favors_song[gap].all(axis=1)]] = True
        species[active & ~keep] = -1.0 if min_score <= 0 else 0.0


class SongFilter:
    """Per-worker song filtering with one lazy detector shared across recordings."""

    def __init__(
        self,
        data_root: Path,
        cfg: HawkEarsBaseConfig,
        class_mgr: ClassManager,
        cache: SongCache | None = None,
    ):
        self.data_root = data_root
        self.cfg = cfg
        self.class_mgr = class_mgr
        self.cache = cache
        self.detector: SongDetector | None = None

    def apply(
        self,
        recording_path: str,
        frame_map: np.ndarray,
        rarities: np.ndarray | None,
        *,
        recording: Recording | None = None,
        decoded_audio=None,
    ) -> None:
        # Occurrence filtering can move all qualifying species to the rarity map.
        cutoff = self.cfg.infer.min_score
        evidence = None
        for scores in (frame_map, rarities):
            if scores is None:
                continue
            candidates = song_candidates(self.class_mgr, scores, cutoff)
            if not candidates:
                continue
            if evidence is None and self.cache is not None:
                evidence = self.cache.load(recording, len(frame_map))
            if evidence is None:
                evidence = self._predict(recording_path, decoded_audio)
                if self.cache is not None:
                    self.cache.save(recording, evidence, len(frame_map))
            filter_songs(scores, candidates, evidence, cutoff)

    def _predict(self, recording_path, decoded_audio):
        if self.detector is None:
            try:
                self.detector = SongDetector(
                    self.data_root, self.cfg, util.get_device()
                )
            except FileNotFoundError as exc:
                raise InferenceError(
                    f"{exc}. Run 'hawkears init --dest \"{self.data_root}\"' to install the songs-only model."
                ) from exc
        return self.detector.predict(recording_path, decoded_audio=decoded_audio)
