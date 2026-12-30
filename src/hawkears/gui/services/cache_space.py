"""Disk usage and prospective uncompressed frame storage for a recording root."""

from copy import deepcopy
from dataclasses import dataclass
import json
import logging
import math
from pathlib import Path
import re
import shutil
from threading import Event

from hawkears.core.analyzer import Analyzer, find_recording_paths
from hawkears.core.config_loader import get_config
from hawkears.core.filelist import resolve_filelist_metadata
from hawkears.core.frame_cache import CACHE_DIRECTORY, CACHE_SCORE_DTYPE, _digest
from hawkears.core.inference_cache import create_cache, create_song_cache


@dataclass(frozen=True)
class CacheSpace:
    used: int
    available: int
    needed: int | None


def _bundles(root):
    """Only manage HawkEars-owned files, never arbitrary directory contents."""
    folder = root / CACHE_DIRECTORY
    if folder.is_symlink() or not folder.is_dir():
        return
    for directory in folder.iterdir():
        manifest = directory / "metadata.json"
        if directory.is_symlink() or manifest.is_symlink() or not manifest.is_file():
            continue
        try:
            info = json.loads(manifest.read_bytes())
            name = f"{info['scope']}-{info['model_mode']}-{info['model_count']}-{_digest(info)[:16]}"
        except (ValueError, TypeError, KeyError, FileNotFoundError):
            continue
        if directory.name == name:
            yield directory, manifest


def _entries(directory):
    for path in directory.iterdir():
        if (
            re.fullmatch(r"[0-9a-f]{64}(?:\.songs)?\.npz", path.name)
            and not path.is_symlink()
            and path.is_file()
        ):
            yield path


def clear_cache(root):
    for directory, manifest in _bundles(root):
        for path in _entries(directory):
            path.unlink(missing_ok=True)
        manifest.unlink(missing_ok=True)
        if not any(directory.iterdir()):
            directory.rmdir()


def _cache_for_project(root, data_root, scope, mode, models, bn_overlap=None):
    cfg = deepcopy(get_config(data_root=data_root))
    cfg.hawkears.model_mode = mode
    if bn_overlap is not None:
        cfg.hawkears.birdnet_overlap_seconds = bn_overlap
    cfg.infer.max_models = models
    if scope == "global":
        cfg.hawkears.low_band_classifier = False
        cfg.hawkears.heuristics_manager = None
    # Reuse the analyzer's resolved class order, mappings and checkpoint identity.
    return create_cache(Analyzer(cfg, (), scope=scope), root, 0)


class CacheEstimate:
    """One background worker owns each estimate and reuses unchanged audio headers."""

    def __init__(self, root, data_root, recurse, settings, *, grouse=False):
        self.grouse = grouse
        self.root = root
        self.data_root = data_root
        self.recurse = recurse
        self.settings = settings
        self.cache = None
        self.song_cache = None
        self.durations = {}
        self.cancelled = Event()

    def measure(self):
        if not self.root.is_dir():
            return None
        available = shutil.disk_usage(self.root).free
        used = 0
        for directory, manifest in _bundles(self.root):
            used += manifest.stat().st_size
            for path in _entries(directory):
                if self.cancelled.is_set():
                    return None
                used += path.stat().st_size
        try:
            needed = self._needed() if self.settings.get("cache", True) else 0
        except Exception:
            logging.debug("Cache estimate unavailable", exc_info=True)
            needed = None
        return CacheSpace(used, available, needed)

    def _needed(self):
        import soundfile

        paths = [Path(p) for p in find_recording_paths(str(self.root), self.recurse)]
        location = self.settings.get("location") or {}
        if location.get("mode") == "filelist":
            paths = list(
                resolve_filelist_metadata(Path(location["path"]), paths, self.root)
            )
        if self.cancelled.is_set():
            return None
        if not paths:
            return 0
        if self.cache is None:
            self.cache = _cache_for_project(
                self.root,
                self.data_root,
                self.settings["scope"],
                self.settings["model_mode"],
                self.settings["max_models"],
                self.settings.get("bn_overlap"),
            )
        cfg = self.cache.config
        # One byte per frame mask or class coverage flag.
        score_bytes = CACHE_SCORE_DTYPE.itemsize
        masked = cfg.scope == "global" or cfg.model_mode != "hawkears"
        main_bytes = len(cfg.class_codes) * (score_bytes + int(masked)) + 1
        low_bytes = score_bytes * len(cfg.low_band_codes) if self.grouse else 0
        # Eligibility depends on post-heuristic scores. Budget for every
        # recording still missing evidence without running inference here.
        songs = cfg.scope == "canada" and self.settings.get("songs_only", False)
        if songs and self.song_cache is None:
            self.song_cache = create_song_cache(
                self.cache, self.data_root, get_config(data_root=self.data_root)
            )
        total = self.cache.metadata_bytes_needed
        for path in paths:
            if self.cancelled.is_set():
                return None
            recording = self.cache.snapshot(path)
            if recording is None:
                return None
            arrays = self.cache.cached_arrays(recording)
            per_frame = 0 if arrays else main_bytes
            if "low_band" not in arrays:
                per_frame += low_bytes
            if songs and not self.song_cache.contains(recording):
                per_frame += 2 * score_bytes * len(self.song_cache.codes)
                total += 1024
            if not per_frame:
                continue
            if recording not in self.durations:
                self.durations[recording] = soundfile.info(path).duration
            total += math.ceil(
                self.durations[recording] * cfg.frame_rate
            ) * per_frame + (256 if arrays else 2048)
        return total
