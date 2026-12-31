"""Optional, per-recording storage of calibrated scores before any heuristics."""

from contextlib import contextmanager
from dataclasses import asdict, dataclass
from hashlib import file_digest, sha256
import json
import logging
import math
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Lock
from zipfile import BadZipFile
import zlib

import numpy as np

from hawkears.core.model_modes import parse_model_mode

CACHE_DIRECTORY = "HawkEars-cache"
# Older external-only entries estimated audio_seconds from rounded frame counts.
FORMAT_VERSION = 2
CACHE_SCORE_DTYPE = np.dtype(np.float16)


def _json(value):
    return json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":"))


def _digest(value):
    return sha256(_json(value).encode()).hexdigest()


def checkpoint_identity(path: Path) -> dict[str, str]:
    """Fingerprint actual selected model files once per run, independent of location."""
    with path.open("rb") as stream:
        return {"name": path.name, "sha256": file_digest(stream, "sha256").hexdigest()}


@dataclass(frozen=True)
class CacheConfig:
    """Resolved inference inputs only. Use the full ordered output axis.

    Supply JSON-compatible effective weights, calibration, mapping identities
    and audio/window options. Never include label, occurrence or target filters.
    Checkpoints include auxiliary models even when their classes are deselected.
    """

    scope: str
    model_mode: str
    model_count: int
    checkpoints: dict
    class_codes: tuple[str, ...]
    frame_rate: float
    weights: dict
    calibration: dict
    mappings: dict
    inference: dict
    start_seconds: float = 0
    low_band_codes: tuple[str, ...] = ()


@dataclass(frozen=True)
class Recording:
    relative_path: str
    size: int
    mtime_ns: int


@dataclass
class FrameData:
    scores: np.ndarray
    audio_seconds: float
    frame_coverage: np.ndarray | None = None
    coverage: np.ndarray | None = None
    # All low-band columns in low_band_codes order, on their own frame grid.
    low_band: np.ndarray | None = None


@contextmanager
def _atomic_file(path):
    stream = NamedTemporaryFile(dir=path.parent, delete=False)
    temporary = Path(stream.name)
    try:
        with stream:
            yield stream
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


class FrameCache:
    """One configuration under the recording root. Reads never create directories."""

    def __init__(self, root: Path, config: CacheConfig):
        self.root = root.resolve()
        self.config = config
        families = parse_model_mode(config.model_mode)
        if config.scope not in ("canada", "global"):
            raise ValueError("Unsupported cache scope")
        if not config.class_codes or config.frame_rate <= 0 or config.model_count < 0:
            raise ValueError("Invalid cache configuration")
        mode = "+".join(families)
        metadata = dict(asdict(config), format_version=FORMAT_VERSION, model_mode=mode)
        self.fingerprint = _digest(metadata)
        self._metadata = json.dumps(metadata, indent=2, sort_keys=True).encode()
        name = f"{config.scope}-{mode}-{config.model_count}-{self.fingerprint[:16]}"
        self.directory = self.root / CACHE_DIRECTORY / name

    @property
    def metadata_bytes_needed(self) -> int:
        return (
            0 if (self.directory / "metadata.json").is_file() else len(self._metadata)
        )

    def snapshot(self, path: Path) -> Recording | None:
        """Capture before inference. Relative input paths are relative to the root."""
        try:
            source = (self.root / path).resolve()
            relative = source.relative_to(self.root).as_posix()
            stat = source.stat()
            return Recording(relative, stat.st_size, stat.st_mtime_ns)
        except (OSError, ValueError, RuntimeError):
            return None

    def _path(self, recording):
        # Hash the complete relative path, including extension, for bounded,
        # platform-safe filenames even with deeply nested recording trees.
        return self.directory / f"{_digest(recording.relative_path)}.npz"

    def _validate(self, data):
        scores = data.scores
        if (
            scores.ndim != 2
            or scores.shape[1] != len(self.config.class_codes)
            or scores.dtype.kind != "f"
            or not math.isfinite(data.audio_seconds)
            or data.audio_seconds < 0
        ):
            raise ValueError("Invalid frame data")
        for mask, shape in (
            (data.frame_coverage, scores.shape[:1]),
            (data.coverage, scores.shape),
        ):
            if mask is not None and (mask.shape != shape or mask.dtype != np.bool_):
                raise ValueError("Invalid coverage")
        low = data.low_band
        if low is not None and (
            low.ndim != 2
            or low.dtype.kind != "f"
            or not self.config.low_band_codes
            or low.shape[1] != len(self.config.low_band_codes)
        ):
            raise ValueError("Invalid low-band data")

    def _safe_directory(self):
        return not (self.directory.parent.is_symlink() or self.directory.is_symlink())

    def _read(self, recording, *, metadata_only):
        """Check identity without decompressing score arrays for disk estimates."""
        if recording is None or not self._safe_directory():
            return None
        try:
            if self.snapshot(Path(recording.relative_path)) != recording:
                return None
            with np.load(self._path(recording), allow_pickle=False) as archive:
                if archive["fingerprint"].item() != self.fingerprint or archive[
                    "recording"
                ].item() != _json(asdict(recording)):
                    return None
                names = set(archive.files) - {"fingerprint", "recording", "arrays"}
                if archive["arrays"].item() != _json(sorted(names)):
                    return None
                if not {"scores", "audio_seconds"} <= names:
                    return None
                if metadata_only:
                    return frozenset(names)
                data = FrameData(
                    archive["scores"],
                    float(archive["audio_seconds"].item()),
                    archive.get("frame_coverage"),
                    archive.get("coverage"),
                    archive.get("low_band"),
                )
                self._validate(data)
                # Older archives already contain float32 scores.
                data.scores = data.scores.astype(np.float32, copy=False)
                if data.low_band is not None:
                    data.low_band = data.low_band.astype(np.float32, copy=False)
                return data
        except (
            OSError,
            ValueError,
            TypeError,
            KeyError,
            AttributeError,
            EOFError,
            BadZipFile,
            zlib.error,
            OverflowError,
        ):
            return None

    def cached_arrays(self, recording: Recording | None) -> frozenset[str]:
        """Inspect available evidence without inflating the score matrices."""
        return self._read(recording, metadata_only=True) or frozenset()

    def contains(self, recording: Recording | None) -> bool:
        """Quick estimate only. A full load still checks array shapes and CRCs."""
        return bool(self.cached_arrays(recording))

    def load(self, recording: Recording | None) -> FrameData | None:
        return self._read(recording, metadata_only=False)

    def save(self, recording: Recording | None, data: FrameData) -> bool:
        """Publish only complete entries. Cache failures must not cancel analysis."""
        if recording is None or not self._safe_directory():
            return False
        try:
            self._validate(data)
            self.directory.mkdir(parents=True, exist_ok=True)
            manifest = self.directory / "metadata.json"
            if not manifest.exists() or manifest.read_bytes() != self._metadata:
                with _atomic_file(manifest) as stream:
                    stream.write(self._metadata)
            arrays = {
                key: (
                    value.astype(CACHE_SCORE_DTYPE, copy=False)
                    if key in ("scores", "low_band")
                    else value
                )
                for key, value in vars(data).items()
                if value is not None
            }
            with _atomic_file(self._path(recording)) as stream:
                np.savez_compressed(
                    stream,
                    fingerprint=self.fingerprint,
                    recording=_json(asdict(recording)),
                    arrays=_json(sorted(arrays)),
                    **arrays,
                )
                if self.snapshot(Path(recording.relative_path)) != recording:
                    raise OSError("Recording changed during inference")
            return True
        except (OSError, ValueError) as exc:
            logging.warning("Could not cache %s: %s", recording.relative_path, exc)
            return False


class SongCache:
    """Optional song/call pairs beside each immutable main score archive."""

    def __init__(self, cache: FrameCache, codes: tuple[str, ...], model_identity):
        self.cache = cache
        self.codes = codes
        self._model_identity = model_identity
        self._lock = Lock()
        self._fingerprint = None

    def _identity(self, recording):
        # Resolve the model once per run, only after a recording qualifies.
        with self._lock:
            if self._fingerprint is None:
                self._fingerprint = _digest(
                    {
                        "version": 1,
                        "parent": self.cache.fingerprint,
                        "species": self.codes,
                        "models": self._model_identity(),
                    }
                )
        return _digest([self._fingerprint, asdict(recording)])

    def _path(self, recording):
        return self.cache._path(recording).with_suffix(".songs.npz")

    def _current(self, recording):
        return (
            recording is not None
            and self.cache._safe_directory()
            and self.cache.snapshot(Path(recording.relative_path)) == recording
        )

    def _valid(self, scores, frames):
        return (
            scores.shape == (frames, len(self.codes), 2)
            and scores.dtype.kind == "f"
            and np.isfinite(scores).all()
        )

    def _read(self, recording, frames):
        if not self._current(recording):
            return None
        try:
            identity = self._identity(recording)
            with np.load(self._path(recording), allow_pickle=False) as archive:
                if archive["identity"].item() != identity:
                    return None
                if frames is None:
                    return "scores" in archive.files
                scores = archive["scores"]
                if not self._valid(scores, frames):
                    return None
                return scores.astype(np.float32, copy=False)
        except (
            OSError,
            ValueError,
            TypeError,
            KeyError,
            AttributeError,
            EOFError,
            BadZipFile,
            zlib.error,
            OverflowError,
        ):
            return None

    def contains(self, recording):
        """Fast estimate without decompressing the score matrix."""
        return bool(self._read(recording, None))

    def load(self, recording, frames: int) -> np.ndarray | None:
        return self._read(recording, frames)

    def save(self, recording, scores, frames: int) -> bool:
        if not self._current(recording) or not self._valid(scores, frames):
            return False
        try:
            if not self.cache._path(recording).is_file():
                return False
            with _atomic_file(self._path(recording)) as stream:
                np.savez_compressed(
                    stream,
                    identity=self._identity(recording),
                    scores=scores.astype(CACHE_SCORE_DTYPE, copy=False),
                )
                if not self._current(recording):
                    raise OSError("Recording changed during song inference")
            return True
        except (OSError, ValueError) as exc:
            logging.warning(
                "Could not cache song scores for %s: %s", recording.relative_path, exc
            )
            return False
