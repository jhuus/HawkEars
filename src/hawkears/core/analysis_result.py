"""Structured values returned by the HawkEars inference API."""

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class InferenceDetection:
    """One detection produced for a recording."""

    recording_path: Path
    species: str
    start_time: float
    end_time: float
    score: float


@dataclass(frozen=True)
class AnalysisProgress:
    """A thread-safe progress notification emitted after a recording finishes."""

    completed: int
    total: int
    recording_path: Path | None = None
    cached: bool = False

    @property
    def percent_complete(self) -> float:
        if self.total <= 0:
            return 100.0
        return min(100.0, self.completed / self.total * 100.0)


@dataclass(frozen=True)
class AnalysisRecordingResult:
    """Structured detections completed for one recording."""

    recording_path: Path
    detections: tuple[InferenceDetection, ...]


@dataclass(frozen=True)
class AnalysisTiming:
    """Wall-clock measurements for the recordings processed in one invocation."""

    initialization_seconds: float
    inference_seconds: float
    audio_seconds: float

    @property
    def speed(self) -> float | None:
        if self.inference_seconds <= 0 or self.audio_seconds <= 0:
            return None
        return self.audio_seconds / self.inference_seconds


@dataclass(frozen=True)
class AnalysisResult:
    """Complete structured output from an inference run."""

    detections: tuple[InferenceDetection, ...]
    recording_count: int
