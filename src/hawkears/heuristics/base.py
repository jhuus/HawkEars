#!/usr/bin/env python3

from abc import ABC, abstractmethod


class HeuristicsManager(ABC):
    """Base class for species handlers."""

    @abstractmethod
    def process_recording(self, recording_path, frame_map, start_seconds):
        """Called once per recording. May mutate frame_map in place."""
        ...

    def process_recording_with_coverage(
        self, recording_path, frame_map, start_seconds, coverage
    ):
        """Process a map with a boolean availability mask for its cells."""
        self.process_recording(recording_path, frame_map, start_seconds)

    def adjusted_scores(self, recording_path, scores, start_seconds, coverage=None):
        """Preserve original evidence while supporting in-place custom handlers."""
        result = scores.copy()
        self.process_recording_with_coverage(
            recording_path, result, start_seconds, coverage
        )
        return result
