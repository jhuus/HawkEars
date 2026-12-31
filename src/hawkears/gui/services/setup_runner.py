"""Background first-run initialization for the desktop application."""

from pathlib import Path
import threading

from PySide6.QtCore import QObject, Signal, Slot

from hawkears.core.initializer import (
    InitializationCancelled,
    InitializationProgress,
    initialize,
)
from hawkears.gui.services.model_coverage import (
    birdcode_runtime_error,
    birdcode_runtime_help,
    check_models,
)


class SetupRunner(QObject):
    progress_changed = Signal(object)
    completed = Signal()
    cancelled = Signal()
    failed = Signal(str)

    def __init__(self, destination: Path, models: str = "hawkears") -> None:
        super().__init__()
        self.destination = destination
        self.models = models
        self._cancel_requested = threading.Event()

    def cancel(self) -> None:
        self._cancel_requested.set()

    @Slot()
    def run(self) -> None:
        try:
            if self.models == "birdcode":
                for scope in ("canada", "global"):
                    self._check_cancelled()
                    error = birdcode_runtime_error(scope)
                    if error:
                        self._runtime_failure(error)
            initialize(
                self.destination,
                models=self.models,
                progress_callback=self._report_progress,
                cancellation_callback=self._cancel_requested.is_set,
            )
            if self.models in {"birdcode", "birdnet"}:
                for scope in ("canada", "global"):
                    self._check_cancelled()
                    result = check_models(
                        self.destination,
                        {"scope": scope, "model_mode": self.models},
                        (),
                        openvino=False,
                    )
                    self._check_cancelled()
                    if result.runtime_error:
                        self._runtime_failure(result.runtime_error)
                    if not result.ready:
                        raise ValueError(
                            result.error
                            or self.tr(
                                "Model files are missing or incompatible for %1. Check the configured checkpoint directory."
                            ).replace("%1", scope)
                        )
        except InitializationCancelled:
            self.cancelled.emit()
        except Exception as error:
            self.failed.emit(str(error))
        else:
            self.completed.emit()

    def _check_cancelled(self) -> None:
        if self._cancel_requested.is_set():
            raise InitializationCancelled

    def _runtime_failure(self, error: str) -> None:
        raise ValueError(
            "\n\n".join(
                (
                    self.tr(
                        "BirdCODE runtime unavailable. Downloading model files alone cannot fix this."
                    ),
                    birdcode_runtime_help(self.destination),
                    error,
                )
            )
        )

    def _report_progress(self, progress: InitializationProgress) -> None:
        self.progress_changed.emit(progress)
