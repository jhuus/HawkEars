"""Run Results queries on a single worker thread."""

import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from threading import Event

from PySide6.QtCore import QObject, QThread, Signal, Slot

from hawkears.gui.database.result_queries import ReviewSequence

logger = logging.getLogger(__name__)


@dataclass(eq=False)
class QueryTask:
    operation: Callable[[ReviewSequence, Event], object]
    completed: Callable[[object], None]
    failed: Callable[[str], None]
    cancel: Event = field(default_factory=Event)


class _Worker(QObject):
    finished = Signal(object, object, object)

    def __init__(self) -> None:
        super().__init__()
        self.sequence = ReviewSequence()

    @Slot(object)
    def execute(self, task: QueryTask) -> None:
        result = error = None
        if not task.cancel.is_set():
            try:
                result = task.operation(self.sequence, task.cancel)
            except Exception as exc:
                if not task.cancel.is_set():
                    logger.exception("Results query failed")
                    error = str(exc)
        self.finished.emit(task, result, error)

    @Slot()
    def shutdown(self) -> None:
        self.sequence.close()
        QThread.currentThread().quit()


class ResultsLoader(QObject):
    requested = Signal(object)
    shutdown_requested = Signal()

    def __init__(self, parent: QObject) -> None:
        super().__init__(parent)
        self._thread = QThread(self)
        self._worker = _Worker()
        self._worker.moveToThread(self._thread)
        self._thread.finished.connect(self._worker.deleteLater)
        self.requested.connect(self._worker.execute)
        self.shutdown_requested.connect(self._worker.shutdown)
        self._worker.finished.connect(self._finished)
        self._tasks: set[QueryTask] = set()
        self._thread.start()

    def submit(self, operation, completed, failed) -> QueryTask:
        task = QueryTask(operation, completed, failed)
        self._tasks.add(task)
        self.requested.emit(task)
        return task

    @Slot(object, object, object)
    def _finished(self, task: QueryTask, result: object, error: str | None) -> None:
        self._tasks.discard(task)
        if not task.cancel.is_set():
            if error is None:
                task.completed(result)
            else:
                task.failed(error)

    def shutdown(self) -> None:
        for task in self._tasks:
            task.cancel.set()
        if self._thread.isRunning():
            self.shutdown_requested.emit()
            self._thread.wait()
        self._tasks.clear()
