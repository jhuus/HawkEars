"""Asynchronous model checks for a new analysis or an immutable saved run."""

import logging
from pathlib import Path
import sys
from typing import Callable

from PySide6.QtCore import Qt, QThreadPool, Signal, Slot
from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from hawkears.gui.services.model_coverage import ModelCheck

logger = logging.getLogger(__name__)


class CoveragePanel(QWidget):
    changed = Signal()
    remove_requested = Signal(object)
    _finished = Signal(int, object)

    def __init__(self, data_root: Path, *, resume: bool = False):
        super().__init__()
        self._root = data_root
        self._resume = resume
        self._pool = QThreadPool(self)
        self._pool.setMaxThreadCount(1)
        self._generation = 0
        self._finished.connect(self._apply, Qt.ConnectionType.QueuedConnection)
        self.result: ModelCheck | None = None
        self._total = 0
        self._operation: Callable[[], ModelCheck] | None = None
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.summary = QLabel()
        self.summary.setWordWrap(True)
        self.summary.setTextFormat(Qt.TextFormat.PlainText)
        layout.addWidget(self.summary, 1)
        self.details = QPushButton(self.tr("View details…"))
        self.details.clicked.connect(self._show_details)
        layout.addWidget(self.details)
        self.hide()

    @property
    def ready(self) -> bool:
        return self.result is not None and self.result.ready

    def reset(self) -> None:
        self._generation += 1
        self._pool.clear()
        self._operation = None
        self.result = None
        self.hide()

    def check(self, total: int, operation: Callable[[], ModelCheck]) -> None:
        self.reset()
        self._operation = operation
        self._total = total
        generation = self._generation
        self.summary.setText(
            self.tr("Checking saved run…")
            if self._resume
            else self.tr("Checking models and species…")
        )
        self.details.hide()
        self.show()
        self.changed.emit()

        def work():
            try:
                result = operation()
            except Exception as error:
                logger.exception("Could not check model coverage")
                result = ModelCheck(error=str(error) or type(error).__name__)
            self._finished.emit(generation, result)

        self._pool.start(work)

    @Slot(int, object)
    def _apply(self, generation: int, result: ModelCheck) -> None:
        if generation != self._generation:
            return
        self.result = result
        lines = []
        if result.missing:
            names = {
                "hawkears": "HawkEars",
                "birdcode": "BirdCODE",
                "birdnet": "BirdNET",
            }
            lines.append(
                self.tr("Missing or incompatible model files: %1").replace(
                    "%1", ", ".join(names[key] for key in sorted(result.missing))
                )
            )
        elif result.error:
            lines.append(self.tr("Could not verify model coverage."))
        elif self._resume:
            if result.unsupported:
                lines.append(
                    self.tr(
                        "%n saved species unsupported.", None, len(result.unsupported)
                    )
                )
        else:
            lines.append(
                self.tr("%1 of %2 selected species supported.")
                .replace("%1", str(self._total - len(result.unsupported)))
                .replace("%2", str(self._total))
            )
        if result.runtime_error:
            lines.append(self.tr("BirdCODE needs its patched Python runtime."))
        text = "\n".join(lines)
        self.summary.setText(
            self.tr("Cannot resume. %1").replace("%1", text) if self._resume else text
        )
        self.details.setText(
            self.tr("View species…") if result.unsupported else self.tr("View details…")
        )
        self.details.setVisible(not result.ready)
        self.setVisible(not self._resume or not result.ready)
        self.changed.emit()

    def _show_details(self) -> None:
        result = self.result
        if result is None:
            return
        dialog = QDialog(self)
        dialog.setWindowTitle(self.tr("Model and species coverage"))
        dialog.resize(550, 400)
        layout = QVBoxLayout(dialog)
        messages = [self.summary.text()]
        if "hawkears" in result.missing:
            messages.append(
                self.tr(
                    "Check the HawkEars checkpoints in the configured data directory."
                )
            )
        if "birdcode" in result.missing:
            messages.append(
                self.tr(
                    "Install BirdCODE. Global analysis requires the full 9,422-label checkpoint."
                )
            )
        if "birdnet" in result.missing:
            messages.append(
                self.tr("Install BirdNET and verify its checkpoint and label mapping.")
            )
        if result.runtime_error:
            messages.append(
                self.tr("Use an application build with the BirdCODE runtime.")
                if getattr(sys, "frozen", False)
                else self.tr(
                    'In the Python environment used by this app, run:\nhawkears init --models birdcode --dest "%1"'
                ).replace("%1", str(self._root))
            )
            messages.append(result.runtime_error)
        if result.error:
            messages.append(result.error)
        if result.unsupported:
            messages.append(
                self.tr(
                    "Choose other models or change the project selection for a new run."
                )
            )
            messages.append(
                "\n".join(
                    (
                        f"{item.common_name} ({item.species_code})"
                        if item.species_code
                        else item.common_name
                    )
                    for item in result.unsupported
                )
            )
        text = QPlainTextEdit()
        text.setReadOnly(True)
        text.setPlainText("\n\n".join(messages))
        layout.addWidget(text)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(dialog.reject)
        retry = buttons.addButton(
            self.tr("Check again"), QDialogButtonBox.ButtonRole.ActionRole
        )
        retry.clicked.connect(lambda: dialog.done(2))
        if (
            not self._resume
            and result.unsupported
            and len(result.unsupported) < self._total
        ):
            remove = buttons.addButton(
                self.tr("Remove unsupported…"), QDialogButtonBox.ButtonRole.ActionRole
            )
            remove.clicked.connect(dialog.accept)
        layout.addWidget(buttons)
        answer = dialog.exec()
        if self.result is None or result is not self.result:
            return
        if answer == 2 and self._operation:
            self.check(self._total, self._operation)
        elif answer == QDialog.DialogCode.Accepted:
            if (
                QMessageBox.question(
                    self,
                    self.tr("Change project species"),
                    self.tr(
                        "Remove %n unsupported species from the project selection? Previous runs will be preserved.",
                        None,
                        len(result.unsupported),
                    ),
                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                    QMessageBox.StandardButton.No,
                )
                == QMessageBox.StandardButton.Yes
            ):
                self.remove_requested.emit(result.unsupported)

    def shutdown(self) -> None:
        self.reset()
        self._pool.waitForDone()
