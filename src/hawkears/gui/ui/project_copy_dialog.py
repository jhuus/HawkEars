"""Select and copy projects from the unversioned HawkEars installation."""

import logging
from pathlib import Path

from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from hawkears.gui.services.project_copy import copy_project, target_exists

logger = logging.getLogger(__name__)


class CopyWorker(QThread):
    progress = Signal(int)

    def __init__(self, sources: list[Path], directory: Path) -> None:
        super().__init__()
        self.sources = sources
        self.directory = directory
        self.copied: list[Path] = []
        self.errors: list[str] = []

    def run(self) -> None:
        for index, source in enumerate(self.sources, 1):
            try:
                self.copied.append(copy_project(source, self.directory))
            except FileExistsError:
                self.errors.append(
                    self.tr("Already exists: %1").replace("%1", str(source))
                )
            except Exception as error:
                logger.exception("Could not copy project %s", source)
                self.errors.append(f"{source}: {error}")
            self.progress.emit(index)


class ProjectCopyDialog(QDialog):
    def __init__(self, parent: QWidget, sources: list[Path], directory: Path) -> None:
        super().__init__(parent)
        self.directory = directory
        self.worker: CopyWorker | None = None
        self.setWindowTitle(self.tr("Copy projects from HawkEars 2.3"))
        self.resize(640, 380)
        layout = QVBoxLayout(self)
        message = QLabel(
            self.tr(
                "Choose projects to copy to HawkEars 2.4. The originals will stay usable "
                "in 2.3. Both versions will use the same audio files, so keep them in place."
            )
        )
        message.setWordWrap(True)
        layout.addWidget(message)
        destination = QLabel(self.tr("Copy to: %1").replace("%1", str(directory)))
        destination.setTextFormat(Qt.TextFormat.PlainText)
        destination.setWordWrap(True)
        layout.addWidget(destination)
        self.projects = QListWidget()
        layout.addWidget(self.projects)
        self.browse = QPushButton(self.tr("Add projects…"))
        self.browse.clicked.connect(self._browse)
        layout.addWidget(self.browse, alignment=Qt.AlignmentFlag.AlignLeft)
        self.progress = QProgressBar()
        self.progress.hide()
        layout.addWidget(self.progress)
        self.buttons = QDialogButtonBox()
        self.copy_button = self.buttons.addButton(
            self.tr("Copy projects"), QDialogButtonBox.ButtonRole.AcceptRole
        )
        self.buttons.addButton(self.tr("Skip"), QDialogButtonBox.ButtonRole.RejectRole)
        self.buttons.accepted.connect(self._start)
        self.buttons.rejected.connect(self.reject)
        layout.addWidget(self.buttons)
        self.paths: list[Path] = []
        self.projects.itemChanged.connect(self._update_button)
        self._add(sources)

    def _browse(self) -> None:
        files, _ = QFileDialog.getOpenFileNames(
            self,
            self.tr("Choose HawkEars projects"),
            "",
            self.tr("HawkEars projects (*.hawkears)"),
        )
        self._add([Path(path).resolve() for path in files])

    def _add(self, sources: list[Path]) -> None:
        for path in sources:
            if path in self.paths:
                continue
            item = QListWidgetItem(str(path))
            if target_exists(self.directory / path.name):
                item.setText(
                    self.tr("Already exists in 2.4 — %1").replace("%1", str(path))
                )
                item.setFlags(Qt.ItemFlag.NoItemFlags)
            else:
                item.setCheckState(Qt.CheckState.Checked)
            item.setToolTip(item.text())
            self.paths.append(path)
            self.projects.addItem(item)
        self._update_button()

    def _selected(self) -> list[Path]:
        return [
            path
            for i, path in enumerate(self.paths)
            if self.projects.item(i).checkState() == Qt.CheckState.Checked
        ]

    def _update_button(self) -> None:
        self.copy_button.setEnabled(bool(self._selected()))

    def _start(self) -> None:
        sources = self._selected()
        self.projects.setEnabled(False)
        self.browse.setEnabled(False)
        self.buttons.setEnabled(False)
        self.progress.setRange(0, len(sources))
        self.progress.setFormat(self.tr("Copying projects… %v / %m"))
        self.progress.show()
        self.worker = CopyWorker(sources, self.directory)
        self.worker.progress.connect(self.progress.setValue)
        self.worker.finished.connect(self.accept)
        self.worker.start()

    def reject(self) -> None:
        if self.worker is None:
            super().reject()
