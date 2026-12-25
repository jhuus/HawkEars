"""Compact, asynchronously refreshed recording-drive statistics."""

from PySide6.QtCore import QThreadPool, QTimer, Qt, Signal, Slot
from PySide6.QtWidgets import QFrame, QGridLayout, QLabel, QMessageBox, QProgressDialog

from hawkears.gui.services.cache_space import CacheEstimate, clear_cache


def format_size(size):
    if size is None:
        return "—"
    if not size:
        return "0 B"
    for unit in ("B", "KB", "MB", "GB", "TB", "PB"):
        if size < 1000:
            break
        size /= 1000
    return f"{size:.1f} {unit}" if size < 100 and unit != "B" else f"{size:.0f} {unit}"


class CachePanel(QFrame):
    measured = Signal(int, object)
    cleared = Signal(str)

    def __init__(self, data_root):
        super().__init__()
        self.setObjectName("cacheCard")
        self.data_root = data_root
        self._pool = QThreadPool(self)
        self._pool.setMaxThreadCount(1)
        self._generation = 0
        self._key = self._estimate = self.space = None
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self.refresh)
        self._running = False
        self._grouse = False
        self._clearing = False
        self.measured.connect(self._apply, Qt.ConnectionType.QueuedConnection)
        layout = QGridLayout(self)
        layout.setContentsMargins(11, 6, 11, 6)
        layout.setVerticalSpacing(2)
        self.values = []
        for row, text in enumerate(
            (self.tr("Cache used"), self.tr("Needed"), self.tr("Disk free"))
        ):
            title = QLabel(text)
            title.setObjectName("memoryLabel" if row else "memoryTitle")
            value = QLabel("—")
            value.setObjectName("memoryValue")
            value.setAlignment(Qt.AlignmentFlag.AlignRight)
            layout.addWidget(title, row, 0)
            layout.addWidget(value, row, 1)
            self.values.append(value)
        self.setToolTip(
            self.tr(
                "Cache used includes all model configurations in this recording directory. "
                "Needed estimates additional space for uncached recordings before compression. "
                "Disk free is on the recording drive. A dash means unavailable."
            )
        )

    def configure(
        self, root, recurse=False, settings=None, *, grouse=None, force=False
    ):
        if grouse is not None:
            self._grouse = grouse
        settings = settings or {}
        location = settings.get("location") or {}
        key = (
            root,
            recurse,
            settings.get("scope"),
            settings.get("model_mode"),
            settings.get("bn_overlap"),
            settings.get("max_models"),
            settings.get("cache"),
            settings.get("songs_only"),
            location.get("path"),
            self._grouse,
        )
        if not force and key == self._key:
            return
        self._key = key
        self._generation += 1
        if self._estimate:
            self._estimate.cancelled.set()
        self._timer.stop()
        self._pool.clear()
        self._estimate = (
            CacheEstimate(root, self.data_root, recurse, settings, grouse=self._grouse)
            if root
            else None
        )
        self._apply(self._generation, None)
        if root:
            self._timer.start(300)

    def set_running(self, running):
        self._running = running
        self.refresh()

    def refresh(self):
        estimate, generation = self._estimate, self._generation
        if estimate is None or self._clearing:
            return
        self._timer.stop()
        self._pool.clear()

        def work():
            try:
                result = estimate.measure()
            except OSError:
                result = None
            self.measured.emit(generation, result)

        self._pool.start(work)

    @Slot(int, object)
    def _apply(self, generation, space):
        if generation != self._generation:
            return
        self.space = space
        used, needed, free = self.values
        used.setText(format_size(space.used if space else None))
        needed.setText(
            "~" + format_size(space.needed)
            if space and space.needed
            else format_size(space.needed if space else None)
        )
        free.setText(format_size(space.available if space else None))
        critical = bool(space and space.needed and space.needed > space.available)
        if free.property("critical") != critical:
            free.setProperty("critical", critical)
            free.style().unpolish(free)
            free.style().polish(free)
        if self._running and self._estimate and not self._clearing:
            self._timer.start(10000)

    def confirm_clear(self):
        if not self.space or not self.space.used:
            return
        root = self._estimate.root
        message = (
            self.tr(
                "Remove all HawkEars frame caches in %1 (about %2)?\n\n"
                "This affects all projects sharing this recording directory. "
                "Recordings and saved analysis results will be kept."
            )
            .replace("%1", str(root))
            .replace("%2", format_size(self.space.used))
        )
        if (
            QMessageBox.question(
                self,
                self.tr("Clear cache"),
                message,
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            != QMessageBox.StandardButton.Yes
        ):
            return
        self._clearing = True
        self._timer.stop()
        progress = QProgressDialog(self.tr("Clearing cache…"), "", 0, 0, self)
        progress.setCancelButton(None)
        progress.setWindowModality(Qt.WindowModality.ApplicationModal)
        progress.setWindowFlag(Qt.WindowType.WindowCloseButtonHint, False)

        def finished(error):
            self._clearing = False
            progress.close()
            progress.deleteLater()
            self.cleared.disconnect(finished)
            if error:
                QMessageBox.warning(self, self.tr("Could not clear cache"), error)
            self.refresh()

        def work():
            try:
                clear_cache(root)
            except OSError as exc:
                self.cleared.emit(str(exc))
            else:
                self.cleared.emit("")

        self.cleared.connect(finished, Qt.ConnectionType.QueuedConnection)
        progress.show()
        self._pool.start(work)

    def shutdown(self):
        self._generation += 1
        if self._estimate:
            self._estimate.cancelled.set()
        self._timer.stop()
        self._pool.clear()
        self._pool.waitForDone()
