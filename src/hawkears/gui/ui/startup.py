"""Startup feedback while loading the analysis libraries."""

from collections.abc import Callable
from pathlib import Path

from PySide6.QtCore import QEventLoop, Qt, QThread
from PySide6.QtWidgets import QHBoxLayout, QLabel, QVBoxLayout, QWidget

from hawkears import __version__
from hawkears.core.app_paths import is_application_ready
from hawkears.gui.ui.resources import brand_pixmap


class StartupSplash(QWidget):
    def __init__(self) -> None:
        super().__init__(None, Qt.WindowType.SplashScreen)
        self.setAttribute(Qt.WidgetAttribute.WA_QuitOnClose, False)
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        self.setWindowTitle("HawkEars")
        self.setObjectName("startup")
        self.setStyleSheet("""
            #startup { background: #faf6f1; border: 1px solid #d5c9c2; }
            #startup QLabel { color: #4f1612; font-size: 11pt; }
            #startup #title { font-size: 22pt; font-weight: bold; }
            #startup #version { font-size: 10pt; color: #795c55; }
        """)
        row = QHBoxLayout(self)
        row.setContentsMargins(32, 28, 36, 28)
        row.setSpacing(24)
        icon = QLabel()
        scale = self.devicePixelRatioF()
        size = round(88 * scale)
        logo = brand_pixmap(size, size)
        logo.setDevicePixelRatio(scale)
        icon.setPixmap(logo)
        row.addWidget(icon)
        text = QVBoxLayout()
        text.setAlignment(Qt.AlignmentFlag.AlignVCenter)
        text.setSpacing(6)
        heading = QHBoxLayout()
        title = QLabel("HawkEars")
        title.setObjectName("title")
        heading.addWidget(title)
        heading.addSpacing(2)
        version = QLabel(__version__)
        version.setObjectName("version")
        heading.addWidget(version)
        heading.addStretch()
        text.addLayout(heading)
        text.addWidget(QLabel(self.tr("Loading libraries…")))
        row.addLayout(text)


class _StartupThread(QThread):
    def __init__(self, root: Path, prepare_runtime: Callable[[], None] | None):
        super().__init__()
        self.root = root
        self.prepare_runtime = prepare_runtime
        self.ready = False
        self.error: BaseException | None = None

    def run(self) -> None:
        try:
            if self.prepare_runtime:
                self.prepare_runtime()
            # Import the analysis stack now, before building the main window.
            from hawkears.core import analyzer  # noqa: F401

            # Resolving the device here also loads PyTorch.
            self.ready = is_application_ready(self.root)
        except BaseException as error:
            self.error = error


def load_libraries(root: Path, prepare_runtime: Callable[[], None] | None) -> bool:
    """Keep Qt processing paint events until the installation check completes."""
    loop = QEventLoop()
    worker = _StartupThread(root, prepare_runtime)
    worker.finished.connect(loop.quit)
    worker.start()
    try:
        loop.exec()
    finally:
        worker.wait()
    if worker.error is not None:
        raise worker.error
    return worker.ready
