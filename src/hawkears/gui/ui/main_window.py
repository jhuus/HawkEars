"""Main window and the first-pass HawkEars desktop workflow."""

# mypy: disable-error-code="arg-type,call-overload,union-attr,assignment,attr-defined"

from collections.abc import Callable
import csv
import importlib.util
from pathlib import Path
import logging
import platform
import sqlite3
import time

import psutil
from PySide6.QtCore import (
    QBuffer,
    QByteArray,
    QElapsedTimer,
    QEvent,
    QIODevice,
    QObject,
    QSettings,
    QSignalBlocker,
    QStringListModel,
    QThread,
    QTimer,
    QUrl,
    Qt,
    qVersion,
    Signal,
    Slot,
)
from PySide6.QtGui import (
    QAction,
    QColor,
    QDesktopServices,
    QImage,
    QPainter,
    QPen,
    QPixmap,
    QKeySequence,
    QShortcut,
)
from PySide6.QtMultimedia import (
    QAudioFormat,
    QAudioSink,
    QMediaDevices,
    QtAudio,
)
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QListWidget,
    QLineEdit,
    QMainWindow,
    QMenu,
    QMessageBox,
    QProgressBar,
    QProgressDialog,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QSplitter,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QTextEdit,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from britekit.core import util
from hawkears import __version__
from hawkears.core.app_paths import ApplicationPaths, resolve_application_paths
from hawkears.core.config import BN_OVERLAPS, DEFAULT_BN_OVERLAP
from hawkears.core.config_loader import get_config
from hawkears.core.model_modes import parse_model_mode
from hawkears.gui.services.model_coverage import check_models
from hawkears.gui.ui.model_coverage import CoveragePanel
from hawkears.gui.ui.setup_dialog import SetupDialog
from hawkears.gui.services.project_copy import legacy_projects, target_exists
from hawkears.gui.ui.project_copy_dialog import ProjectCopyDialog
from hawkears.gui.database import InvalidProjectError, MigrationError, ProjectDatabase
from hawkears.gui.database.errors import OriginalSpeciesError
from hawkears.gui.database.records import (
    AnalysisRunSummary,
    DetectionResult,
    ReportSummary,
    ResumableAnalysisRun,
    ReviewQueueSummary,
    ReviewVerdict,
    Species,
    SpeciesDefinition,
    SpeciesProcessingSummary,
    ValidatedReport,
    analysis_settings,
    validate_scope,
)
from hawkears.gui.database.result_queries import (
    ResultPage,
    ResultQuery,
    ReviewPosition,
    queue_metadata,
    result_location,
)
from hawkears.gui.services.species_selection import SpeciesLookup, supports_songs_only
from hawkears.gui.services.results_loader import QueryTask, ResultsLoader
from hawkears.gui.recording_time import detection_time_of_day
from hawkears.gui.ui.analysis_run_display import (
    detection_count_text,
    run_configuration,
    run_counts,
    run_details,
    run_label,
    run_summary,
)
from hawkears.gui.diagnostics import diagnostic_directory
from hawkears.gui.services.class_catalog import ProjectCatalogs, catalog_path, load_class_catalog
from hawkears.gui.services.location_catalog import (
    LocationCatalog,
    LocationCatalogError,
)
from hawkears.gui.services.analysis_runner import DEFAULT_NUM_THREADS, AnalysisRunner
from hawkears.gui.ui.cache_panel import CachePanel
from hawkears.gui.ui.temperature_panel import TemperaturePanel
from hawkears.gui.services.analysis_run_delete_runner import AnalysisRunDeleteRunner
from hawkears.gui.services.import_runner import HawkEarsImportRunner
from hawkears.gui.services.label_export_runner import LabelExportRunner
from hawkears.gui.services.spectrogram import (
    ReviewSpectrogram,
    ReviewSpectrogramGenerator,
    colorize_spectrogram,
    filter_playback_audio,
)
from hawkears.gui.ui.location_dialog import LocationDialog, location_summary
from hawkears.gui.ui.label_export_dialog import LabelExportDialog
from hawkears.gui.ui.resources import brand_icon, brand_pixmap
from hawkears.gui.ui.review_queue_dialog import (
    ReviewQueueBatchProgress,
    ReviewQueueDialog,
    ReviewQueueInfoDialog,
    ReviewQueueModeDialog,
    ReviewQueueSpeciesDialog,
)
from hawkears.gui.ui.review_export_dialog import ReviewExportDialog
from hawkears.gui.ui.species_dialog import SpeciesDialog

logger = logging.getLogger(__name__)

PROJECT_URL = "https://github.com/jhuus/HawkEars"
RESULTS_PAGE_SIZE = 10_000


def playback_progress_us(
    audio_sink: QAudioSink,
    processed_origin_us: int,
    elapsed_origin_us: int,
    previous_processed_us: int,
) -> tuple[int, int]:
    """Return playback progress and the latest processed-audio reading."""
    processed_us = max(0, audio_sink.processedUSecs() - processed_origin_us)
    if processed_us > previous_processed_us:
        return processed_us, processed_us
    elapsed_us = max(0, audio_sink.elapsedUSecs() - elapsed_origin_us)
    return elapsed_us, processed_us


def unstalled_playback_progress_us(
    sink_progress_us: int, previous_progress_us: int, timer_progress_us: int
) -> int:
    """Keep progress monotonic, using a wall clock when sink clocks stall."""
    if sink_progress_us <= previous_progress_us:
        sink_progress_us = timer_progress_us
    return max(previous_progress_us, sink_progress_us)


def analysis_setting_defaults(paths: ApplicationPaths) -> dict[str, object]:
    """Return the GUI inference defaults for the current device."""
    config = get_config(data_root=paths.data_root)
    max_models = 4 if util.get_device() == "cuda" else 2
    return {
        "min_score": float(config.infer.min_score),
        "max_models": max_models,
        "num_threads": DEFAULT_NUM_THREADS,
        "segment_len": config.infer.segment_len,
        "max_label_length": config.hawkears.max_label_length,
        "min_label_length": getattr(config.hawkears, "min_label_length", None),
    }


def page_header(
    title: str, subtitle: str, help_requested: object | None = None
) -> tuple[QWidget, QVBoxLayout]:
    page = QWidget()
    layout = QVBoxLayout(page)
    layout.setContentsMargins(30, 25, 30, 25)
    layout.setSpacing(18)
    title_label = QLabel(title)
    title_label.setObjectName("pageTitle")
    subtitle_label = QLabel(subtitle)
    subtitle_label.setObjectName("pageSubtitle")
    heading = QHBoxLayout()
    heading.addWidget(title_label)
    heading.addStretch()
    if help_requested is not None:
        help_button = QPushButton(QApplication.translate("PageHeader", "Help"))
        help_button.setToolTip(
            QApplication.translate("PageHeader", "Open help for this page (F1)")
        )
        help_button.clicked.connect(help_requested)  # type: ignore[arg-type]
        heading.addWidget(help_button)
    layout.addLayout(heading)
    layout.addWidget(subtitle_label)
    return page, layout


def card_layout() -> tuple[QFrame, QVBoxLayout]:
    frame = QFrame()
    frame.setProperty("card", True)
    layout = QVBoxLayout(frame)
    layout.setContentsMargins(18, 16, 18, 16)
    layout.setSpacing(12)
    return frame, layout


def section_title(text: str) -> QLabel:
    label = QLabel(text)
    label.setObjectName("sectionTitle")
    return label


class NumericTableWidgetItem(QTableWidgetItem):
    """A formatted table value that retains numeric sorting."""

    def __init__(self, value: float, decimals: int = 1) -> None:
        super().__init__(f"{value:.{decimals}f}")
        self.setData(Qt.ItemDataRole.UserRole, value)

    def __lt__(self, other: QTableWidgetItem) -> bool:
        left = self.data(Qt.ItemDataRole.UserRole)
        right = other.data(Qt.ItemDataRole.UserRole)
        if left is not None and right is not None:
            return float(left) < float(right)
        return super().__lt__(other)


class WelcomePage(QWidget):
    create_requested = Signal()
    open_requested = Signal()
    recent_open_requested = Signal(object)

    def __init__(self) -> None:
        super().__init__()
        outer = QVBoxLayout(self)
        outer.setContentsMargins(60, 45, 60, 45)
        outer.addStretch()

        panel, layout = card_layout()
        panel.setMaximumWidth(720)
        heading = QLabel(self.tr("Start a HawkEars project"))
        heading.setObjectName("pageTitle")
        description = QLabel(
            self.tr(
                "Bring recordings, target species, analysis results, and review work "
                "together in one place."
            )
        )
        description.setObjectName("pageSubtitle")
        description.setWordWrap(True)
        layout.addWidget(heading)
        layout.addWidget(description)
        layout.addSpacing(12)

        actions = QHBoxLayout()
        create = QPushButton(self.tr("Create project"))
        create.setProperty("primary", True)
        create.clicked.connect(self.create_requested)
        open_button = QPushButton(self.tr("Open project"))
        open_button.clicked.connect(self.open_requested)
        actions.addWidget(create)
        actions.addWidget(open_button)
        actions.addStretch()
        layout.addLayout(actions)

        note = QLabel(self.tr("Projects are stored as portable SQLite files."))
        note.setObjectName("muted")
        note.setWordWrap(True)
        layout.addWidget(note)

        self.recent_panel = QWidget()
        recent_layout = QVBoxLayout(self.recent_panel)
        recent_layout.setContentsMargins(0, 8, 0, 0)
        recent_layout.setSpacing(6)
        recent_layout.addWidget(section_title(self.tr("Recent projects")))
        self.recent_projects_layout = QVBoxLayout()
        self.recent_projects_layout.setSpacing(6)
        recent_layout.addLayout(self.recent_projects_layout)
        self._recent_buttons: list[QPushButton] = []
        self.recent_panel.setVisible(False)
        layout.addWidget(self.recent_panel)

        centered = QHBoxLayout()
        centered.addStretch()
        centered.addWidget(panel)
        centered.addStretch()
        outer.addLayout(centered)
        outer.addStretch()

    def configure_recent_projects(self, paths: list[Path]) -> None:
        for button in self._recent_buttons:
            self.recent_projects_layout.removeWidget(button)
            button.deleteLater()
        self._recent_buttons.clear()
        for path in paths[:3]:
            button = QPushButton(f"{path.stem}  —  {path.parent}")
            button.setToolTip(str(path))
            button.setStyleSheet("text-align: left; padding: 8px 10px;")
            button.clicked.connect(
                lambda checked=False, project_path=path: self.recent_open_requested.emit(
                    project_path
                )
            )
            self.recent_projects_layout.addWidget(button)
            self._recent_buttons.append(button)
        self.recent_panel.setVisible(bool(self._recent_buttons))


class ProjectPage(QWidget):
    analysis_scope_changed = Signal(str)
    recording_scope_changed = Signal(object, bool)
    edit_species_requested = Signal()
    help_requested = Signal(str)

    def __init__(self) -> None:
        super().__init__()
        page, outer = page_header(
            self.tr("Project"),
            self.tr(
                "Choose the species and recordings that define the analysis scope."
            ),
            lambda: self.help_requested.emit("project"),
        )
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(page)

        scope_card, scope_layout = card_layout()
        row = QHBoxLayout()
        row.addWidget(section_title(self.tr("Analysis scope")))
        self.analysis_scope = QComboBox()
        self.analysis_scope.addItem(self.tr("Canada / Northern USA"), "canada")
        self.analysis_scope.addItem(self.tr("Global"), "global")
        self.analysis_scope.currentIndexChanged.connect(
            lambda: self.analysis_scope_changed.emit(self.analysis_scope.currentData())
        )
        row.addWidget(self.analysis_scope)
        self.scope_description = QLabel()
        self.scope_description.setWordWrap(True)
        self.scope_description.setObjectName("muted")
        row.addWidget(self.scope_description, 1)
        scope_layout.addLayout(row)
        outer.addWidget(scope_card)
        self.configure_scope("canada", locked=False)

        content = QHBoxLayout()
        species_card, species_layout = card_layout()
        self.species_heading = section_title(self.tr("Target species"))
        species_layout.addWidget(self.species_heading)
        species_layout.addWidget(
            QLabel(self.tr("Species used to focus analysis and review."))
        )
        self.species_list = QLabel("")
        self.species_list.setWordWrap(True)
        self.species_list.setTextFormat(Qt.TextFormat.PlainText)
        species_layout.addWidget(self.species_list)
        species_layout.addStretch()
        self.edit_species_button = QPushButton(self.tr("Edit species…"))
        self.edit_species_button.clicked.connect(self.edit_species_requested)
        species_layout.addWidget(self.edit_species_button)
        content.addWidget(species_card, 2)

        recordings_card, recordings_layout = card_layout()
        recordings_layout.addWidget(section_title(self.tr("Recording directory")))
        description = QLabel(
            self.tr(
                "HawkEars will analyze supported audio files in this directory. "
                "Recordings are discovered when analysis begins."
            )
        )
        description.setWordWrap(True)
        description.setObjectName("muted")
        recordings_layout.addWidget(description)

        directory_row = QHBoxLayout()
        self.directory_field = QLineEdit()
        self.directory_field.setReadOnly(True)
        self.directory_field.setPlaceholderText(
            self.tr("No recording directory selected")
        )
        self.browse_button = QPushButton(self.tr("Choose directory…"))
        self.browse_button.setProperty("primary", True)
        self.browse_button.clicked.connect(self._choose_directory)
        self.clear_button = QPushButton(self.tr("Clear"))
        self.clear_button.clicked.connect(self._clear_directory)
        directory_row.addWidget(self.directory_field, 1)
        directory_row.addWidget(self.browse_button)
        directory_row.addWidget(self.clear_button)
        recordings_layout.addLayout(directory_row)

        self.recurse_checkbox = QCheckBox(
            self.tr("Include recordings in subdirectories (recurse)")
        )
        self.recurse_checkbox.toggled.connect(self._scope_edited)
        recordings_layout.addWidget(self.recurse_checkbox)
        self.directory_status = QLabel(
            self.tr(
                "Choose the top-level directory containing this project's recordings."
            )
        )
        self.directory_status.setObjectName("muted")
        self.directory_status.setWordWrap(True)
        recordings_layout.addWidget(self.directory_status)
        recordings_layout.addStretch()
        content.addWidget(recordings_card, 3)
        outer.addLayout(content, 1)

        self._directory: Path | None = None
        self._browse_root = Path.cwd()

    def configure_scope(self, scope: str, *, locked: bool) -> None:
        self.analysis_scope.blockSignals(True)
        self.analysis_scope.setCurrentIndex(self.analysis_scope.findData(scope))
        self.analysis_scope.blockSignals(False)
        self.analysis_scope.setEnabled(not locked)
        tooltip = (
            self.tr(
                "Saved runs or detections lock the analysis scope. "
                "Choose File → New project… to use a different scope."
            )
            if locked
            else ""
        )
        self.analysis_scope.setToolTip(tooltip)
        self.scope_description.setToolTip(tooltip)
        self.scope_description.setText(
            self.tr("Saved runs or detections lock this scope.")
            if locked
            else (
                self.tr(
                    "Regional species, occurrence filtering and Canadian heuristics."
                )
                if scope == "canada"
                else self.tr(
                    "Worldwide BirdNET catalog. Coverage depends on the models. Regional filtering is unavailable."
                )
            )
        )

    def configure_species_summary(
        self, species_names: list[str], *, selection_enabled: bool
    ) -> None:
        self.species_heading.setText(
            self.tr("Target species (%n)", None, len(species_names))
        )
        displayed = species_names[:6]
        summary = "\n\n".join(f"●  {name}" for name in displayed)
        if len(species_names) > len(displayed):
            summary += "\n\n" + self.tr(
                "+ %n more", None, len(species_names) - len(displayed)
            )
        self.species_list.setText(summary or self.tr("No target species selected."))
        self.edit_species_button.setEnabled(selection_enabled)

    def configure_recording_scope(
        self,
        directory: Path | None,
        *,
        recurse: bool,
        browse_root: Path,
        editable: bool,
    ) -> None:
        self._directory = directory
        self._browse_root = browse_root
        self.directory_field.setText(str(directory) if directory else "")
        self.recurse_checkbox.blockSignals(True)
        self.recurse_checkbox.setChecked(recurse)
        self.recurse_checkbox.blockSignals(False)
        self.browse_button.setEnabled(editable)
        self.clear_button.setEnabled(editable and directory is not None)
        self.recurse_checkbox.setEnabled(editable)
        if directory is None:
            self.directory_status.setText(
                self.tr(
                    "Choose the top-level directory containing this project's recordings."
                )
            )
        elif directory.is_dir():
            scope = (
                self.tr("including subdirectories")
                if recurse
                else self.tr("in this directory only")
            )
            self.directory_status.setText(
                self.tr("Ready to analyze recordings %1.").replace("%1", scope)
            )
        else:
            self.directory_status.setText(
                self.tr(
                    "This directory is currently unavailable. Choose a new location."
                )
            )

    def _choose_directory(self) -> None:
        initial = self._directory if self._directory is not None else self._browse_root
        path = QFileDialog.getExistingDirectory(
            self,
            self.tr("Choose recording directory"),
            str(initial),
        )
        if path:
            self._directory = Path(path).resolve()
            self.directory_field.setText(str(self._directory))
            self.clear_button.setEnabled(True)
            self._scope_edited()

    def _clear_directory(self) -> None:
        self._directory = None
        self.directory_field.clear()
        self.clear_button.setEnabled(False)
        self._scope_edited()

    def _scope_edited(self) -> None:
        self.recording_scope_changed.emit(
            self._directory, self.recurse_checkbox.isChecked()
        )


class AnalysisPage(QWidget):
    results_requested = Signal(int)
    manage_run_requested = Signal(int)
    settings_changed = Signal(object)
    run_requested = Signal()
    resume_requested = Signal(int)
    cancel_requested = Signal()
    import_requested = Signal(object)
    help_requested = Signal(str)

    def __init__(self, application_paths: ApplicationPaths | None = None) -> None:
        super().__init__()
        paths = application_paths or resolve_application_paths()
        self._analysis_scope = "canada"
        self._default_settings = analysis_setting_defaults(paths)
        self._data_root = paths.data_root
        self._location_catalog_path = paths.data_directory / "locations.db"
        self._browse_directory = paths.data_root
        self._recording_directory: Path | None = None
        self._location_settings: dict[str, object] = {"mode": "none"}
        page, outer = page_header(
            self.tr("Analyze"),
            self.tr(
                "Configure HawkEars inference and run it across the project recordings."
            ),
            lambda: self.help_requested.emit("analyze"),
        )
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(page)

        columns = QHBoxLayout()
        settings_card, settings = card_layout()
        settings.addWidget(section_title(self.tr("Inference settings")))
        form = QFormLayout()
        device = util.get_device()
        if device == "cuda":
            device_name = self.tr("GPU (CUDA)")
        elif device == "mps":
            device_name = self.tr("Apple MPS")
        elif importlib.util.find_spec("openvino") is not None:
            device_name = self.tr("CPU (OpenVINO)")
        else:
            device_name = self.tr("CPU (PyTorch)")
        self._device_name = device_name
        self._uses_cpu_openvino = (
            device == "cpu" and importlib.util.find_spec("openvino") is not None
        )
        self.inference_device = QLabel(device_name)
        self.inference_device.setObjectName("muted")
        self.threshold = QDoubleSpinBox()
        self.threshold.setRange(0, 1)
        self.threshold.setSingleStep(0.05)
        self.threshold.setValue(float(self._default_settings["min_score"]))
        self.threshold.setDecimals(2)
        self.model_mode = QComboBox()
        for label, mode in (
            (self.tr("HawkEars"), "hawkears"),
            (self.tr("BirdCODE"), "birdcode"),
            (self.tr("BirdNET"), "birdnet"),
            (self.tr("HawkEars + BirdCODE"), "hawkears+birdcode"),
            (self.tr("HawkEars + BirdNET"), "hawkears+birdnet"),
            (self.tr("BirdCODE + BirdNET"), "birdcode+birdnet"),
            (self.tr("HawkEars + BirdCODE + BirdNET"), "hawkears+birdcode+birdnet"),
        ):
            self.model_mode.addItem(label, mode)
        self._target_species: tuple[Species, ...] = ()
        self._project_path: Path | None = None
        self.coverage = CoveragePanel(self._data_root)
        self.resume_coverage = CoveragePanel(self._data_root, resume=True)
        self.model_install_buttons = {}
        for family, label in (
            ("birdcode", self.tr("Install BirdCODE…")),
            ("birdnet", self.tr("Install BirdNET…")),
        ):
            button = QPushButton(label)
            button.clicked.connect(
                lambda _checked=False, family=family: self._install_model(family)
            )
            self.model_install_buttons[family] = button
        self.models = QSpinBox()
        self.models.setRange(1, 4)
        self.models.setValue(int(self._default_settings["max_models"]))
        self.threads = QSpinBox()
        self.threads.setRange(1, 32)
        self.threads.setValue(int(self._default_settings["num_threads"]))
        self.output = QComboBox()
        self.output.addItem(self.tr("Variable-length labels"), None)
        self.output.addItem(self.tr("Fixed-length segments"), "fixed")
        self.segment_length = QDoubleSpinBox()
        self.segment_length.setRange(0.5, 600)
        self.segment_length.setSingleStep(0.5)
        self.segment_length.setDecimals(1)
        self.segment_length.setValue(3.0)
        self.segment_length.setSuffix(self.tr(" seconds"))
        self.segment_length.setEnabled(False)
        self.max_label_length = QDoubleSpinBox()
        self.max_label_length.setRange(0, 600)
        self.max_label_length.setDecimals(0)
        self.max_label_length.setSuffix(self.tr(" seconds"))
        self.max_label_length.setSpecialValueText(self.tr("No limit"))
        self.min_label_length = QDoubleSpinBox()
        self.min_label_length.setRange(0, 600)
        self.min_label_length.setSingleStep(0.25)
        self.min_label_length.setDecimals(2)
        self.min_label_length.setSuffix(self.tr(" seconds"))
        self.threshold.setToolTip(
            self.tr("Exclude detections whose confidence score is below this value.")
        )
        self.models.setToolTip(
            self.tr(
                "Choose how many HawkEars models to use. Using more models improves "
                "accuracy, but takes longer and uses more memory."
            )
        )
        self.threads.setToolTip(
            self.tr(
                "Process this many recordings concurrently. Increasing worker threads "
                "may reduce elapsed time, but uses more memory. There is usually little "
                "benefit to using more than three worker threads."
            )
        )
        self.output.setToolTip(
            self.tr("Choose either variable- or fixed-length detection labels.")
        )
        self.max_label_length.setToolTip(
            self.tr(
                "Set a maximum variable-label length. Longer detections are split "
                "into multiple labels."
            )
        )
        self.min_label_length.setToolTip(
            self.tr(
                "Omit variable-length labels shorter than this duration. "
                "Set to zero to keep labels of any length."
            )
        )
        form.addRow(self.tr("Inference device"), self.inference_device)
        form.addRow(self.tr("Models"), self.model_mode)
        for button in self.model_install_buttons.values():
            form.addRow(button)
        form.addRow(self.tr("Minimum score"), self.threshold)
        self.songs_only_checkbox = QCheckBox(self.tr("Songs only"))
        self.songs_only_checkbox.toggled.connect(self._emit_settings)
        form.addRow("", self.songs_only_checkbox)
        form.addRow(self.tr("HawkEars models"), self.models)
        self.bn_overlap = QComboBox()
        for seconds in BN_OVERLAPS:
            self.bn_overlap.addItem(
                self.tr("%1 s").replace("%1", str(seconds)), seconds
            )
        self.bn_overlap.setCurrentIndex(self.bn_overlap.findData(DEFAULT_BN_OVERLAP))
        self.bn_overlap.setToolTip(
            self.tr(
                "Overlap between three-second BirdNET inputs. Smaller values "
                "speed up analysis but may reduce accuracy."
            )
        )
        self.bn_overlap_label = QLabel(self.tr("BirdNET overlap"))
        form.addRow(self.bn_overlap_label, self.bn_overlap)
        form.addRow(self.tr("Worker threads"), self.threads)
        form.addRow(self.tr("Label format"), self.output)
        self.segment_length_label = QLabel(self.tr("Fixed segment length"))
        self.segment_length_label.setEnabled(False)
        form.addRow(self.segment_length_label, self.segment_length)
        self.min_label_length_label = QLabel(self.tr("Minimum variable label length"))
        form.addRow(self.min_label_length_label, self.min_label_length)
        self.max_label_length_label = QLabel(self.tr("Maximum variable label length"))
        form.addRow(self.max_label_length_label, self.max_label_length)
        settings.addLayout(form)
        self.location_heading = section_title(self.tr("Location"))
        settings.addWidget(self.location_heading)
        self.location_summary = QLabel(self.tr("No location logic"))
        self.location_summary.setWordWrap(True)
        self.location_summary.setObjectName("muted")
        settings.addWidget(self.location_summary)
        self.location_button = QPushButton(self.tr("Configure location…"))
        self.location_button.clicked.connect(self._edit_location)
        settings.addWidget(self.location_button)
        settings.addStretch()
        columns.addWidget(settings_card, 2)
        self.settings_controls = (
            self.songs_only_checkbox,
            self.threshold,
            self.model_mode,
            self.models,
            self.bn_overlap,
            self.threads,
            self.output,
            self.segment_length,
            self.min_label_length,
            self.max_label_length,
            self.location_button,
        )

        run_card, run = card_layout()
        self.run_heading = section_title(self.tr("Start a new analysis"))
        run.addWidget(self.run_heading)
        self.scope_summary = QLabel()
        self.scope_summary.setWordWrap(True)
        run.addWidget(self.scope_summary)
        self.global_notice = QLabel(
            self.tr(
                "Global scope uses the worldwide catalog without regional occurrence "
                "filtering or Canadian heuristics."
            )
        )
        self.global_notice.setObjectName("muted")
        self.global_notice.setWordWrap(True)
        self.global_notice.hide()
        run.addWidget(self.global_notice)
        run.addWidget(self.coverage)
        details = QLabel(
            self.tr(
                "Start a new run using the current settings on the left. "
                "Previous runs and their results are preserved."
            )
        )
        details.setWordWrap(True)
        details.setObjectName("muted")
        run.addWidget(details)
        self.cache_checkbox = QCheckBox(self.tr("Cache inference results"))
        self.cache_checkbox.setChecked(True)
        self.cache_checkbox.setToolTip(
            self.tr(
                "Save frame scores in HawkEars-cache in the recording directory. "
                "Reuse them when changing thresholds or species. Turn off to bypass the cache without deleting it."
            )
        )
        self.cache_checkbox.toggled.connect(self._emit_settings)
        run.addWidget(self.cache_checkbox)
        self.settings_controls += (self.cache_checkbox,)
        self.status = QLabel(self.tr("Not started"))
        self.status.setWordWrap(True)
        self.status.setVisible(False)
        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        self.progress.setVisible(False)
        self.run_button = QPushButton(self.tr("Start new run"))
        self.run_button.setProperty("primary", True)
        self.run_button.clicked.connect(self._start_run)
        self.resume_button = QPushButton(self.tr("Resume incomplete run"))
        self.resume_button.setVisible(False)
        self.resume_button.clicked.connect(self._start_resume)
        self.import_button = QPushButton(self.tr("Import analysis results…"))
        self.import_button.clicked.connect(self._choose_import_directory)
        self.cancel_button = QPushButton(self.tr("Cancel"))
        self.cancel_button.setVisible(False)
        self.cancel_button.clicked.connect(self._request_cancel)
        actions = QHBoxLayout()
        actions.addStretch()
        actions.addWidget(self.import_button)
        actions.addWidget(self.run_button)
        run.addLayout(actions)
        self.activity_heading = section_title(self.tr("Current activity"))
        self.activity_heading.hide()
        run.addWidget(self.activity_heading)
        run.addWidget(self.status)
        run.addWidget(self.progress)
        activity_actions = QHBoxLayout()
        activity_actions.addStretch()
        activity_actions.addWidget(self.cancel_button)
        run.addLayout(activity_actions)

        run.addSpacing(24)
        run.addWidget(section_title(self.tr("Previous runs")))
        self.previous_run = QComboBox()
        self.previous_run.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self.previous_run.setMinimumContentsLength(20)
        self.previous_run.currentIndexChanged.connect(self._previous_run_changed)
        run.addWidget(self.previous_run)
        self.previous_summary = QLabel(self.tr("No previous runs."))
        self.previous_summary.setWordWrap(True)
        self.previous_summary.setTextFormat(Qt.TextFormat.PlainText)
        run.addWidget(self.previous_summary)
        self.resume_explanation = QLabel(
            self.tr(
                "Resume uses this run's original settings and skips completed "
                "recordings. The worker count and cache option use the current settings."
            )
        )
        self.resume_explanation.setWordWrap(True)
        self.resume_explanation.hide()
        run.addWidget(self.resume_explanation)
        run.addWidget(self.resume_coverage)
        history_actions = QHBoxLayout()
        self.view_results_button = QPushButton(self.tr("View results"))
        self.view_results_button.clicked.connect(
            lambda: self.results_requested.emit(int(self.previous_run.currentData()))
        )
        self.manage_run_button = QPushButton(self.tr("Manage runs…"))
        self.manage_run_button.setToolTip(
            self.tr("View saved settings and errors, rename, or delete this run.")
        )
        self.manage_run_button.clicked.connect(
            lambda: self.manage_run_requested.emit(int(self.previous_run.currentData()))
        )
        history_actions.addWidget(self.view_results_button)
        history_actions.addWidget(self.manage_run_button)
        history_actions.addStretch()
        history_actions.addWidget(self.resume_button)
        run.addLayout(history_actions)
        run.addStretch()
        columns.addWidget(run_card, 3)
        outer.addLayout(columns, 1)

        self._running = False
        self._run_started_at: float | None = None
        self._loading = False
        self._scope_ready = False
        self._import_ready = False
        self._editable = False
        self._resumable_run_id: int | None = None
        self._previous_runs: dict[int, AnalysisRunSummary] = {}
        self.coverage.changed.connect(self._update_readiness)
        self.resume_coverage.changed.connect(self._update_readiness)
        self.configure_runs([])
        self.model_mode.currentIndexChanged.connect(self._model_mode_changed)
        self._update_model_controls()
        self.threshold.valueChanged.connect(self._threshold_changed)
        self.models.valueChanged.connect(self._model_mode_changed)
        self.bn_overlap.currentIndexChanged.connect(self._emit_settings)
        self.threads.valueChanged.connect(self._emit_settings)
        self.output.currentIndexChanged.connect(self._label_format_changed)
        self.segment_length.valueChanged.connect(self._emit_settings)
        self.min_label_length.valueChanged.connect(self._emit_settings)
        self.max_label_length.valueChanged.connect(self._max_label_length_changed)

    def configure(
        self,
        settings: dict[str, object],
        *,
        recording_directory: Path | None,
        recurse: bool,
        target_species: list[Species],
        editable: bool,
        project_path: Path | None = None,
        project_directory: Path | None = None,
    ) -> None:
        self._loading = True
        self._analysis_scope = validate_scope(settings.get("scope", "canada"))
        self._target_species = tuple(target_species)
        self._project_path = project_path
        species_count = len(target_species)
        defaults = self._default_settings
        self.cache_checkbox.setChecked(bool(settings.get("cache", True)))
        self.threshold.setValue(float(settings.get("min_score", defaults["min_score"])))
        self.models.setValue(int(settings.get("max_models", defaults["max_models"])))
        index = self.model_mode.findData(settings.get("model_mode", "hawkears"))
        self.model_mode.setCurrentIndex(max(index, 0))
        overlap = settings.get("bn_overlap", DEFAULT_BN_OVERLAP)
        self.bn_overlap.setCurrentIndex(
            self.bn_overlap.findData(
                overlap if overlap in BN_OVERLAPS else DEFAULT_BN_OVERLAP
            )
        )
        self.threads.setValue(int(settings.get("num_threads", defaults["num_threads"])))
        segment_len = settings.get("segment_len", defaults["segment_len"])
        self.output.setCurrentIndex(1 if segment_len is not None else 0)
        self.segment_length.setValue(
            float(segment_len) if segment_len is not None else 3.0
        )
        maximum = settings.get("max_label_length", defaults["max_label_length"])
        self.max_label_length.setValue(float(maximum) if maximum is not None else 0)
        minimum = settings.get("min_label_length", defaults.get("min_label_length"))
        self.min_label_length.setValue(float(minimum) if minimum is not None else 0)
        regional = self._analysis_scope == "canada"
        self.songs_only_checkbox.setChecked(
            regional and bool(settings.get("songs_only", False))
        )
        self.songs_only_checkbox.setToolTip(
            self.tr(
                "Keep only songs for birds marked Yes in the Songs only column of the target species list. "
                "Other species are unaffected."
            )
            if regional
            else self.tr("Songs only is available in Canada / Northern USA projects.")
        )
        self.global_notice.setVisible(not regional)
        self.location_heading.setVisible(regional)
        self.location_button.setVisible(regional)
        self.location_summary.setVisible(regional)
        location = settings.get("location") if regional else None
        self._location_settings = (
            dict(location) if isinstance(location, dict) else {"mode": "none"}
        )
        if project_directory is not None:
            self._browse_directory = project_directory
        self._recording_directory = recording_directory
        self._update_location_summary()
        self._loading = False
        self._editable = editable
        for control in self.settings_controls:
            control.setEnabled(editable)
        self.songs_only_checkbox.setEnabled(editable and regional)
        self._update_label_controls()

        missing: list[str] = []
        if recording_directory is None:
            missing.append(self.tr("a recording directory"))
        elif not recording_directory.is_dir():
            missing.append(self.tr("an available recording directory"))
        if species_count == 0:
            missing.append(self.tr("at least one target species"))
        scope_complete = not missing
        self._scope_ready = scope_complete and editable
        self._import_ready = (
            recording_directory is not None
            and recording_directory.is_dir()
            and species_count > 0
            and editable
        )
        if missing:
            self.scope_summary.setText(
                self.tr("Choose %1.").replace("%1", self.tr(" and ").join(missing))
            )
        else:
            directory_scope = (
                self.tr("including subdirectories")
                if recurse
                else self.tr("top-level files only")
            )
            self.scope_summary.setText(
                self.tr("%1  ·  %2  ·  %n target species", None, species_count)
                .replace("%1", str(recording_directory))
                .replace("%2", directory_scope)
            )
        self._update_model_controls()
        if not self._running:
            self.import_button.setEnabled(self._import_ready)

    def current_settings(self) -> dict[str, object]:
        maximum = self.max_label_length.value()
        minimum = self.min_label_length.value()
        fixed_length = self.output.currentData() == "fixed"
        return {
            "scope": self._analysis_scope,
            "min_score": self.threshold.value(),
            "cache": self.cache_checkbox.isChecked(),
            "songs_only": self.songs_only_checkbox.isChecked(),
            "max_models": self.models.value(),
            "model_mode": self.model_mode.currentData(),
            "bn_overlap": self.bn_overlap.currentData(),
            "num_threads": self.threads.value(),
            "segment_len": self.segment_length.value() if fixed_length else None,
            "max_label_length": (maximum if not fixed_length and maximum > 0 else None),
            "min_label_length": (minimum if not fixed_length and minimum > 0 else None),
            "location": dict(self._location_settings),
        }

    def cache_settings(self) -> dict[str, object]:
        settings = self.current_settings()
        if settings["songs_only"]:
            settings["songs_only"] = any(
                supports_songs_only(item.canonical_key) for item in self._target_species
            )
        return settings

    def configure_resume(self, run: ResumableAnalysisRun | None) -> None:
        """Offer to continue the selected run from recording checkpoints."""
        self._resumable_run_id = run.id if run is not None else None
        self.resume_button.setVisible(run is not None)
        self.resume_explanation.setVisible(run is not None)
        self.resume_coverage.reset()
        if run is None:
            self._update_readiness()
            return
        self.resume_button.setText(self.tr("Resume run %1").replace("%1", str(run.id)))
        self.resume_button.setToolTip(
            self.tr(
                "Continue with the run's original inference settings and the "
                "current worker count and cache option. Completed recordings "
                "will be skipped."
            )
        )
        path = self._project_path
        if path is None:
            self.resume_button.setEnabled(not self._running)
            return
        root, openvino = self._data_root, self._uses_cpu_openvino
        run_id = run.id

        def check_resume():
            database = ProjectDatabase(path)
            return check_models(
                root,
                database.analysis.settings(run_id),
                database.species.list_for_analysis_run(run_id),
                openvino=openvino,
            )

        self.resume_coverage.check(0, check_resume)

    def configure_runs(
        self, runs: list[AnalysisRunSummary], selected_run_id: int | None = None
    ) -> None:
        current = (
            selected_run_id
            if selected_run_id is not None
            else self.previous_run.currentData()
        )
        self._previous_runs = {run.id: run for run in runs}
        self.previous_run.blockSignals(True)
        self.previous_run.clear()
        for run in runs:
            self.previous_run.addItem(run_label(run), run.id)
        self.previous_run.setCurrentIndex(max(0, self.previous_run.findData(current)))
        self.previous_run.blockSignals(False)
        self._previous_run_changed()

    def _previous_run_changed(self) -> None:
        run = self._previous_runs.get(self.previous_run.currentData())
        self.previous_summary.setText(
            run_summary(run) if run is not None else self.tr("No previous runs.")
        )
        self.view_results_button.setEnabled(run is not None and not self._running)
        self.manage_run_button.setEnabled(run is not None and not self._running)
        self.configure_resume(
            ResumableAnalysisRun(
                run.id, run.status, run.completed_recordings, run.total_recordings
            )
            if run is not None and run.resumable
            else None
        )

    def _set_activity_visible(self, visible: bool) -> None:
        self._update_readiness()
        self.activity_heading.setVisible(visible)
        self.status.setVisible(visible)
        self.progress.setVisible(visible)
        self.previous_run.setEnabled(not visible)
        has_run = self.previous_run.currentData() is not None
        self.view_results_button.setEnabled(has_run and not visible)
        self.manage_run_button.setEnabled(has_run and not visible)

    def _update_location_summary(self) -> None:
        catalog = None
        if self._location_catalog_path.is_file():
            try:
                catalog = LocationCatalog(self._location_catalog_path)
            except (OSError, LocationCatalogError):
                pass
        self.location_summary.setText(
            location_summary(self._location_settings, catalog)
        )

    def _edit_location(self) -> None:
        try:
            catalog = LocationCatalog(self._location_catalog_path)
        except (OSError, LocationCatalogError) as error:
            QMessageBox.critical(
                self,
                self.tr("HawkEars setup required"),
                self.tr(
                    "Root directory is not configured for HawkEars. "
                    "Run 'hawkears init' to set it up."
                )
                + "\n\n"
                + str(error),
            )
            return
        dialog = LocationDialog(
            catalog,
            self._location_settings,
            browse_directory=self._browse_directory,
            parent=self,
        )
        if dialog.exec():
            self._location_settings = dialog.location_settings()
            self._update_location_summary()
            self._emit_settings()

    def _emit_settings(self) -> None:
        if not self._loading:
            self.settings_changed.emit(self.current_settings())

    def _label_format_changed(self) -> None:
        self._update_label_controls()
        self._emit_settings()

    def _threshold_changed(self) -> None:
        self._update_label_controls()
        self._emit_settings()

    def _max_label_length_changed(self) -> None:
        maximum = self.max_label_length.value()
        self.min_label_length.setMaximum(maximum if maximum > 0 else 600)
        self._emit_settings()

    def _update_label_controls(self) -> None:
        zero_threshold = self.threshold.value() == 0
        if zero_threshold and self.output.currentData() != "fixed":
            blocked = self.output.blockSignals(True)
            self.output.setCurrentIndex(1)
            self.output.blockSignals(blocked)
        fixed_length = self.output.currentData() == "fixed"
        self.output.setEnabled(self._editable and not zero_threshold)
        self.segment_length.setEnabled(self._editable and fixed_length)
        self.segment_length_label.setEnabled(self._editable and fixed_length)
        self.min_label_length.setEnabled(self._editable and not fixed_length)
        self.min_label_length_label.setEnabled(self._editable and not fixed_length)
        self.max_label_length.setEnabled(self._editable and not fixed_length)
        self.max_label_length_label.setEnabled(self._editable and not fixed_length)

    def _update_model_controls(self) -> None:
        mode = str(self.model_mode.currentData())
        families = parse_model_mode(mode)
        uses_hawkears = "hawkears" in families
        self.models.setEnabled(self._editable and uses_hawkears)
        self.bn_overlap.setEnabled(self._editable and "birdnet" in families)
        self.bn_overlap_label.setEnabled(self._editable and "birdnet" in families)
        device_name = self._device_name
        if self._uses_cpu_openvino and families != ("hawkears",):
            device_name = (
                self.tr("CPU (OpenVINO and PyTorch)")
                if uses_hawkears
                else self.tr("CPU (PyTorch)")
            )
        self.inference_device.setText(device_name)
        targets = self._target_species
        if not targets:
            self.coverage.reset()
            self._update_readiness()
            return
        settings = self.current_settings()
        root, openvino = self._data_root, self._uses_cpu_openvino
        self.coverage.check(
            len(targets),
            lambda: check_models(root, settings, targets, openvino=openvino),
        )

    def _update_readiness(self) -> None:
        idle = not self._running
        self.run_button.setEnabled(idle and self._scope_ready and self.coverage.ready)
        self.resume_button.setEnabled(
            idle
            and self._resumable_run_id is not None
            and (self._project_path is None or self.resume_coverage.ready)
        )
        missing = set()
        for panel in (self.coverage, self.resume_coverage):
            panel.setEnabled(idle)
            if panel.result:
                missing.update(panel.result.missing)
        for family, button in self.model_install_buttons.items():
            button.setVisible(family in missing)
            button.setEnabled(self._editable and idle)

    def clear_checks(self) -> None:
        self._project_path = None
        self._target_species = ()
        self.coverage.reset()
        self.resume_coverage.reset()
        self._update_readiness()

    def _model_mode_changed(self) -> None:
        if not self._loading:
            self._update_model_controls()
            self._emit_settings()

    def _install_model(self, family: str) -> None:
        dialog = SetupDialog(self._data_root, models=family, parent=self)
        dialog.exec()
        self._update_model_controls()
        self._previous_run_changed()

    def _start_run(self) -> None:
        if not self._scope_ready or self._running or not self.coverage.ready:
            return
        self._running = True
        self.activity_heading.setText(self.tr("Current activity · New run"))
        self._set_activity_visible(True)
        self._run_started_at = time.monotonic()
        self.progress.setValue(0)
        self.status.setText(self.tr("Preparing models…"))
        self.run_button.setEnabled(False)
        self.resume_button.setEnabled(False)
        self.import_button.setEnabled(False)
        self.cancel_button.setEnabled(True)
        self.cancel_button.setVisible(True)
        self.run_requested.emit()

    def _start_resume(self) -> None:
        if (
            self._resumable_run_id is None
            or not self.resume_button.isEnabled()
            or self._running
        ):
            return
        self._running = True
        self.activity_heading.setText(
            self.tr("Current activity · Resuming run %1").replace(
                "%1", str(self._resumable_run_id)
            )
        )
        self._set_activity_visible(True)
        self._run_started_at = time.monotonic()
        self.progress.setValue(0)
        self.status.setText(self.tr("Preparing models to resume…"))
        self.run_button.setEnabled(False)
        self.resume_button.setEnabled(False)
        self.import_button.setEnabled(False)
        self.cancel_button.setEnabled(True)
        self.cancel_button.setVisible(True)
        self.resume_requested.emit(self._resumable_run_id)

    def _choose_import_directory(self) -> None:
        if not self._import_ready or self._running:
            return
        path = QFileDialog.getExistingDirectory(
            self,
            self.tr("Select HawkEars CLI output"),
            str(self._recording_directory or self._browse_directory),
        )
        if not path:
            return
        self._running = True
        self.activity_heading.setText(self.tr("Current activity · Importing results"))
        self._set_activity_visible(True)
        self._run_started_at = None
        self.progress.setRange(0, 0)
        self.status.setText(self.tr("Validating and importing analysis results…"))
        self.run_button.setEnabled(False)
        self.resume_button.setEnabled(False)
        self.import_button.setEnabled(False)
        self.cancel_button.setVisible(False)
        self.import_requested.emit(Path(path))

    def _request_cancel(self) -> None:
        if not self._running:
            return
        self.cancel_button.setEnabled(False)
        self.status.setText(self.tr("Cancelling after current recordings…"))
        self.cancel_requested.emit()

    def update_progress(self, percent: float, recording_name: str, cached: bool = False) -> None:
        self.progress.setValue(round(percent))
        activity = (
            (
                self.tr("Reused cached scores for %1")
                if cached
                else self.tr("Analyzing %1…")
            ).replace("%1", recording_name)
            if recording_name
            else self.tr("Preparing analysis…")
        )
        timing = self._progress_timing(percent)
        self.status.setText(f"{activity}  ·  {timing}" if timing else activity)

    def _progress_timing(self, percent: float) -> str:
        if self._run_started_at is None:
            return ""
        elapsed = time.monotonic() - self._run_started_at
        elapsed_text = self.tr("%1 elapsed").replace(
            "%1", self._format_duration(elapsed)
        )
        if percent < 1 or elapsed < 5 or percent >= 100:
            return elapsed_text
        remaining = elapsed * (100 - percent) / percent
        return (
            self.tr("%1 · about %2 remaining")
            .replace("%1", elapsed_text)
            .replace("%2", self._format_duration(remaining))
        )

    def _format_duration(self, seconds: float) -> str:
        minutes = max(1, round(seconds / 60))
        if minutes < 60:
            return self.tr("%n min", None, minutes)
        hours, remainder = divmod(minutes, 60)
        if remainder == 0:
            return self.tr("%n hr", None, hours)
        return self.tr("%n hr", None, hours) + " " + self.tr("%n min", None, remainder)

    def analysis_completed(self, detection_count: int) -> None:
        self._running = False
        self._run_started_at = None
        self._set_activity_visible(False)
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        self.status.setText(
            self.tr("Complete · %1").replace(
                "%1", detection_count_text(detection_count)
            )
        )
        self.cancel_button.setVisible(False)
        self.run_button.setText(self.tr("Start new run"))
        self.import_button.setEnabled(self._import_ready)

    def analysis_saving_results(self) -> None:
        self._set_activity_visible(True)
        self.progress.setRange(0, 0)
        self.status.setText(self.tr("Saving detections…"))

    def analysis_loading_results(self) -> None:
        self._set_activity_visible(True)
        self.progress.setRange(0, 0)
        self.status.setText(self.tr("Loading results…"))

    def import_completed(
        self, detection_count: int, format_name: str, file_count: int
    ) -> None:
        self._running = False
        self._run_started_at = None
        self._set_activity_visible(False)
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        format_label = "CSV" if format_name == "csv" else self.tr("Audacity labels")
        self.status.setText(
            self.tr("Imported %1").replace("%1", detection_count_text(detection_count))
            + self.tr(" from %n file(s)", None, file_count)
            + f" · {format_label}"
        )
        self.cancel_button.setVisible(False)
        self.run_button.setText(self.tr("Start new run"))
        self.import_button.setEnabled(self._import_ready)

    def analysis_failed(self) -> None:
        self._running = False
        self._run_started_at = None
        self._set_activity_visible(False)
        self.progress.setRange(0, 100)
        self.status.setText(self.tr("Analysis failed"))
        self.cancel_button.setVisible(False)
        self.import_button.setEnabled(self._import_ready)

    def analysis_cancelled(self, detection_count: int) -> None:
        self._running = False
        self._run_started_at = None
        self._set_activity_visible(False)
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        self.status.setText(
            self.tr("Cancelled · %1 saved").replace(
                "%1", detection_count_text(detection_count)
            )
        )
        self.cancel_button.setVisible(False)
        self.run_button.setText(self.tr("Start new run"))
        self.import_button.setEnabled(self._import_ready)

    def reset_run_status(self) -> None:
        """Reset transient analysis progress when the active project changes."""
        self._running = False
        self._run_started_at = None
        self._set_activity_visible(False)
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        self.status.setText(self.tr("Not started"))
        self.cancel_button.setVisible(False)
        self.run_button.setText(self.tr("Start new run"))
        self.import_button.setEnabled(self._import_ready)

    @property
    def is_running(self) -> bool:
        return self._running


class RenameAnalysisRunDialog(QDialog):
    def __init__(
        self, run_id: int, name: str | None, parent: QWidget | None = None
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(self.tr("Rename analysis run"))
        self.setMinimumWidth(400)

        layout = QVBoxLayout(self)
        layout.addWidget(
            QLabel(
                self.tr("Name (leave blank to use Run %1)").replace("%1", str(run_id))
            )
        )
        self.name = QLineEdit(name or "")
        self.name.selectAll()
        layout.addWidget(self.name)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def run_name(self) -> str:
        return self.name.text()


class AnalysisRunsDialog(QDialog):
    rename_requested = Signal(int)
    delete_requested = Signal(int)

    def __init__(
        self, runs: list[AnalysisRunSummary], parent: QWidget | None = None
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(self.tr("Manage analysis runs"))
        self.setMinimumWidth(520)
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel(self.tr("Analysis run")))
        self.run = QComboBox()
        self.run.currentIndexChanged.connect(self._selection_changed)
        layout.addWidget(self.run)
        self.details = QTextBrowser()
        self.details.setMinimumHeight(260)
        layout.addWidget(self.details)

        actions = QHBoxLayout()
        self.rename_button = QPushButton(self.tr("Rename…"))
        self.rename_button.clicked.connect(self._rename)
        actions.addWidget(self.rename_button)
        self.delete_button = QPushButton(self.tr("Delete…"))
        self.delete_button.clicked.connect(self._delete)
        actions.addWidget(self.delete_button)
        actions.addStretch()
        close_button = QPushButton(self.tr("Close"))
        close_button.clicked.connect(self.accept)
        actions.addWidget(close_button)
        layout.addLayout(actions)
        self.configure_runs(runs)

    def configure_runs(
        self, runs: list[AnalysisRunSummary], selected_run_id: int | None = None
    ) -> None:
        self._runs = {run.id: run for run in runs}
        current = (
            selected_run_id if selected_run_id is not None else self.run.currentData()
        )
        self.run.blockSignals(True)
        self.run.clear()
        for run in runs:
            self.run.addItem(f"{run_label(run)} · {run_configuration(run)}", run.id)
        selected = self.run.findData(current)
        self.run.setCurrentIndex(max(0, selected))
        self.run.blockSignals(False)
        self._selection_changed()

    def _selection_changed(self) -> None:
        enabled = self.run.currentData() is not None
        self.rename_button.setEnabled(enabled)
        run = self._runs.get(self.run.currentData())
        self.delete_button.setEnabled(enabled and run.status != "running")
        self.details.setPlainText(run_details(run) if run else self.tr("No runs."))

    def _rename(self) -> None:
        if self.run.currentData() is not None:
            self.rename_requested.emit(int(self.run.currentData()))

    def _delete(self) -> None:
        if self.run.currentData() is not None:
            self.delete_requested.emit(int(self.run.currentData()))


class ResultsPage(QWidget):
    filters_changed = Signal()
    page_requested = Signal(int)
    review_requested = Signal(int)
    run_changed = Signal(object)
    queue_changed = Signal(object)
    create_queue_requested = Signal()
    delete_queue_requested = Signal(int)
    clear_reviews_requested = Signal()
    review_order_changed = Signal(int, str)
    confirmation_changed = Signal(int, bool)
    help_requested = Signal(str)

    def __init__(self) -> None:
        super().__init__()
        page, outer = page_header(
            self.tr("Results"),
            self.tr("Sort and filter detections, then review them in sequence."),
            lambda: self.help_requested.emit("results"),
        )
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.scroll_area = QScrollArea()
        self.scroll_area.setFrameShape(QFrame.Shape.NoFrame)
        self.scroll_area.setWidgetResizable(True)
        self.scroll_area.setWidget(page)
        layout.addWidget(self.scroll_area)

        sources = QGridLayout()
        sources.setColumnStretch(1, 1)
        sources.setVerticalSpacing(outer.spacing())
        sources.addWidget(QLabel(self.tr("Analysis run")), 0, 0)
        self.run = QComboBox()
        self._run_selection_initialized = False
        self.run.currentIndexChanged.connect(self._run_selected)
        run_sources = QHBoxLayout()
        run_sources.addWidget(self.run, 1)
        self.clear_reviews_button = QPushButton(self.tr("Clear reviews..."))
        self.clear_reviews_button.setEnabled(False)
        self.clear_reviews_button.clicked.connect(self.clear_reviews_requested)
        run_sources.addWidget(self.clear_reviews_button)
        sources.addLayout(run_sources, 0, 1)
        outer.addLayout(sources)
        queue_sources = QHBoxLayout()
        sources.addWidget(QLabel(self.tr("Review queue")), 1, 0)
        self.queue = QComboBox()
        self.queue.currentIndexChanged.connect(self._queue_selected)
        queue_sources.addWidget(self.queue, 1)
        queue_options = QHBoxLayout()
        sources.addWidget(QLabel(self.tr("Review status")), 2, 0)
        self.review_order = QComboBox()
        self.review_order.addItem(self.tr("Sampling order"), "queue")
        self.review_order.addItem(self.tr("Highest score first"), "score")
        self.review_order.addItem(
            self.tr("Chronological by recording"), "chronological"
        )
        self.review_order.setEnabled(False)
        self.review_order.setToolTip(
            self.tr(
                "Choose which queued detection is presented next without changing "
                "the detections stored in the queue."
            )
        )
        self.review_order.currentIndexChanged.connect(self._review_order_selected)
        self.create_queue_button = QPushButton(self.tr("Create queue…"))
        self.create_queue_button.setToolTip(
            self.tr(
                "Create a saved, reproducible subset of one species' detections for review."
            )
        )
        self.create_queue_button.clicked.connect(self.create_queue_requested)
        queue_sources.addWidget(self.create_queue_button)
        self.delete_queue_button = QPushButton(self.tr("Delete queue…"))
        self.delete_queue_button.setToolTip(
            self.tr(
                "Delete the selected review queue. Detections and completed reviews "
                "are preserved."
            )
        )
        self.delete_queue_button.setEnabled(False)
        self.delete_queue_button.clicked.connect(self._delete_queue)
        queue_sources.addWidget(self.delete_queue_button)
        self.queue_info_button = QPushButton(self.tr("Queue info…"))
        self.queue_info_button.setToolTip(
            self.tr("Show the saved definition of the selected review queue.")
        )
        self.queue_info_button.setEnabled(False)
        self.queue_info_button.clicked.connect(self._show_queue_info)
        queue_sources.addWidget(self.queue_info_button)
        self._queue_summaries: dict[int, ReviewQueueSummary] = {}
        sources.addLayout(queue_sources, 1, 1)
        sources.addLayout(queue_options, 2, 1)
        self._queue_orders: dict[int, str] = {}
        self._queue_confirmation: dict[int, tuple[str, bool]] = {}
        self._queue_names: dict[int, str] = {}

        filters = QHBoxLayout()
        self.search = QLineEdit()
        self.search.setPlaceholderText(
            self.tr("Search names, codes, BirdNET IDs, recordings, dates or locations…")
        )
        self.search.textChanged.connect(self.filters_changed)
        self.species = QComboBox()
        self.species.addItem(self.tr("All species"))
        self.species.currentIndexChanged.connect(self.filters_changed)
        self.review = QComboBox()
        for label, value in (
            (self.tr("All review states"), ""),
            (self.tr("Unreviewed"), "unreviewed"),
            (self.tr("Reviewed"), "reviewed"),
            (self.tr("Correct"), "correct"),
            (self.tr("Incorrect"), "incorrect"),
            (self.tr("Uncertain"), "uncertain"),
            (self.tr("Skipped"), "skipped"),
        ):
            self.review.addItem(label, value)
        self.review.currentIndexChanged.connect(self.filters_changed)
        self.confirmation_toggle = QCheckBox(
            self.tr("Skip remaining after confirmation")
        )
        self.confirmation_toggle.setVisible(False)
        self.confirmation_toggle.toggled.connect(self._confirmation_toggled)
        self.confirmation_toggle.setToolTip(
            self.tr(
                "After confirming the queued species, mark the remaining applicable "
                "detections as skipped. Disabling this option restores them."
            )
        )
        queue_options.addWidget(self.review)
        queue_options.addWidget(QLabel(self.tr("Review order")))
        queue_options.addWidget(self.review_order)
        queue_options.addWidget(self.species, 1)
        sources.addWidget(self.confirmation_toggle, 3, 1)
        filters.addWidget(self.search)
        outer.addLayout(filters)
        for combo in (self.run, self.queue, self.species):
            combo.setSizeAdjustPolicy(
                QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
            )
            combo.setMinimumContentsLength(16)
            combo.currentTextChanged.connect(combo.setToolTip)

        self.guidance = QLabel()
        self.guidance.setObjectName("muted")
        self.guidance.setWordWrap(True)
        outer.addWidget(self.guidance)

        self.table = QTableWidget(0, 8)
        self.table.setWordWrap(False)
        self.table.setTextElideMode(Qt.TextElideMode.ElideRight)
        self.table.setHorizontalHeaderLabels(
            [
                self.tr("Species"),
                self.tr("Score"),
                self.tr("Recording"),
                self.tr("Recording date"),
                self.tr("Time of day"),
                self.tr("Location"),
                self.tr("Detection offset"),
                self.tr("Review"),
            ]
        )
        self.table.setMinimumHeight(160)
        self.table.setAlternatingRowColors(True)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        header = self.table.horizontalHeader()
        header.setSectionsClickable(True)
        header.setSortIndicatorShown(True)
        header.setSortIndicator(1, Qt.SortOrder.DescendingOrder)
        header.sortIndicatorChanged.connect(self.filters_changed)
        header.setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        header.setMinimumSectionSize(55)
        header.setResizeContentsPrecision(200)
        self._columns_user_sized = False
        self._sizing_columns = False
        for column, width in enumerate((180, 75, 220, 130, 95, 140, 130, 105)):
            header.resizeSection(column, width)
        header.sectionResized.connect(self._column_resized)
        self.table.doubleClicked.connect(self._open_current)
        outer.addWidget(self.table, 1)

        footer = QHBoxLayout()
        self.count = QLabel(detection_count_text(0))
        self.count.setObjectName("muted")
        self.open_button = QPushButton(self.tr("Review displayed results"))
        self.open_button.setToolTip(
            self.tr(
                "Start reviewing all results matching the current filters. Review begins "
                "with the selected row, or the first displayed result if no row is selected."
            )
        )
        self.open_button.setProperty("primary", True)
        self.open_button.setEnabled(False)
        self.open_button.clicked.connect(self._open_current)
        self.previous_page = QPushButton(self.tr("Previous page"))
        self.next_page = QPushButton(self.tr("Next page"))
        self.previous_page.clicked.connect(lambda: self.page_requested.emit(-1))
        self.next_page.clicked.connect(lambda: self.page_requested.emit(1))
        self.previous_page.setEnabled(False)
        self.next_page.setEnabled(False)
        footer.addWidget(self.count)
        footer.addStretch()
        footer.addWidget(self.previous_page)
        footer.addWidget(self.next_page)
        footer.addWidget(self.open_button)
        outer.addLayout(footer)

    @staticmethod
    def _update_combo_tooltips(combo: QComboBox) -> None:
        combo.setToolTip(combo.currentText())
        for index in range(combo.count()):
            combo.setItemData(index, combo.itemText(index), Qt.ItemDataRole.ToolTipRole)

    def _column_resized(self, _column: int, _old: int, _new: int) -> None:
        if not self._sizing_columns:
            self._columns_user_sized = True

    def _size_result_columns(self) -> None:
        """Fit typical values while keeping long filenames from consuming the table."""
        if self._columns_user_sized or not self.table.rowCount():
            return
        self._sizing_columns = True
        try:
            self.table.resizeColumnsToContents()
            header = self.table.horizontalHeader()
            for column, minimum, maximum in (
                (0, 180, 280),
                (2, 260, 440),
                (5, 140, 240),
            ):
                header.resizeSection(
                    column, max(minimum, min(maximum, header.sectionSize(column)))
                )
        finally:
            self._sizing_columns = False

    def configure_runs(self, runs: list[AnalysisRunSummary]) -> None:
        current = self.run.currentData()
        self.run.blockSignals(True)
        self.run.clear()
        for run in runs:
            self.run.addItem(f"{run_label(run)} · {run_counts(run)}", run.id)
        self.run.addItem(self.tr("All detections"), None)
        if not runs:
            selected = 0
            self._run_selection_initialized = False
        elif not self._run_selection_initialized:
            selected = 0
            self._run_selection_initialized = True
        else:
            selected = self.run.findData(current)
            if selected < 0:
                selected = 0
        self.run.setCurrentIndex(max(0, selected))
        self.run.blockSignals(False)
        self._update_combo_tooltips(self.run)
        self.clear_reviews_button.setEnabled(self.current_run_id() is not None)

    def _run_selected(self) -> None:
        run_id = self.current_run_id()
        self.clear_reviews_button.setEnabled(run_id is not None)
        self.run_changed.emit(run_id)

    def current_run_id(self) -> int | None:
        value = self.run.currentData()
        return int(value) if value is not None else None

    def configure_queues(self, queues: list[ReviewQueueSummary]) -> None:
        current = self.queue.currentData()
        self.queue.blockSignals(True)
        self.queue.clear()
        self._queue_summaries = {queue.id: queue for queue in queues}
        self._queue_orders = {queue.id: queue.review_order for queue in queues}
        self._queue_confirmation = {
            queue.id: (queue.confirmation_scope, queue.confirmation_enabled)
            for queue in queues
        }
        self._queue_names = {queue.id: queue.name for queue in queues}
        self.queue.addItem(self.tr("No review queue"), None)
        for queue in queues:
            self.queue.addItem(
                self.tr("%1 · %2 · %3/%4 reviewed · %5 skipped")
                .replace("%1", queue.name)
                .replace("%2", queue.species_name)
                .replace("%3", str(queue.reviewed_count))
                .replace("%4", str(queue.detection_count))
                .replace("%5", str(queue.skipped_count)),
                queue.id,
            )
        selected = self.queue.findData(current)
        self.queue.setCurrentIndex(max(0, selected))
        self.queue.blockSignals(False)
        self._update_combo_tooltips(self.queue)
        self._sync_review_order()

    def _queue_selected(self) -> None:
        self._sync_review_order()
        self.queue_changed.emit(self.queue.currentData())

    def _sync_review_order(self) -> None:
        queue_id = self.current_queue_id()
        self.review_order.blockSignals(True)
        if queue_id is None:
            self.review_order.setCurrentIndex(0)
            self.review_order.setEnabled(False)
            self.confirmation_toggle.setVisible(False)
            self.guidance.setText(
                self.tr(
                    "Showing detections from the selected analysis run. Filter or sort "
                    "the table, or create a review queue to save a reproducible subset."
                )
            )
        else:
            self.guidance.setText(
                self.tr(
                    "Showing detections saved in this review queue. Review order controls "
                    "which pending detection is presented next."
                )
            )
            self.review_order.setEnabled(True)
            index = self.review_order.findData(
                self._queue_orders.get(queue_id, "queue")
            )
            self.review_order.setCurrentIndex(max(0, index))
            scope, enabled = self._queue_confirmation.get(queue_id, ("none", False))
            self.confirmation_toggle.blockSignals(True)
            self.confirmation_toggle.setVisible(scope != "none")
            self.confirmation_toggle.setChecked(enabled)
            self.confirmation_toggle.setToolTip(
                self.tr(
                    "After confirming the queued species, skip remaining detections "
                    "from the same location and date. Disabling this option restores them."
                )
                if scope == "location_date"
                else self.tr(
                    "After confirming the queued species, skip remaining detections "
                    "from the same location. Disabling this option restores them."
                )
            )
            self.confirmation_toggle.blockSignals(False)
        self.review_order.blockSignals(False)
        self.delete_queue_button.setEnabled(queue_id is not None)
        self.queue_info_button.setEnabled(queue_id is not None)
        header = self.table.horizontalHeader()
        header.setSectionsClickable(queue_id is None)
        header.setSortIndicatorShown(queue_id is None)

    def _show_queue_info(self) -> None:
        queue_id = self.current_queue_id()
        if queue_id is None or queue_id not in self._queue_summaries:
            return
        queue = self._queue_summaries[queue_id]
        run_index = self.run.findData(queue.analysis_run_id)
        run_name = (
            self.run.itemText(run_index)
            if run_index >= 0
            else self.tr("Run #%1").replace("%1", str(queue.analysis_run_id))
        )
        ReviewQueueInfoDialog(queue, run_name, parent=self).exec()

    def _delete_queue(self) -> None:
        queue_id = self.current_queue_id()
        if queue_id is not None:
            self.delete_queue_requested.emit(queue_id)

    def current_queue_name(self) -> str:
        queue_id = self.current_queue_id()
        return self._queue_names.get(queue_id, "") if queue_id is not None else ""

    def _confirmation_toggled(self, enabled: bool) -> None:
        queue_id = self.current_queue_id()
        if queue_id is not None:
            scope, _ = self._queue_confirmation.get(queue_id, ("none", False))
            self._queue_confirmation[queue_id] = (scope, enabled)
            self.confirmation_changed.emit(queue_id, enabled)

    def _review_order_selected(self) -> None:
        queue_id = self.current_queue_id()
        if queue_id is not None:
            review_order = str(self.review_order.currentData())
            self._queue_orders[queue_id] = review_order
            self.review_order_changed.emit(queue_id, review_order)

    def current_queue_id(self) -> int | None:
        value = self.queue.currentData()
        return int(value) if value is not None else None

    def select_queue(self, queue_id: int | None) -> None:
        index = self.queue.findData(queue_id)
        blocked = self.queue.blockSignals(True)
        self.queue.setCurrentIndex(max(0, index))
        self.queue.blockSignals(blocked)
        self._sync_review_order()

    def reset_filters(self) -> None:
        """Reset filters without requesting a page from the previous source."""
        with (
            QSignalBlocker(self.search),
            QSignalBlocker(self.species),
            QSignalBlocker(self.review),
        ):
            self.search.clear()
            self.species.setCurrentIndex(0)
            self.review.setCurrentIndex(0)

    def select_unreviewed(self) -> None:
        self.review.setCurrentIndex(self.review.findData("unreviewed"))

    def result_query(self) -> ResultQuery:
        header = self.table.horizontalHeader()
        return ResultQuery(
            run_id=self.current_run_id(),
            queue_id=self.current_queue_id(),
            queue_order=str(self.review_order.currentData()),
            search=self.search.text().strip(),
            species=self.species.currentData(),
            review_state=str(self.review.currentData()),
            sort_column=header.sortIndicatorSection(),
            descending=header.sortIndicatorOrder() == Qt.SortOrder.DescendingOrder,
            review_labels=tuple(
                (self.review.itemData(index), self.review.itemText(index))
                for index in range(1, self.review.count())
            ),
        )

    def set_loading(self) -> None:
        self.count.setText(self.tr("Loading detections…"))
        self.table.viewport().setEnabled(False)
        self.open_button.setEnabled(False)
        self.previous_page.setEnabled(False)
        self.next_page.setEnabled(False)

    def show_results(
        self, page: ResultPage | None, selected_id: int | None = None
    ) -> None:
        self.table.clearContents()
        self.table.setCurrentCell(-1, -1)
        detections = page.detections if page is not None else ()
        skipped_ids = page.skipped if page is not None else set()
        offset = page.offset if page is not None else 0
        self.table.setRowCount(len(detections))
        self.table.setVerticalHeaderLabels(
            [str(offset + row + 1) for row in range(len(detections))]
        )
        self.table.viewport().setEnabled(True)
        selected_species = self.species.currentData()
        names = page.species if page is not None else ()
        self.species.blockSignals(True)
        self.species.clear()
        self.species.addItem(self.tr("All species"))
        for name in names:
            self.species.addItem(name, name)
        self.species.setCurrentIndex(max(0, self.species.findData(selected_species)))
        self.species.blockSignals(False)
        self._update_combo_tooltips(self.species)

        for row, detection in enumerate(detections):
            skipped = detection.detection_id in skipped_ids
            for column, value in enumerate(self._detection_values(detection, skipped)):
                item = QTableWidgetItem(value)
                if column == 0:
                    labels = (
                        value,
                        detection.scientific_name,
                        detection.species_code,
                        detection.ebird_code,
                        detection.birdnet_id,
                    )
                    item.setToolTip("\n".join(dict.fromkeys(filter(None, labels))))
                else:
                    item.setToolTip(value)
                item.setData(Qt.ItemDataRole.UserRole, detection.detection_id)
                self.table.setItem(row, column, item)
            if detection.detection_id == selected_id:
                self.table.setCurrentCell(row, 0)
        self._size_result_columns()

        total = page.total if page is not None else 0
        count = len(detections)
        label = detection_count_text(total)
        if total > 1 and count:
            label = (
                self.tr("%1–%2 of %3")
                .replace("%1", str(offset + 1))
                .replace("%2", str(offset + count))
                .replace("%3", label)
            )
        self.count.setText(label)
        self.open_button.setEnabled(bool(count))
        self.previous_page.setEnabled(bool(count and offset > 0))
        self.next_page.setEnabled(bool(count and offset + count < total))

    def _detection_values(
        self, detection: DetectionResult, skipped: bool
    ) -> tuple[str, ...]:
        score = "—" if detection.score is None else f"{detection.score:.3f}"
        return (
            detection.species_name,
            score,
            detection.recording_name,
            detection.recorded_at[:10] if detection.recorded_at else "—",
            detection_time_of_day(
                detection.recorded_at,
                detection.recording_name,
                detection.start_ms,
            )
            or "—",
            result_location(
                detection.location_name,
                detection.region_code,
                detection.latitude,
                detection.longitude,
            ),
            self._time_range(detection.start_ms, detection.end_ms),
            (
                self.tr("Skipped")
                if skipped
                else self.review.itemText(
                    self.review.findData(
                        detection.review_verdict.value
                        if detection.review_verdict is not None
                        else "unreviewed"
                    )
                )
            ),
        )

    @staticmethod
    def _time_range(start_ms: int, end_ms: int) -> str:
        def format_time(value: int) -> str:
            total_tenths = (value + 50) // 100
            minutes, remainder = divmod(total_tenths, 600)
            seconds, tenths = divmod(remainder, 10)
            return f"{minutes:02d}:{seconds:02d}.{tenths}"

        return f"{format_time(start_ms)}–{format_time(end_ms)}"

    def _open_current(self) -> None:
        detection_id = self.selected_or_first_visible_detection_id()
        if detection_id is not None:
            self.review_requested.emit(detection_id)

    def selected_or_first_visible_detection_id(self) -> int | None:
        """Return the selected visible detection, or the first visible result."""
        if not self.table.viewport().isEnabled():
            return None
        row = self.table.currentRow()
        if row >= 0 and not self.table.isRowHidden(row):
            return int(self.table.item(row, 0).data(Qt.ItemDataRole.UserRole))
        return self.first_visible_detection_id()

    def first_visible_detection_id(self, *, excluding: int | None = None) -> int | None:
        for row in range(self.table.rowCount()):
            if self.table.isRowHidden(row):
                continue
            detection_id = int(self.table.item(row, 0).data(Qt.ItemDataRole.UserRole))
            if detection_id != excluding:
                return detection_id
        return None


class SpectrogramWorker(QObject):
    generated = Signal(int, object)
    failed = Signal(int, str)

    def __init__(self) -> None:
        super().__init__()
        self._generator: ReviewSpectrogramGenerator | None = None

    @Slot(int, object, float, float)
    def generate(
        self,
        request_id: int,
        recording_path: Path,
        start_seconds: float,
        end_seconds: float,
    ) -> None:
        logger.debug(
            "Spectrogram worker %d started: path=%s start=%.3f end=%.3f",
            request_id,
            recording_path,
            start_seconds,
            end_seconds,
        )
        try:
            if self._generator is None:
                self._generator = ReviewSpectrogramGenerator()
            result = self._generator.generate(
                recording_path, start_seconds, end_seconds
            )
            logger.debug(
                "Spectrogram worker %d generated shape=%s audio_samples=%d",
                request_id,
                result.values.shape,
                len(result.audio_samples),
            )
            self.generated.emit(request_id, result)
        except Exception as error:
            logger.exception("Spectrogram worker %d failed", request_id)
            self.failed.emit(request_id, str(error))


class SpectrogramView(QWidget):
    generated = Signal(object)
    generation_requested = Signal(int, object, float, float)
    selection_changed = Signal(object)

    def __init__(self) -> None:
        super().__init__()
        self.setMinimumHeight(280)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self._pixmap: QPixmap | None = None
        self._data: ReviewSpectrogram | None = None
        self._detection_start = 0.0
        self._detection_end = 0.0
        self._playback_position: float | None = None
        self._frequency_bounds: tuple[int, int] | None = None
        self._selection_anchor = None
        self._selection_current = None
        self._selection_bounds: tuple[float, float, int, int] | None = None
        self._message = self.tr("Select a detection to view its spectrogram.")
        self._thread = QThread(self)
        self._worker = SpectrogramWorker()
        self._worker.moveToThread(self._thread)
        self.generation_requested.connect(self._worker.generate)
        self._worker.generated.connect(self._spectrogram_ready)
        self._worker.failed.connect(self._spectrogram_failed)
        self._thread.start()
        self._request_id = 0
        self._waiting_cursor = False
        self._cursor_overridden = False

    def clear(self) -> None:
        """Clear the view and discard results from any outstanding request."""
        self._request_id += 1
        self._pixmap = None
        self._data = None
        self._detection_start = 0.0
        self._detection_end = 0.0
        self._frequency_bounds = None
        self._playback_position = None
        self._message = self.tr("Select a detection to view its spectrogram.")
        self._set_waiting_cursor(False)
        self.clear_selection()

    def load(
        self,
        recording_path: Path,
        start_seconds: float,
        end_seconds: float,
        frequency_bounds: tuple[int, int] | None = None,
    ) -> None:
        self._request_id += 1
        request = (self._request_id, recording_path, start_seconds, end_seconds)
        logger.debug(
            "Spectrogram request %d: path=%s start=%.3f end=%.3f active=%s",
            self._request_id,
            recording_path,
            start_seconds,
            end_seconds,
            self._thread.isRunning(),
        )
        self._detection_start = start_seconds
        self._detection_end = end_seconds
        self._frequency_bounds = frequency_bounds
        self.clear_selection()
        self._pixmap = None
        self._data = None
        self._message = self.tr("Loading spectrogram…")
        self._playback_position = None
        self._set_waiting_cursor(True)
        self.update()
        self._start_load(request)

    def _start_load(self, request: tuple[int, Path, float, float]) -> None:
        request_id, recording_path, start_seconds, end_seconds = request
        logger.debug("Queuing spectrogram request %d", request_id)
        self.generation_requested.emit(
            request_id, recording_path, start_seconds, end_seconds
        )

    @Slot(int, object)
    def _spectrogram_ready(self, request_id: int, data: ReviewSpectrogram) -> None:
        if request_id != self._request_id:
            logger.debug(
                "Discarding stale spectrogram %d; current=%d",
                request_id,
                self._request_id,
            )
            return
        import numpy as np

        pixels = np.ascontiguousarray(np.flipud(colorize_spectrogram(data.values)))
        image = QImage(
            pixels.shape[1],
            pixels.shape[0],
            QImage.Format.Format_RGB888,
        )
        # Populate storage allocated and owned by QImage. Constructing a QImage
        # around a temporary Python/NumPy buffer can leave Qt with a dangling
        # native pointer even when an immediate copy appears to succeed.
        image_bytes = np.frombuffer(
            image.bits(), dtype=np.uint8, count=image.sizeInBytes()
        ).reshape(image.height(), image.bytesPerLine())
        image_bytes[:, : pixels.shape[1] * 3] = pixels.reshape(
            pixels.shape[0], pixels.shape[1] * 3
        )
        self._data = data
        self._pixmap = QPixmap.fromImage(image)
        logger.debug(
            "Spectrogram request %d transferred to Qt image %dx%d",
            request_id,
            image.width(),
            image.height(),
        )
        self._message = ""
        self._set_waiting_cursor(False)
        self.generated.emit(data)
        self.update()

    @Slot(int, str)
    def _spectrogram_failed(self, request_id: int, message: str) -> None:
        if request_id != self._request_id:
            return
        self._message = message
        logger.error("Spectrogram request %d failed: %s", request_id, message)
        self._set_waiting_cursor(False)
        self.update()

    def _set_waiting_cursor(self, waiting: bool) -> None:
        if waiting == self._waiting_cursor:
            return
        self._waiting_cursor = waiting
        if waiting:
            QTimer.singleShot(0, self._apply_wait_cursor)
        elif self._cursor_overridden:
            QApplication.restoreOverrideCursor()
            self._cursor_overridden = False

    @Slot()
    def _apply_wait_cursor(self) -> None:
        if self._waiting_cursor and not self._cursor_overridden:
            QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
            self._cursor_overridden = True

    def shutdown(self) -> None:
        logger.debug("Spectrogram view shutdown; active=%s", self._thread.isRunning())
        if self._thread.isRunning():
            self._thread.quit()
            self._thread.wait()
        self._set_waiting_cursor(False)

    def set_playback_position(self, position_seconds: float | None) -> None:
        self._playback_position = position_seconds
        self.update()

    def _plot_rect(self):  # type: ignore[no-untyped-def]
        return self.rect().adjusted(48, 10, -12, -28)

    def clear_selection(self) -> None:
        self._selection_anchor = None
        self._selection_current = None
        self._selection_bounds = None
        self.selection_changed.emit(None)
        self.update()

    def contains_interval(self, start_ms: int, end_ms: int) -> bool:
        return (
            self._data is not None
            and 0 <= start_ms < end_ms <= self._data.recording_end_ms
        )

    def selection_bounds(self) -> tuple[float, float, int, int] | None:
        return self._selection_bounds

    def mousePressEvent(self, event) -> None:  # type: ignore[no-untyped-def]
        if (
            event.button() == Qt.MouseButton.LeftButton
            and self._data is not None
            and self._plot_rect().contains(event.position().toPoint())
        ):
            self._selection_anchor = event.position().toPoint()
            self._selection_current = self._selection_anchor
            self.setCursor(Qt.CursorShape.CrossCursor)
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:  # type: ignore[no-untyped-def]
        if self._selection_anchor is not None:
            self._selection_current = self._clamp_to_plot(event.position().toPoint())
            self.update()
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:  # type: ignore[no-untyped-def]
        if (
            self._selection_anchor is not None
            and event.button() == Qt.MouseButton.LeftButton
        ):
            self._selection_current = self._clamp_to_plot(event.position().toPoint())
            selection = self._selection_rect()
            self._selection_anchor = None
            self._selection_current = None
            self.unsetCursor()
            if (
                selection is not None
                and selection.width() >= 3
                and selection.height() >= 3
            ):
                self._selection_bounds = self._coordinates_for_rect(selection)
                self.selection_changed.emit(self._selection_bounds)
            self.update()
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def _clamp_to_plot(self, point):  # type: ignore[no-untyped-def]
        plot = self._plot_rect()
        point.setX(min(max(point.x(), plot.left()), plot.right()))
        point.setY(min(max(point.y(), plot.top()), plot.bottom()))
        return point

    def _selection_rect(self):  # type: ignore[no-untyped-def]
        if self._selection_anchor is None or self._selection_current is None:
            return None
        from PySide6.QtCore import QRect

        return QRect(self._selection_anchor, self._selection_current).normalized()

    def _coordinates_for_rect(self, selection) -> tuple[float, float, int, int] | None:  # type: ignore[no-untyped-def]
        if self._data is None:
            raise RuntimeError("Cannot map a selection without spectrogram data.")
        plot = self._plot_rect()
        start_fraction = (selection.left() - plot.left()) / plot.width()
        end_fraction = (selection.right() - plot.left()) / plot.width()
        high_fraction = (selection.top() - plot.top()) / plot.height()
        low_fraction = (selection.bottom() - plot.top()) / plot.height()
        frequency_span = self._data.max_frequency - self._data.min_frequency
        start = self._data.start_seconds + start_fraction * self._data.duration_seconds
        end = min(
            self._data.start_seconds + end_fraction * self._data.duration_seconds,
            self._data.recording_end_ms / 1000,
        )
        if not self.contains_interval(round(start * 1000), round(end * 1000)):
            return None
        return (
            start,
            end,
            round(self._data.max_frequency - low_fraction * frequency_span),
            round(self._data.max_frequency - high_fraction * frequency_span),
        )

    def paintEvent(self, event) -> None:  # type: ignore[no-untyped-def]
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#220e0d"))
        plot = self._plot_rect()
        if self._pixmap is None or self._data is None:
            painter.setPen(QColor("#f8f0e7"))
            painter.drawText(plot, Qt.AlignmentFlag.AlignCenter, self._message)
            painter.end()
            return
        painter.drawPixmap(plot, self._pixmap)
        frequency_span = self._data.max_frequency - self._data.min_frequency
        grid_color = QColor("#f8f0e7")
        grid_color.setAlpha(85)
        painter.setPen(QPen(grid_color, 1))
        for tick in range(1, 4):
            y = plot.top() + round(plot.height() * tick / 4)
            painter.drawLine(plot.left(), y, plot.right(), y)
        painter.setPen(QPen(QColor("#fbb040"), 2))
        left_fraction = (
            self._detection_start - self._data.start_seconds
        ) / self._data.duration_seconds
        right_fraction = (
            self._detection_end - self._data.start_seconds
        ) / self._data.duration_seconds
        left = plot.left() + round(max(0.0, left_fraction) * plot.width())
        right = plot.left() + round(min(1.0, right_fraction) * plot.width())
        if self._frequency_bounds is None:
            top = plot.top()
            bottom = plot.bottom()
        else:
            low, high = self._frequency_bounds
            top = plot.top() + round(
                (self._data.max_frequency - high) / frequency_span * plot.height()
            )
            bottom = plot.top() + round(
                (self._data.max_frequency - low) / frequency_span * plot.height()
            )
            top = min(max(top, plot.top()), plot.bottom())
            bottom = min(max(bottom, plot.top()), plot.bottom())
        painter.drawRect(left, top, max(2, right - left), max(2, bottom - top))
        pending = self._selection_rect()
        if pending is None and self._selection_bounds is not None:
            start, end, low, high = self._selection_bounds
            pending_left = plot.left() + round(
                (start - self._data.start_seconds)
                / self._data.duration_seconds
                * plot.width()
            )
            pending_right = plot.left() + round(
                (end - self._data.start_seconds)
                / self._data.duration_seconds
                * plot.width()
            )
            pending_top = plot.top() + round(
                (self._data.max_frequency - high) / frequency_span * plot.height()
            )
            pending_bottom = plot.top() + round(
                (self._data.max_frequency - low) / frequency_span * plot.height()
            )
            from PySide6.QtCore import QRect

            pending = QRect(
                pending_left,
                pending_top,
                pending_right - pending_left,
                pending_bottom - pending_top,
            )
        if pending is not None:
            painter.fillRect(pending, QColor(251, 176, 64, 45))
            pending_pen = QPen(QColor("#7f1734"), 2, Qt.PenStyle.DashLine)
            painter.setPen(pending_pen)
            painter.drawRect(pending)
        if self._playback_position is not None:
            playback_fraction = (
                self._playback_position - self._data.start_seconds
            ) / self._data.duration_seconds
            if 0 <= playback_fraction <= 1:
                cursor_x = plot.left() + round(playback_fraction * plot.width())
                painter.setPen(QPen(QColor("#220e0d"), 3))
                painter.drawLine(cursor_x, plot.top(), cursor_x, plot.bottom())
                painter.setPen(QPen(QColor("#fbb040"), 1))
                painter.drawLine(cursor_x, plot.top(), cursor_x, plot.bottom())
        painter.setPen(QColor("#f8f0e7"))
        for tick in range(5):
            fraction = tick / 4
            y = plot.top() + round(plot.height() * fraction)
            frequency = self._data.max_frequency - frequency_span * fraction
            label_y = (
                plot.top() + 5 if tick == 0 else plot.bottom() if tick == 4 else y + 5
            )
            painter.drawText(4, label_y, self._frequency_label(frequency))
        painter.drawText(
            plot.left(), self.height() - 8, f"{self._data.start_seconds:.1f}s"
        )
        painter.drawText(
            plot.right() - 34,
            self.height() - 8,
            f"{self._data.start_seconds + self._data.duration_seconds:.1f}s",
        )
        painter.end()

    @staticmethod
    def _frequency_label(frequency: float) -> str:
        if frequency >= 1000:
            value = f"{frequency / 1000:.1f}".rstrip("0").rstrip(".")
            return f"{value} kHz"
        return f"{round(frequency)} Hz"


class ReviewSplitter(QSplitter):
    """Keep wrapped panel controls above their minimum usable height."""

    def __init__(self) -> None:
        super().__init__()
        self.setChildrenCollapsible(False)
        self.splitterMoved.connect(self._update_minimum_height)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._update_minimum_height()

    def _update_minimum_height(self) -> None:
        heights = []
        for index in range(self.count()):
            panel = self.widget(index)
            layout = panel.layout()
            heights.append(
                max(
                    layout.minimumSize().height(),
                    layout.totalHeightForWidth(panel.width()),
                )
            )
        self.setMinimumHeight(max(heights, default=0))


class ReviewPage(QWidget):
    save_requested = Signal(int, object, str, str, bool)
    bounds_requested = Signal(int, int, int, int, int)
    previous_requested = Signal()
    next_requested = Signal()
    help_requested = Signal(str)

    def __init__(self, class_catalog: list[SpeciesDefinition]) -> None:
        super().__init__()
        page, outer = page_header(
            self.tr("Review"),
            self.tr(
                "Listen, inspect the surrounding context, and record your judgment."
            ),
            lambda: self.help_requested.emit("review"),
        )
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.scroll_area = QScrollArea()
        self.scroll_area.setFrameShape(QFrame.Shape.NoFrame)
        self.scroll_area.setWidgetResizable(True)
        self.scroll_area.setWidget(page)
        layout.addWidget(self.scroll_area)

        splitter = ReviewSplitter()
        media_card, media = card_layout()
        self.detection_title = section_title(self.tr("No detection selected"))
        self.detection_meta = QLabel(
            self.tr("Choose a detection on the Results tab to begin review.")
        )
        self.detection_meta.setObjectName("muted")
        self.detection_meta.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
            | Qt.TextInteractionFlag.TextSelectableByKeyboard
        )
        media.addWidget(self.detection_title)
        media.addWidget(self.detection_meta)
        self.spectrogram = SpectrogramView()
        self.spectrogram.generated.connect(self._set_review_audio)
        self.spectrogram.selection_changed.connect(self._selection_changed)
        media.addWidget(self.spectrogram, 1)
        bounds = QHBoxLayout()
        self.bounds_status = QLabel(
            self.tr("Drag on the spectrogram to select time and frequency bounds.")
        )
        self.bounds_status.setObjectName("muted")
        self.bounds_status.setWordWrap(True)
        bounds.addWidget(self.bounds_status, 1)
        self.clear_bounds_button = QPushButton(self.tr("Discard selection"))
        self.clear_bounds_button.setEnabled(False)
        self.clear_bounds_button.clicked.connect(self.spectrogram.clear_selection)
        bounds.addWidget(self.clear_bounds_button)
        self.apply_bounds_button = QPushButton(self.tr("Apply bounds"))
        self.apply_bounds_button.setEnabled(False)
        self.apply_bounds_button.clicked.connect(self._apply_bounds)
        bounds.addWidget(self.apply_bounds_button)
        self.manual_button = QPushButton(self.tr("Add detection…"))
        self.manual_button.setToolTip(
            self.tr(
                "Save the selected bounds as a separate detection in All detections."
            )
        )
        self.manual_button.setEnabled(False)
        bounds.addWidget(self.manual_button)
        media.addLayout(bounds)
        playback = QHBoxLayout()
        self.play_context_button = QPushButton(self.tr("▶  Play context"))
        self.play_detection_button = QPushButton(self.tr("Play detection"))
        self.play_detection_button.setToolTip(self.tr("Play detection (Alt+P)"))
        self.play_context_button.setEnabled(False)
        self.play_detection_button.setEnabled(False)
        self.play_context_button.clicked.connect(self._play_context)
        self.play_detection_button.clicked.connect(self._play_detection)
        playback.addWidget(self.play_context_button)
        playback.addWidget(self.play_detection_button)
        playback.addStretch()
        playback.addWidget(QLabel(self.tr("Context: 10 seconds")))
        media.addLayout(playback)

        audio_controls = QHBoxLayout()
        audio_controls.addStretch()
        audio_controls.addWidget(QLabel(self.tr("Playback gain")))
        self.playback_gain = QComboBox()
        for decibels in (0, 6, 12, 18, 24, 48):
            label = "0" if decibels == 0 else f"+{decibels}"
            self.playback_gain.addItem(self.tr("%1 dB").replace("%1", label), decibels)
        self.playback_gain.setEnabled(False)
        self.playback_gain.currentIndexChanged.connect(self._rebuild_playback_audio)
        audio_controls.addWidget(self.playback_gain)
        audio_controls.addWidget(QLabel(self.tr("High-pass")))
        self.high_pass = QComboBox()
        self.high_pass.addItem(self.tr("Off"), 0)
        for cutoff in (250, 500, 1_000, 2_000, 4_000):
            self.high_pass.addItem(self.tr("%1 Hz").replace("%1", str(cutoff)), cutoff)
        self.high_pass.setEnabled(False)
        self.high_pass.currentIndexChanged.connect(self._high_pass_changed)
        audio_controls.addWidget(self.high_pass)
        audio_controls.addWidget(QLabel(self.tr("Low-pass")))
        self.low_pass = QComboBox()
        self.low_pass.addItem(self.tr("Off"), 0)
        for cutoff in (3_000, 4_000, 6_000, 8_000):
            self.low_pass.addItem(
                self.tr("%1 kHz").replace("%1", f"{cutoff / 1000:g}"), cutoff
            )
        self.low_pass.setEnabled(False)
        self.low_pass.currentIndexChanged.connect(self._low_pass_changed)
        audio_controls.addWidget(self.low_pass)
        media.addLayout(audio_controls)
        splitter.addWidget(media_card)

        review_card, review = card_layout()
        review.addWidget(section_title(self.tr("Your review")))
        self.position = QLabel(self.tr("No review session"))
        self.position.setToolTip(
            self.tr(
                "Position in the results selected when this review session started. "
                "This is not the number of detections reviewed."
            )
        )
        review.addWidget(self.position)
        review.addWidget(QLabel(self.tr("Is the predicted label correct?")))
        verdicts = QGridLayout()
        self.correct_button = QPushButton(self.tr("✓  Correct"))
        self.incorrect_button = QPushButton(self.tr("×  Incorrect"))
        self.uncertain_button = QPushButton(self.tr("?  Uncertain"))
        self.correct_button.setToolTip(self.tr("Mark correct (Alt+C)"))
        self.incorrect_button.setToolTip(self.tr("Mark incorrect (Alt+I)"))
        self.uncertain_button.setToolTip(self.tr("Mark uncertain (Alt+U)"))
        self.verdict_group = QButtonGroup(self)
        for button, verdict in (
            (self.correct_button, ReviewVerdict.CORRECT),
            (self.incorrect_button, ReviewVerdict.INCORRECT),
            (self.uncertain_button, ReviewVerdict.UNCERTAIN),
        ):
            button.setCheckable(True)
            button.setProperty("verdict", True)
            self.verdict_group.addButton(button)
            button.setProperty("verdictValue", verdict.value)
        self.verdict_group.buttonClicked.connect(self._review_selected)
        verdicts.addWidget(self.correct_button, 0, 0)
        verdicts.addWidget(self.incorrect_button, 0, 1)
        verdicts.addWidget(self.uncertain_button, 1, 0, 1, 2)
        review.addLayout(verdicts)
        review.addSpacing(8)
        form = QFormLayout()
        self.correction = QComboBox()
        self._correction_model = QStringListModel(self.correction)
        self.correction.setModel(self._correction_model)
        self.correction.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self.correction.setMinimumContentsLength(12)
        self.correction.setEditable(True)
        self.correction.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
        self.set_class_catalog(class_catalog)
        self.correction.setEnabled(False)
        self.correction.setToolTip(
            self.tr(
                "Optionally choose the correct species. Leave this blank when the "
                "identification is incorrect but the correct species is unknown. The "
                "original detected species cannot be selected for an incorrect verdict."
            )
        )
        self.correction.lineEdit().setPlaceholderText(self.tr("Name or code (optional)"))
        self.correction.activated.connect(self._correction_selected)
        completer = self.correction.completer()
        completer.setCaseSensitivity(Qt.CaseSensitivity.CaseInsensitive)
        completer.setFilterMode(Qt.MatchFlag.MatchContains)
        self.notes = QTextEdit()
        self.notes.setPlaceholderText(self.tr("Optional review notes"))
        self.notes.setMinimumHeight(110)
        self.correction_label = QLabel(self.tr("Correct species (optional)"))
        self.correction_label.setEnabled(False)
        form.addRow(self.correction_label, self.correction)
        form.addRow(self.tr("Notes"), self.notes)
        review.addLayout(form)
        review.addStretch()
        self.previous_button = QPushButton(self.tr("Previous detection"))
        self.previous_button.setToolTip(
            self.tr(
                "Return to the previously opened detection. Unsaved changes to the "
                "current detection are not saved. (Alt+Left)"
            )
        )
        self.previous_button.setEnabled(False)
        self.previous_button.clicked.connect(self.previous_requested)
        self.save_stop_button = QPushButton(self.tr("Save and stop"))
        self.save_stop_button.setToolTip(self.tr("Save and stop (Ctrl+Shift+Enter)"))
        self.save_stop_button.setEnabled(False)
        self.save_stop_button.clicked.connect(lambda: self._save(False))
        self.save_button = QPushButton(self.tr("Save and next"))
        self.save_button.setToolTip(
            self.tr("Save and open the next detection (Ctrl+Enter)")
        )
        self.save_button.setProperty("primary", True)
        self.save_button.setEnabled(False)
        self.save_button.clicked.connect(lambda: self._save(True))
        self.next_button = QPushButton(self.tr("Next without saving"))
        self.next_button.setEnabled(False)
        self.next_button.setToolTip(
            self.tr(
                "Discard unsaved review edits and move on without marking the "
                "detection as reviewed or skipped. Previously saved changes remain. "
                "(Alt+Right)"
            )
        )
        self.next_button.clicked.connect(self.next_requested)

        for buttons in (
            (self.previous_button, self.next_button),
            (self.save_stop_button, self.save_button),
        ):
            minimum_width = max(button.sizeHint().width() for button in buttons)
            for button in buttons:
                button.setMinimumWidth(minimum_width)

        navigation_label = QLabel(self.tr("Navigation"))
        navigation_label.setObjectName("muted")
        review.addWidget(navigation_label)
        navigation = QHBoxLayout()
        navigation.addWidget(self.previous_button, 1)
        navigation.addWidget(self.next_button, 1)
        review.addLayout(navigation)

        save_label = QLabel(self.tr("Save review"))
        save_label.setObjectName("muted")
        review.addWidget(save_label)
        save_actions = QHBoxLayout()
        save_actions.addWidget(self.save_stop_button, 1)
        save_actions.addWidget(self.save_button, 1)
        review.addLayout(save_actions)
        splitter.addWidget(review_card)
        splitter.setSizes([700, 330])
        outer.addWidget(splitter, 1)

        self._audio_sink: QAudioSink | None = None
        self._audio_data = b""
        self._active_audio_buffer: QBuffer | None = None
        self._retired_audio_buffers: list[QBuffer] = []
        self._cursor_timer = QTimer(self)
        self._cursor_timer.setInterval(33)
        self._cursor_timer.timeout.connect(self._animate_playback_cursor)
        self._cursor_elapsed_timer = QElapsedTimer()
        self._playback_start_ms = 0
        self._playback_processed_origin_us = 0
        self._playback_elapsed_origin_us = 0
        self._playback_last_processed_us = 0
        self._playback_last_progress_us = 0
        self._playback_mode: str | None = None
        self._playback_samples = None
        self._playback_sample_rate = 0
        self._playback_channels = 1
        self._playback_source_start_ms = 0
        self._play_end_ms = 0
        self._context_start_ms = 0
        self._detection_start_ms = 0
        self._detection_end_ms = 0
        self._detection_id: int | None = None
        self._displayed_species_name: str | None = None
        self._original_species_name: str | None = None
        self._configure_review_keyboard_navigation()

    def set_class_catalog(self, catalog: list[SpeciesDefinition]) -> None:
        self.species_by_label = SpeciesLookup(catalog)
        self._correction_species_names = sorted(item.common_name for item in catalog)
        self._correction_model.setStringList(self._correction_species_names)
        self.correction.setCurrentIndex(-1)

    def _configure_review_keyboard_navigation(self) -> None:
        """Configure shortcuts and an efficient review-first tab order."""
        shortcuts = (
            ("Alt+C", self.correct_button.click),
            ("Alt+I", self.incorrect_button.click),
            ("Alt+U", self.uncertain_button.click),
            ("Alt+P", self.play_detection_button.click),
            ("Ctrl+Return", lambda: self._save(True)),
            ("Ctrl+Shift+Return", lambda: self._save(False)),
            ("Alt+Left", self.previous_button.click),
            ("Alt+Right", self.next_button.click),
        )
        self._review_shortcuts: list[QShortcut] = []
        for key, callback in shortcuts:
            shortcut = QShortcut(QKeySequence(key), self)
            shortcut.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
            shortcut.activated.connect(callback)
            self._review_shortcuts.append(shortcut)

        tab_order = (
            self.correct_button,
            self.incorrect_button,
            self.uncertain_button,
            self.correction,
            self.notes,
            self.previous_button,
            self.next_button,
            self.save_stop_button,
            self.save_button,
            self.play_context_button,
            self.play_detection_button,
            self.playback_gain,
            self.high_pass,
            self.low_pass,
            self.clear_bounds_button,
            self.apply_bounds_button,
            self.manual_button,
        )
        for current, following in zip(tab_order, tab_order[1:]):
            QWidget.setTabOrder(current, following)

        # A plain Space shortcut would consume spaces typed into Notes or the
        # editable species selector. Event filters let those widgets and focused
        # buttons keep their normal Space behavior.
        for widget in (self, *self.findChildren(QWidget)):
            widget.installEventFilter(self)

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        if (
            event.type() == QEvent.Type.KeyPress
            and event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter)  # type: ignore[attr-defined]
            and event.modifiers() == Qt.KeyboardModifier.NoModifier  # type: ignore[attr-defined]
            and self.isVisible()
        ):
            focus = QApplication.focusWidget()
            if isinstance(focus, QPushButton) and focus.isEnabled():
                focus.click()
                return True
        if (
            event.type() == QEvent.Type.KeyPress
            and event.key() == Qt.Key.Key_Space  # type: ignore[attr-defined]
            and event.modifiers() == Qt.KeyboardModifier.NoModifier  # type: ignore[attr-defined]
            and self.isVisible()
            and self.play_detection_button.isEnabled()
        ):
            focus = QApplication.focusWidget()
            editing_text = focus is not None and (
                focus is self.notes
                or self.notes.isAncestorOf(focus)
                or focus is self.correction
                or self.correction.isAncestorOf(focus)
            )
            if not editing_text and not isinstance(focus, QPushButton):
                self._play_detection()
                return True
        return super().eventFilter(watched, event)

    def set_previous_enabled(self, enabled: bool) -> None:
        """Enable navigation to the previously opened detection."""
        self.previous_button.setEnabled(enabled)

    def set_navigation_position(self, index: int, total: int, has_next: bool) -> None:
        self.position.setText(
            self.tr("Detection %1 of %2 in this review session")
            .replace("%1", str(index))
            .replace("%2", str(total))
        )
        self.next_button.setEnabled(True)
        self.next_button.setText(
            self.tr("Next without saving")
            if has_next
            else self.tr("Finish without saving")
        )

    def clear_detection(self) -> None:
        """Discard the current review before leaving its project or results."""
        self._detection_id = None
        self.position.setText(self.tr("No review session"))
        self.next_button.setEnabled(False)
        self._displayed_species_name = None
        self._original_species_name = None
        self.cleanup_playback_file()
        self._playback_samples = None
        self._playback_sample_rate = 0
        self._playback_channels = 1
        self._playback_source_start_ms = 0
        self._context_start_ms = 0
        self._detection_start_ms = 0
        self._detection_end_ms = 0
        self.spectrogram.clear()
        self.detection_title.setText(self.tr("No detection selected"))
        self.detection_meta.setText(
            self.tr("Choose a detection on the Results tab to begin review.")
        )
        self.verdict_group.setExclusive(False)
        for button in self.verdict_group.buttons():
            button.setChecked(False)
            button.setEnabled(False)
        self.verdict_group.setExclusive(True)
        self._update_correction_control()
        self.notes.clear()
        self.notes.setEnabled(False)
        for control in (
            self.save_button,
            self.save_stop_button,
            self.previous_button,
            self.play_context_button,
            self.play_detection_button,
            self.playback_gain,
            self.high_pass,
            self.low_pass,
        ):
            control.setEnabled(False)

    def show_detection(
        self,
        detection: DetectionResult,
        recording_path: Path,
        frequency_bounds: tuple[int, int] | None = None,
        original_species_name: str | None = None,
    ) -> None:
        logger.info(
            "Showing detection id=%d species=%s recording=%s start_ms=%d end_ms=%d",
            detection.detection_id,
            detection.species_name,
            recording_path,
            detection.start_ms,
            detection.end_ms,
        )
        score = "—" if detection.score is None else f"{detection.score:.3f}"
        predicted_species = original_species_name or detection.species_name
        self.detection_title.setText(f"{predicted_species} · {score}")
        self._detection_id = detection.detection_id
        self._displayed_species_name = detection.species_name
        self._original_species_name = original_species_name or detection.species_name
        for species_name in (detection.species_name, self._original_species_name):
            if (
                species_name not in self.species_by_label
                and species_name not in self._correction_species_names
            ):
                self._correction_species_names.append(species_name)
                self._correction_species_names.sort()
        self.verdict_group.setExclusive(False)
        for button in self.verdict_group.buttons():
            button.setEnabled(True)
            button.setChecked(
                detection.review_verdict is not None
                and button.property("verdictValue") == detection.review_verdict.value
            )
        self.verdict_group.setExclusive(True)
        self._update_correction_control()
        self.notes.setEnabled(True)
        self.notes.setPlainText(detection.review_notes)
        reviewed = detection.review_verdict is not None
        self.save_button.setEnabled(reviewed)
        self.save_stop_button.setEnabled(reviewed)
        self.refresh_media(
            detection.recording_name,
            recording_path,
            detection.start_ms,
            detection.end_ms,
            frequency_bounds,
        )
        self.correct_button.setFocus()

    def refresh_media(
        self,
        recording_name: str,
        recording_path: Path,
        start_ms: int,
        end_ms: int,
        frequency_bounds: tuple[int, int] | None,
    ) -> None:
        """Reload the clip and overlay without replacing the review draft."""
        timestamp = ResultsPage._time_range(start_ms, end_ms)
        self.detection_meta.setText(f"{recording_name}  ·  {timestamp}")
        self._stop_playback()
        self._playback_samples = None
        self._playback_sample_rate = 0
        self._playback_channels = 1
        self._playback_source_start_ms = 0
        self.playback_gain.setEnabled(False)
        self.high_pass.setEnabled(False)
        self.low_pass.setEnabled(False)
        self._detection_start_ms = start_ms
        self._detection_end_ms = end_ms
        midpoint_ms = (start_ms + end_ms) // 2
        self._context_start_ms = max(0, midpoint_ms - 5_000)
        self.play_context_button.setEnabled(False)
        self.play_detection_button.setEnabled(False)
        self.spectrogram.load(
            recording_path,
            start_ms / 1000,
            end_ms / 1000,
            frequency_bounds,
        )

    @Slot(object)
    def _selection_changed(
        self, selection: tuple[float, float, int, int] | None
    ) -> None:
        available = selection is not None and self._detection_id is not None
        self.apply_bounds_button.setEnabled(available)
        self.manual_button.setEnabled(
            available and bool(self._correction_species_names)
        )
        self.clear_bounds_button.setEnabled(available)
        if selection is None:
            self.bounds_status.setText(
                self.tr("Drag on the spectrogram to select time and frequency bounds.")
            )
            return
        start, end, low, high = selection
        self.bounds_status.setText(
            self.tr("%1–%2 seconds · %3–%4 Hz")
            .replace("%1", f"{start:.3f}")
            .replace("%2", f"{end:.3f}")
            .replace("%3", str(low))
            .replace("%4", str(high))
        )

    def _apply_bounds(self) -> None:
        selection = self.spectrogram.selection_bounds()
        if self._detection_id is None or selection is None:
            return
        start, end, low, high = selection
        self.bounds_requested.emit(
            self._detection_id,
            round(start * 1000),
            round(end * 1000),
            low,
            high,
        )

    @Slot(object)
    def _set_review_audio(self, data: ReviewSpectrogram) -> None:
        logger.debug(
            "Preparing review audio: samples=%d rate=%d start=%.3f",
            len(data.audio_samples),
            data.sample_rate,
            data.start_seconds,
        )
        self._playback_samples = data.audio_samples
        self._playback_sample_rate = data.sample_rate
        self._playback_channels = (
            data.audio_samples.shape[1] if data.audio_samples.ndim == 2 else 1
        )
        self._playback_source_start_ms = round(data.start_seconds * 1000)
        self._configure_filter_controls()
        self.playback_gain.setEnabled(True)
        self.high_pass.setEnabled(True)
        self.low_pass.setEnabled(True)
        self._rebuild_playback_audio()
        self.play_context_button.setEnabled(True)
        self.play_detection_button.setEnabled(True)

    def _configure_filter_controls(self) -> None:
        nyquist = self._playback_sample_rate / 2
        for control in (self.high_pass, self.low_pass):
            control.blockSignals(True)
            for index in range(control.count()):
                cutoff = int(control.itemData(index) or 0)
                item = control.model().item(index)
                if item is not None:
                    valid = cutoff == 0 or cutoff < nyquist
                    if control is self.low_pass and cutoff == nyquist:
                        valid = True
                    item.setEnabled(valid)
            current_cutoff = int(control.currentData() or 0)
            invalid = current_cutoff > nyquist or (
                control is self.high_pass and current_cutoff == nyquist
            )
            if invalid:
                control.setCurrentIndex(0)
            control.blockSignals(False)

    def _high_pass_changed(self) -> None:
        high_pass_hz = int(self.high_pass.currentData() or 0)
        low_pass_hz = int(self.low_pass.currentData() or 0)
        if high_pass_hz and low_pass_hz and high_pass_hz >= low_pass_hz:
            self.low_pass.blockSignals(True)
            self.low_pass.setCurrentIndex(0)
            self.low_pass.blockSignals(False)
        self._rebuild_playback_audio()

    def _low_pass_changed(self) -> None:
        high_pass_hz = int(self.high_pass.currentData() or 0)
        low_pass_hz = int(self.low_pass.currentData() or 0)
        if high_pass_hz and low_pass_hz and high_pass_hz >= low_pass_hz:
            self.high_pass.blockSignals(True)
            self.high_pass.setCurrentIndex(0)
            self.high_pass.blockSignals(False)
        self._rebuild_playback_audio()

    def _rebuild_playback_audio(self) -> None:
        if self._playback_samples is None or self._playback_sample_rate <= 0:
            return
        import numpy as np

        self._stop_playback()
        decibels = float(self.playback_gain.currentData() or 0)
        high_pass_hz = int(self.high_pass.currentData() or 0)
        low_pass_hz = int(self.low_pass.currentData() or 0)
        samples = filter_playback_audio(
            np.asarray(self._playback_samples, dtype=np.float32),
            self._playback_sample_rate,
            high_pass_hz=high_pass_hz,
            low_pass_hz=low_pass_hz,
        )
        if decibels > 0:
            gain = 10 ** (decibels / 20)
            samples = np.tanh(samples * gain)
        samples = np.nan_to_num(samples, nan=0.0, posinf=1.0, neginf=-1.0)
        pcm = np.round(np.clip(samples, -1.0, 1.0) * 32767).astype("<i2")
        audio_format = QAudioFormat()
        audio_format.setSampleRate(self._playback_sample_rate)
        audio_format.setChannelCount(self._playback_channels)
        audio_format.setSampleFormat(QAudioFormat.SampleFormat.Int16)
        device = QMediaDevices.defaultAudioOutput()
        if not device.isFormatSupported(audio_format):
            logger.error(
                "Audio output does not support %d-channel Int16 at %d Hz",
                self._playback_channels,
                self._playback_sample_rate,
            )
            self.play_context_button.setEnabled(False)
            self.play_detection_button.setEnabled(False)
            return
        if self._audio_sink is None or self._audio_sink.format() != audio_format:
            if self._audio_sink is not None:
                self._audio_sink.deleteLater()
            self._audio_sink = QAudioSink(device, audio_format, self)
            self._audio_sink.stateChanged.connect(self._audio_state_changed)
        self._audio_data = pcm.tobytes()
        logger.debug(
            "Prepared direct PCM playback: rate=%d channels=%d gain_db=%.1f "
            "high_pass_hz=%d low_pass_hz=%d bytes=%d",
            self._playback_sample_rate,
            self._playback_channels,
            decibels,
            high_pass_hz,
            low_pass_hz,
            len(pcm) * 2,
        )

    def cleanup_playback_file(self) -> None:
        logger.debug("Cleaning direct PCM playback")
        self._stop_playback()
        self._audio_data = b""
        for buffer in self._retired_audio_buffers:
            buffer.close()
        self._retired_audio_buffers.clear()

    def _play_context(self) -> None:
        self._play_range(
            "context", self._context_start_ms, self._context_start_ms + 10_000
        )

    def _play_detection(self) -> None:
        self._play_range("detection", self._detection_start_ms, self._detection_end_ms)

    def _play_range(self, mode: str, start_ms: int, end_ms: int) -> None:
        if self._is_playing() and self._playback_mode == mode:
            self._stop_playback()
            return
        if self._audio_sink is None or not self._audio_data:
            return
        self._stop_playback()
        self._playback_mode = mode
        relative_start = max(0, start_ms - self._playback_source_start_ms)
        self._play_end_ms = max(
            relative_start + 1, end_ms - self._playback_source_start_ms
        )
        self._playback_start_ms = relative_start
        byte_offset = round(
            relative_start
            * self._playback_sample_rate
            * self._playback_channels
            * 2
            / 1000
        )
        buffer = QBuffer(self)
        buffer.setData(QByteArray(self._audio_data))
        buffer.open(QIODevice.OpenModeFlag.ReadOnly)
        buffer.seek(min(byte_offset, buffer.size()))
        self._active_audio_buffer = buffer
        logger.info(
            "Starting direct PCM playback mode=%s relative_start_ms=%d end_ms=%d",
            mode,
            relative_start,
            self._play_end_ms,
        )
        self.spectrogram.set_playback_position(
            (relative_start + self._playback_source_start_ms) / 1000
        )
        self._audio_sink.start(buffer)
        self._playback_processed_origin_us = self._audio_sink.processedUSecs()
        self._playback_elapsed_origin_us = self._audio_sink.elapsedUSecs()
        self._playback_last_processed_us = 0
        self._playback_last_progress_us = 0
        self._cursor_elapsed_timer.restart()
        self._cursor_timer.start()
        self._update_playback_buttons(True)

    def _is_playing(self) -> bool:
        return (
            self._audio_sink is not None
            and self._audio_sink.state() == QtAudio.State.ActiveState
        )

    def _stop_playback(self) -> None:
        if self._audio_sink is not None:
            self._audio_sink.stop()
        self._retire_audio_buffer()
        self._cursor_timer.stop()
        self.spectrogram.set_playback_position(None)
        self._playback_mode = None
        self._update_playback_buttons(False)

    def _retire_audio_buffer(self) -> None:
        if self._active_audio_buffer is None:
            return
        self._retired_audio_buffers.append(self._active_audio_buffer)
        self._active_audio_buffer = None
        while len(self._retired_audio_buffers) > 10:
            buffer = self._retired_audio_buffers.pop(0)
            buffer.close()
            buffer.deleteLater()

    @Slot()
    def _animate_playback_cursor(self) -> None:
        if self._audio_sink is None:
            return
        processed_us, self._playback_last_processed_us = playback_progress_us(
            self._audio_sink,
            self._playback_processed_origin_us,
            self._playback_elapsed_origin_us,
            self._playback_last_processed_us,
        )
        processed_us = unstalled_playback_progress_us(
            processed_us,
            self._playback_last_progress_us,
            self._cursor_elapsed_timer.nsecsElapsed() // 1000,
        )
        self._playback_last_progress_us = processed_us
        position_ms = self._playback_start_ms + round(processed_us / 1000)
        if self._play_end_ms > 0:
            position_ms = min(position_ms, self._play_end_ms)
        self._cursor_position_ms = position_ms
        self.spectrogram.set_playback_position(
            (position_ms + self._playback_source_start_ms) / 1000
        )
        if self._play_end_ms > 0 and position_ms >= self._play_end_ms:
            self._stop_playback()

    @Slot(QtAudio.State)
    def _audio_state_changed(self, state: QtAudio.State) -> None:
        logger.debug(
            "Direct audio state changed: state=%s error=%s",
            state,
            self._audio_sink.error() if self._audio_sink is not None else None,
        )
        playing = state == QtAudio.State.ActiveState
        if playing:
            assert self._audio_sink is not None
            self._playback_processed_origin_us = self._audio_sink.processedUSecs()
            self._playback_elapsed_origin_us = self._audio_sink.elapsedUSecs()
            self._playback_last_processed_us = 0
            self._playback_last_progress_us = 0
            self._cursor_elapsed_timer.restart()
            self._cursor_timer.start()
        elif state in (QtAudio.State.IdleState, QtAudio.State.StoppedState):
            self._cursor_timer.stop()
            self.spectrogram.set_playback_position(None)
            self._playback_mode = None
            self._retire_audio_buffer()
        self._update_playback_buttons(playing)

    def _update_playback_buttons(self, playing: bool) -> None:
        self.play_context_button.setText(
            self.tr("■  Stop")
            if playing and self._playback_mode == "context"
            else self.tr("▶  Play context")
        )
        self.play_detection_button.setText(
            self.tr("■  Stop")
            if playing and self._playback_mode == "detection"
            else self.tr("Play detection")
        )

    def _review_selected(self) -> None:
        self._update_correction_control()
        self.save_button.setEnabled(True)
        self.save_stop_button.setEnabled(True)
        checked = self.verdict_group.checkedButton()
        if (
            checked is not None
            and checked.property("verdictValue") == ReviewVerdict.INCORRECT.value
        ):
            self.correction.setFocus()
        else:
            self.save_button.setFocus()

    def _correction_selected(self) -> None:
        """Move directly to the primary save action after a species choice."""
        self.save_button.setFocus()

    def _update_correction_control(self) -> None:
        checked = self.verdict_group.checkedButton()
        incorrect = (
            checked is not None
            and checked.property("verdictValue") == ReviewVerdict.INCORRECT.value
        )
        self.correction.setEnabled(incorrect)
        self.correction_label.setEnabled(incorrect)
        selected_species = None
        if incorrect and self._displayed_species_name != self._original_species_name:
            selected_species = self._displayed_species_name
        options = [
            name
            for name in self._correction_species_names
            if not incorrect or name != self._original_species_name
        ]
        self.correction.blockSignals(True)
        self._correction_model.setStringList(options)
        self.correction.setCurrentIndex(
            self.correction.findText(selected_species) if selected_species else -1
        )
        self.correction.blockSignals(False)

    def _save(self, advance: bool) -> None:
        checked = self.verdict_group.checkedButton()
        if self._detection_id is None or checked is None:
            return
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        QApplication.processEvents()
        try:
            verdict = ReviewVerdict(str(checked.property("verdictValue")))
            corrected_species_name = (
                self.correction.currentText().strip()
                if verdict is ReviewVerdict.INCORRECT
                else ""
            )
            self.save_requested.emit(
                self._detection_id,
                verdict,
                corrected_species_name,
                self.notes.toPlainText().strip(),
                advance,
            )
        finally:
            QApplication.restoreOverrideCursor()


class ReportsPage(QWidget):
    run_changed = Signal(object)
    validated_report_changed = Signal(str)
    review_export_requested = Signal()
    label_export_requested = Signal()
    help_requested = Signal(str)

    def __init__(self) -> None:
        super().__init__()
        page, outer = page_header(
            self.tr("Reports"),
            self.tr("Track review progress and export structured project results."),
            lambda: self.help_requested.emit("reports"),
        )
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.scroll_area = QScrollArea()
        self.scroll_area.setFrameShape(QFrame.Shape.NoFrame)
        self.scroll_area.setWidgetResizable(True)
        self.scroll_area.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        )
        self.scroll_area.setWidget(page)
        layout.addWidget(self.scroll_area)

        filters = QHBoxLayout()
        filters.addWidget(QLabel(self.tr("Analysis run")))
        self.run = QComboBox()
        self._run_selection_initialized = False
        self.run.currentIndexChanged.connect(self._analysis_run_changed)
        filters.addWidget(self.run, 1)
        filters.addStretch()
        self.label_export_button = QPushButton(self.tr("Export audio labels…"))
        self.label_export_button.setEnabled(False)
        self.label_export_button.clicked.connect(self.label_export_requested)
        filters.addWidget(self.label_export_button)
        self.review_export_button = QPushButton(self.tr("Export detections…"))
        self.review_export_button.setEnabled(False)
        self.review_export_button.clicked.connect(self.review_export_requested)
        filters.addWidget(self.review_export_button)
        outer.addLayout(filters)

        metrics = QHBoxLayout()
        metric_definitions = (
            ("detections_value", self.tr("Detections")),
            ("reviewed_value", self.tr("Reviewed")),
            ("confirmed_value", self.tr("Confirmed")),
            ("corrections_value", self.tr("Corrections")),
        )
        for attribute, label in metric_definitions:
            frame, box = card_layout()
            number = QLabel("0")
            number.setObjectName("metricValue")
            setattr(self, attribute, number)
            caption = QLabel(label)
            caption.setObjectName("muted")
            box.addWidget(number)
            box.addWidget(caption)
            if attribute == "confirmed_value":
                explanation = self.tr(
                    "Correct predictions divided by all reviewed detections, "
                    "including uncertain reviews. Score correctness excludes uncertain reviews."
                )
                number.setToolTip(explanation)
                caption.setToolTip(explanation)
            metrics.addWidget(frame)
        outer.addLayout(metrics)

        self.processing_report, processing_layout = card_layout()
        processing_layout.addWidget(
            section_title(self.tr("Analysis coverage by target species"))
        )
        description = QLabel(
            self.tr(
                "Recordings without detections were still analyzed for the species."
            )
        )
        description.setObjectName("muted")
        processing_layout.addWidget(description)
        self.processing_table = QTableWidget(0, 6)
        self.processing_table.setHorizontalHeaderLabels(
            [
                self.tr("Target species"),
                self.tr("Analyzed"),
                self.tr("With detections"),
                self.tr("Not detected"),
                self.tr("Detections"),
                self.tr("Seconds"),
            ]
        )
        self.processing_table.setAlternatingRowColors(True)
        self.processing_table.setEditTriggers(
            QAbstractItemView.EditTrigger.NoEditTriggers
        )
        self.processing_table.setSortingEnabled(True)
        self.processing_table.setMinimumHeight(150)
        self.processing_table.horizontalHeader().setSectionResizeMode(
            0, QHeaderView.ResizeMode.Stretch
        )
        self.processing_table.setColumnWidth(2, 125)
        processing_layout.addWidget(self.processing_table)
        self.processing_report.setVisible(False)
        outer.addWidget(self.processing_report)

        self.queue_report, queue_layout = card_layout()
        queue_layout.addWidget(section_title(self.tr("Review queues")))
        self.queue_table = QTableWidget(0, 6)
        self.queue_table.setHorizontalHeaderLabels(
            [
                self.tr("Queue"),
                self.tr("Species"),
                self.tr("Detections"),
                self.tr("Reviewed"),
                self.tr("Skipped"),
                self.tr("Remaining"),
            ]
        )
        self.queue_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.queue_table.setAlternatingRowColors(True)
        self.queue_table.setSortingEnabled(True)
        self.queue_table.setMinimumHeight(150)
        self.queue_table.horizontalHeader().setSectionResizeMode(
            0, QHeaderView.ResizeMode.Stretch
        )
        self.queue_table.horizontalHeader().setSectionResizeMode(
            1, QHeaderView.ResizeMode.Stretch
        )
        queue_layout.addWidget(self.queue_table)
        self.queue_report.setVisible(False)
        outer.addWidget(self.queue_report)

        report, report_layout = card_layout()
        header = QHBoxLayout()
        header.addWidget(section_title(self.tr("Review progress by species")))
        header.addStretch()
        self.export_button = QPushButton(self.tr("Export CSV…"))
        self.export_button.setEnabled(False)
        self.export_button.clicked.connect(self._export_csv)
        header.addWidget(self.export_button)
        report_layout.addLayout(header)
        self.table = QTableWidget(0, 9)
        self.table.setHorizontalHeaderLabels(
            [
                self.tr("Species"),
                self.tr("Detections"),
                self.tr("Seconds"),
                self.tr("Reviewed"),
                self.tr("Correct"),
                self.tr("Incorrect"),
                self.tr("Uncertain"),
                self.tr("Needs review"),
                self.tr("Corrections"),
            ]
        )
        self.table.setAlternatingRowColors(True)
        self.table.setSortingEnabled(True)
        self.table.sortItems(0, Qt.SortOrder.AscendingOrder)
        self.table.setMinimumHeight(210)
        self.table.horizontalHeader().setSectionResizeMode(
            0, QHeaderView.ResizeMode.Stretch
        )
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        report_layout.addWidget(self.table)
        validated, validated_layout = card_layout()
        validated_header = QHBoxLayout()
        validated_header.addWidget(section_title(self.tr("Validated results")))
        validated_header.addStretch()
        self.validated_export_button = QPushButton(self.tr("Export CSV…"))
        self.validated_export_button.setEnabled(False)
        self.validated_export_button.clicked.connect(self._export_validated_csv)
        validated_header.addWidget(self.validated_export_button)
        validated_layout.addLayout(validated_header)

        query_row = QHBoxLayout()
        query_row.addWidget(QLabel(self.tr("Summary")))
        self.validated_report_type = QComboBox()
        self.validated_report_type.addItem(self.tr("Detections by species"), "species")
        self.validated_report_type.addItem(
            self.tr("Presence by recording"), "recording"
        )
        self.validated_report_type.addItem(
            self.tr("Presence by date and location"), "date_location"
        )
        self.validated_report_type.addItem(
            self.tr("Correctness by species and score range"), "score_accuracy"
        )
        self.validated_report_type.addItem(
            self.tr("First detection by species and date"), "first_detection"
        )
        self.validated_report_type.currentIndexChanged.connect(
            lambda: self.validated_report_changed.emit(
                str(self.validated_report_type.currentData())
            )
        )
        query_row.addWidget(self.validated_report_type, 1)
        validated_layout.addLayout(query_row)
        validated_note = QLabel(
            self.tr(
                "Accepted detections are marked correct or reassigned to a corrected species."
            )
        )
        validated_note.setObjectName("muted")
        validated_note.setWordWrap(True)
        validated_layout.addWidget(validated_note)
        self.validated_table = QTableWidget(0, 0)
        self.validated_table.setAlternatingRowColors(True)
        self.validated_table.setEditTriggers(
            QAbstractItemView.EditTrigger.NoEditTriggers
        )
        self.validated_table.setSortingEnabled(True)
        self.validated_table.setMinimumHeight(250)
        self.validated_table.horizontalHeader().setMinimumSectionSize(82)
        self.validated_table.verticalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.ResizeToContents
        )
        self.validated_table.setHorizontalScrollMode(QAbstractItemView.ScrollPerPixel)
        self.validated_table.setTextElideMode(Qt.TextElideMode.ElideMiddle)
        self.validated_table.horizontalHeader().setStyleSheet(
            "QHeaderView::section { padding: 6px 3px; }"
        )
        validated_layout.addWidget(self.validated_table)

        tabs = QTabWidget()
        tabs.addTab(report, self.tr("Review progress"))
        tabs.addTab(validated, self.tr("Validated results"))
        outer.addWidget(tabs, 1)
        self._summary = ReportSummary(0, 0, 0, 0, 0, 0, 0, ())
        self._validated_report = ValidatedReport("species", (), ())
        self._export_directory = Path.cwd()

    def configure_runs(self, runs: list[AnalysisRunSummary]) -> None:
        current = self.run.currentData()
        self.run.blockSignals(True)
        self.run.clear()
        for run in runs:
            self.run.addItem(f"{run_label(run)} · {run_counts(run)}", run.id)
        self.run.addItem(self.tr("All detections"), None)
        if not runs:
            selected = 0
            self._run_selection_initialized = False
        elif not self._run_selection_initialized:
            selected = 0
            self._run_selection_initialized = True
        else:
            selected = self.run.findData(current)
            if selected < 0:
                selected = 0
        self.run.setCurrentIndex(max(0, selected))
        self.run.blockSignals(False)

    def current_run_id(self) -> int | None:
        value = self.run.currentData()
        return int(value) if value is not None else None

    def current_run_label(self) -> str:
        return self.run.currentText()

    def _analysis_run_changed(self) -> None:
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        QApplication.processEvents()
        try:
            self.run_changed.emit(self.run.currentData())
        finally:
            QApplication.restoreOverrideCursor()

    def current_validated_report_type(self) -> str:
        return str(self.validated_report_type.currentData())

    def set_validated_report(self, report: ValidatedReport) -> None:
        self._validated_report = report
        headers = {
            "species": self.tr("Species"),
            "species_code": self.tr("Species\ncode"),
            "birdnet_id": self.tr("BirdNET\nID"),
            "scientific_name": self.tr("Scientific\nname"),
            "reviewed": self.tr("Reviewed"),
            "accepted": self.tr("Accepted"),
            "incorrect": self.tr("Incorrect"),
            "uncertain": self.tr("Uncertain"),
            "seconds": self.tr("Seconds"),
            "recording": self.tr("Recording"),
            "date": self.tr("Date"),
            "location": self.tr("Location"),
            "detections": self.tr("Detections"),
            "recordings": self.tr("Recordings"),
            "score_range": self.tr("Score\nrange"),
            "correct": self.tr("Correct"),
            "correctness_percent": self.tr("Correctness\n(%)"),
            "start_seconds": self.tr("Start\n(seconds)"),
            "score": self.tr("Score"),
        }
        self.validated_table.setSortingEnabled(False)
        self.validated_table.clear()
        self.validated_table.setColumnCount(len(report.columns))
        self.validated_table.setHorizontalHeaderLabels(
            [headers.get(column, column) for column in report.columns]
        )
        self.validated_table.setRowCount(len(report.rows))
        decimal_columns = {
            "seconds": 1,
            "correctness_percent": 1,
            "start_seconds": 1,
            "score": 3,
        }
        for row_number, values in enumerate(report.rows):
            for column_number, (column, value) in enumerate(
                zip(report.columns, values)
            ):
                if value is None:
                    item = QTableWidgetItem("—")
                elif column in decimal_columns:
                    item = NumericTableWidgetItem(float(value), decimal_columns[column])
                else:
                    item = QTableWidgetItem()
                    item.setData(Qt.ItemDataRole.DisplayRole, value)
                if value is not None:
                    item.setToolTip(str(value))
                self.validated_table.setItem(row_number, column_number, item)
        header = self.validated_table.horizontalHeader()
        for index, column in enumerate(report.columns):
            title = self.validated_table.horizontalHeaderItem(index)
            if column == "correctness_percent":
                title.setToolTip(
                    self.tr(
                        "Correct predictions divided by correct and incorrect predictions. "
                        "Excludes uncertain reviews."
                    )
                )
            else:
                title.setToolTip(headers.get(column, column))
            flexible = column in {"species", "scientific_name", "recording", "location"}
            header.setSectionResizeMode(
                index,
                (
                    QHeaderView.ResizeMode.Stretch
                    if flexible
                    else QHeaderView.ResizeMode.ResizeToContents
                ),
            )
        self.validated_table.setSortingEnabled(True)
        self.validated_export_button.setEnabled(bool(report.rows))

    def set_summary(self, summary: ReportSummary) -> None:
        self._summary = summary
        self.detections_value.setText(str(summary.detection_count))
        self.reviewed_value.setText(
            self._percentage(summary.reviewed_count, summary.detection_count)
        )
        self.confirmed_value.setText(
            self._percentage(summary.correct_count, summary.reviewed_count)
        )
        self.corrections_value.setText(str(summary.correction_count))
        self.review_export_button.setEnabled(summary.detection_count > 0)
        self.label_export_button.setEnabled(summary.detection_count > 0)
        self.table.setSortingEnabled(False)
        self.table.setRowCount(len(summary.species))
        for row, item in enumerate(summary.species):
            values = (
                item.species_name,
                item.detection_count,
                item.detection_seconds,
                item.reviewed_count,
                item.correct_count,
                item.incorrect_count,
                item.uncertain_count,
                item.needs_review_count,
                item.correction_count,
            )
            for column, value in enumerate(values):
                if column == 2:
                    table_item = NumericTableWidgetItem(float(value))
                else:
                    table_item = QTableWidgetItem()
                    table_item.setData(Qt.ItemDataRole.DisplayRole, value)
                if column == 0:
                    # Keep the complete CSV row linked to the species through sorting.
                    table_item.setData(Qt.ItemDataRole.UserRole, row)
                    table_item.setToolTip(item.species_name)
                self.table.setItem(row, column, table_item)
        self.table.setSortingEnabled(True)
        self.export_button.setEnabled(bool(summary.species))

    def set_export_directory(self, directory: Path) -> None:
        self._export_directory = directory

    def set_label_export_busy(self, busy: bool) -> None:
        self.label_export_button.setEnabled(
            not busy and self._summary.detection_count > 0
        )

    def set_processing_summary(self, summaries: list[SpeciesProcessingSummary]) -> None:
        self.processing_table.setSortingEnabled(False)
        self.processing_table.setRowCount(len(summaries))
        for row, summary in enumerate(summaries):
            values = (
                summary.species_name,
                summary.recordings_analyzed,
                summary.recordings_detected,
                summary.recordings_not_detected,
                summary.detection_count,
                summary.detection_seconds,
            )
            for column, value in enumerate(values):
                if column == 5:
                    table_item = NumericTableWidgetItem(float(value))
                else:
                    table_item = QTableWidgetItem()
                    table_item.setData(Qt.ItemDataRole.DisplayRole, value)
                self.processing_table.setItem(row, column, table_item)
        self.processing_table.setSortingEnabled(True)
        self.processing_report.setVisible(bool(summaries))

    def set_queue_summaries(self, queues: list[ReviewQueueSummary]) -> None:
        self.queue_table.setSortingEnabled(False)
        self.queue_table.setRowCount(len(queues))
        for row, queue in enumerate(queues):
            values = (
                queue.name,
                queue.species_name,
                queue.detection_count,
                queue.reviewed_count,
                queue.skipped_count,
                queue.pending_count,
            )
            for column, value in enumerate(values):
                item = QTableWidgetItem()
                item.setData(Qt.ItemDataRole.DisplayRole, value)
                self.queue_table.setItem(row, column, item)
        self.queue_table.setSortingEnabled(True)
        self.queue_report.setVisible(bool(queues))

    @staticmethod
    def _percentage(value: int, total: int) -> str:
        return "0.0%" if total == 0 else f"{value * 100 / total:.1f}%"

    def _export_csv(self) -> None:
        path, _ = QFileDialog.getSaveFileName(
            self,
            self.tr("Export report"),
            str(self._export_directory / "hawkears-report.csv"),
            self.tr("CSV files (*.csv)"),
        )
        if not path:
            return
        try:
            with Path(path).open("w", newline="", encoding="utf-8") as output:
                writer = csv.writer(output)
                include_ids = any(item.birdnet_id for item in self._summary.species)
                writer.writerow(
                    (
                        "species",
                        "species_code",
                        "scientific_name",
                        "detections",
                        "seconds",
                        "reviewed",
                        "correct",
                        "incorrect",
                        "uncertain",
                        "needs_review",
                        "corrections",
                        *(("birdnet_id",) if include_ids else ()),
                    )
                )
                for row in range(self.table.rowCount()):
                    index = self.table.item(row, 0).data(Qt.ItemDataRole.UserRole)
                    item = self._summary.species[index]
                    writer.writerow(
                        (
                            item.species_name,
                            item.species_code or "",
                            item.scientific_name or "",
                            item.detection_count,
                            f"{item.detection_seconds:.1f}",
                            item.reviewed_count,
                            item.correct_count,
                            item.incorrect_count,
                            item.uncertain_count,
                            item.needs_review_count,
                            item.correction_count,
                            *((item.birdnet_id or "",) if include_ids else ()),
                        )
                    )
        except OSError as error:
            QMessageBox.critical(self, self.tr("Could not export report"), str(error))

    def _export_validated_csv(self) -> None:
        report_name = self._validated_report.report_type.replace("_", "-")
        path, _ = QFileDialog.getSaveFileName(
            self,
            self.tr("Export validated results"),
            str(self._export_directory / f"hawkears-{report_name}.csv"),
            self.tr("CSV files (*.csv)"),
        )
        if not path:
            return
        try:
            with Path(path).open("w", newline="", encoding="utf-8") as output:
                writer = csv.writer(output)
                writer.writerow(self._validated_report.columns)
                for row in range(self.validated_table.rowCount()):
                    values = []
                    for column in range(self.validated_table.columnCount()):
                        item = self.validated_table.item(row, column)
                        numeric_value = (
                            item.data(Qt.ItemDataRole.UserRole) if item else None
                        )
                        values.append(
                            numeric_value
                            if numeric_value is not None
                            else (item.text() if item and item.text() != "—" else "")
                        )
                    writer.writerow(values)
        except OSError as error:
            QMessageBox.critical(self, self.tr("Could not export report"), str(error))


class PageHelpDialog(QDialog):
    """Display packaged, page-specific help without requiring internet access."""

    documentation_requested = Signal()

    def __init__(self, title: str, html: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setModal(False)
        self.resize(720, 620)
        layout = QVBoxLayout(self)
        self.browser = QTextBrowser()
        self.browser.setOpenExternalLinks(True)
        layout.addWidget(self.browser, 1)
        actions = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        documentation = actions.addButton(
            self.tr("Full documentation online"),
            QDialogButtonBox.ButtonRole.ActionRole,
        )
        documentation.clicked.connect(self.documentation_requested)
        actions.rejected.connect(self.reject)
        layout.addWidget(actions)
        self.set_content(title, html)

    def set_content(self, title: str, html: str) -> None:
        """Replace the topic shown in the reusable help window."""
        self.setWindowTitle(self.tr("%1 help").replace("%1", title))
        self.browser.setHtml(html)


class MainWindow(QMainWindow):
    def __init__(
        self,
        class_catalog: list[SpeciesDefinition] | None = None,
        application_paths: ApplicationPaths | None = None,
        initial_project: Path | None = None,
    ) -> None:
        super().__init__()
        self._application_paths = application_paths or resolve_application_paths()
        self.setWindowTitle("HawkEars")
        self.setWindowIcon(brand_icon())
        self.resize(1240, 780)
        self.setMinimumSize(980, 640)
        self._project_open = False
        self._database: ProjectDatabase | None = None
        if class_catalog is None:
            path = catalog_path(self._application_paths.data_root)
            config = get_config(data_root=self._application_paths.data_root)
            class_catalog = (
                load_class_catalog(
                    path, config.hawkears.taxonomy_file, include_birdcode=True
                )
                if path.is_file()
                else []
            )
        self._catalogs = ProjectCatalogs(class_catalog)
        self._class_catalog = class_catalog
        self._page_help_dialog: PageHelpDialog | None = None
        self._review_history: list[int] = []
        self._review_position: ReviewPosition | None = None
        self._review_task: QueryTask | None = None
        self._page_task: QueryTask | None = None
        self._queue_species_task: QueryTask | None = None
        self._result_page: ResultPage | None = None
        self._results_dirty = False
        self._results_loader = ResultsLoader(self)
        self._results_filter_timer = QTimer(self)
        self._results_filter_timer.setSingleShot(True)
        self._results_filter_timer.setInterval(150)
        self._results_filter_timer.timeout.connect(self._request_results_page)

        root = QWidget()
        root.setObjectName("appRoot")
        root_layout = QHBoxLayout(root)
        root_layout.setContentsMargins(0, 0, 0, 0)
        root_layout.setSpacing(0)
        root_layout.addWidget(self._build_sidebar())

        self.pages = QStackedWidget()
        self.pages.setObjectName("pageSurface")
        self.welcome = WelcomePage()
        self.project_page = ProjectPage()
        self.analysis_page = AnalysisPage(self._application_paths)
        self.results_page = ResultsPage()
        self.review_page = ReviewPage(self._class_catalog)
        self.reports_page = ReportsPage()
        for page in (
            self.welcome,
            self.project_page,
            self.analysis_page,
            self.results_page,
            self.review_page,
            self.reports_page,
        ):
            self.pages.addWidget(page)
        root_layout.addWidget(self.pages, 1)
        self.setCentralWidget(root)
        self._memory_process = psutil.Process()
        self._memory_timer = QTimer(self)
        self._memory_timer.setInterval(2_000)
        self._memory_timer.timeout.connect(self._update_memory_status)
        self._memory_timer.start()
        self._update_memory_status()

        self.welcome.create_requested.connect(self._create_project)
        self.welcome.open_requested.connect(self._open_project)
        self.welcome.recent_open_requested.connect(self._open_project_path)
        self.results_page.review_requested.connect(self._start_review)
        self.results_page.filters_changed.connect(self._results_filters_changed)
        self.results_page.page_requested.connect(self._change_results_page)
        self.results_page.run_changed.connect(self._results_run_changed)
        self.results_page.queue_changed.connect(self._results_queue_changed)
        self.results_page.review_order_changed.connect(
            self._results_review_order_changed
        )
        self.results_page.confirmation_changed.connect(
            self._results_confirmation_changed
        )
        self.results_page.create_queue_requested.connect(self._create_review_queue)
        self.results_page.delete_queue_requested.connect(self._delete_review_queue)
        self.results_page.clear_reviews_requested.connect(self._clear_run_reviews)
        self.reports_page.run_changed.connect(self._load_report_summary)
        self.reports_page.validated_report_changed.connect(self._load_validated_report)
        self.reports_page.review_export_requested.connect(
            self._export_reviewed_detections
        )
        self.reports_page.label_export_requested.connect(self._export_audio_labels)
        self.review_page.save_requested.connect(self._save_review)
        self.review_page.bounds_requested.connect(self._apply_detection_bounds)
        self.review_page.manual_button.clicked.connect(self._add_manual_detection)
        self.review_page.previous_requested.connect(self._open_previous_review)
        self.review_page.next_requested.connect(self._next_without_saving)
        self.project_page.analysis_scope_changed.connect(self._change_scope)
        self.project_page.recording_scope_changed.connect(self._save_recording_scope)
        self.project_page.edit_species_requested.connect(self._edit_species)
        self.analysis_page.settings_changed.connect(self._save_analysis_settings)
        self.analysis_page.coverage.remove_requested.connect(self._remove_unsupported)
        self.analysis_page.results_requested.connect(self._view_analysis_results)
        self.analysis_page.manage_run_requested.connect(self._manage_analysis_runs)
        self.analysis_page.run_requested.connect(self._start_analysis)
        self.analysis_page.resume_requested.connect(self._resume_analysis)
        self.analysis_page.import_requested.connect(self._start_import)
        self.analysis_page.cancel_requested.connect(self._cancel_analysis)
        for help_page in (
            self.project_page,
            self.analysis_page,
            self.results_page,
            self.review_page,
            self.reports_page,
        ):
            help_page.help_requested.connect(self._show_page_help)
        self._analysis_thread: QThread | None = None
        self._analysis_runner: AnalysisRunner | HawkEarsImportRunner | None = None
        self._export_thread: QThread | None = None
        self._export_runner: LabelExportRunner | None = None
        self._run_delete_thread: QThread | None = None
        self._run_delete_runner: AnalysisRunDeleteRunner | None = None
        self._run_delete_progress: QProgressDialog | None = None
        self._run_management_dialog: AnalysisRunsDialog | None = None
        self._build_menu()
        self._refresh_welcome_recent_projects()
        if initial_project is not None:
            self._open_project_path(initial_project)

    def _build_sidebar(self) -> QWidget:
        sidebar = QFrame()
        sidebar.setObjectName("sidebar")
        scroll = QScrollArea()
        scroll.setFixedWidth(220)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setWidget(sidebar)
        self._sidebar = sidebar
        layout = QVBoxLayout(sidebar)
        layout.setContentsMargins(16, 22, 16, 18)
        layout.setSpacing(6)
        brand_row = QHBoxLayout()
        brand_row.setSpacing(10)
        icon = QLabel()
        icon.setFixedSize(45, 45)
        icon.setPixmap(brand_pixmap(45, 45))
        brand = QLabel("HawkEars")
        brand.setObjectName("brand")
        brand_row.addWidget(icon)
        brand_row.addWidget(brand)
        brand_row.addStretch()
        layout.addLayout(brand_row)
        layout.addSpacing(4)
        self.project_chip = QPushButton(self.tr("NO PROJECT\nCreate or open…"))
        self.project_chip.setObjectName("projectChip")
        self.project_menu = QMenu(self.project_chip)
        self.project_menu.aboutToShow.connect(self._populate_project_menu)
        self.project_chip.setMenu(self.project_menu)
        layout.addWidget(self.project_chip)
        layout.addSpacing(4)
        self.nav_buttons: list[QPushButton] = []
        navigation = (
            self.tr("Project"),
            self.tr("Analyze"),
            self.tr("Results"),
            self.tr("Review"),
            self.tr("Reports"),
        )
        for index, name in enumerate(navigation, start=1):
            button = QPushButton(name)
            button.setProperty("nav", True)
            button.setCheckable(True)
            button.setAutoExclusive(True)
            button.setEnabled(False)
            if index == 4:
                button.clicked.connect(self._review_results_selection)
            else:
                button.clicked.connect(
                    lambda checked=False, page=index: self._show_page(page)
                )
            layout.addWidget(button)
            self.nav_buttons.append(button)
        layout.addStretch()
        memory_tooltip = self.tr(
            "HawkEars shows resident memory used by this application. Available "
            "shows memory the operating system can provide without swapping. "
            "Virtual and GPU memory are not included."
        )
        memory_card = QFrame()
        memory_card.setObjectName("memoryCard")
        memory_card.setToolTip(memory_tooltip)
        memory_layout = QGridLayout(memory_card)
        memory_layout.setContentsMargins(11, 9, 11, 9)
        memory_layout.setHorizontalSpacing(8)
        memory_layout.setVerticalSpacing(4)
        memory_title = QLabel(self.tr("Memory"))
        memory_title.setObjectName("memoryTitle")
        memory_layout.addWidget(memory_title, 0, 0, 1, 2)
        app_memory_name = QLabel(self.tr("HawkEars"))
        app_memory_name.setObjectName("memoryLabel")
        memory_layout.addWidget(app_memory_name, 1, 0)
        self.app_memory_label = QLabel()
        self.app_memory_label.setObjectName("memoryValue")
        self.app_memory_label.setAlignment(Qt.AlignmentFlag.AlignRight)
        memory_layout.addWidget(self.app_memory_label, 1, 1)
        available_memory_name = QLabel(self.tr("Available"))
        available_memory_name.setObjectName("memoryLabel")
        memory_layout.addWidget(available_memory_name, 2, 0)
        self.available_memory_label = QLabel()
        self.available_memory_label.setObjectName("memoryValue")
        self.available_memory_label.setAlignment(Qt.AlignmentFlag.AlignRight)
        memory_layout.addWidget(self.available_memory_label, 2, 1)
        layout.addWidget(memory_card)
        self.cache_panel = CachePanel(self._application_paths.data_root)
        layout.addWidget(self.cache_panel)
        self._temperature_panel = TemperaturePanel(util.get_device())
        layout.addWidget(self._temperature_panel)
        layout.addSpacing(2)
        self.version_label = QLabel(self.tr("Version %1").replace("%1", __version__))
        self.version_label.setObjectName("brandSubtle")
        self.version_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.version_label)
        return scroll

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if not hasattr(self, "_sidebar"):
            return
        compact = self.height() < 750
        if self._sidebar.property("compact") == compact:
            return
        self._sidebar.setProperty("compact", compact)
        layout = self._sidebar.layout()
        layout.setContentsMargins(16, 8 if compact else 22, 16, 8 if compact else 18)
        layout.setSpacing(3 if compact else 6)
        self._sidebar.setStyleSheet(
            'QPushButton[nav="true"] { padding: 4px 12px; } #projectChip { padding: 6px 10px; }'
            if compact else ""
        )

    def _update_memory_status(self) -> None:
        """Refresh the compact, cross-platform sidebar memory summary."""
        memory = self._memory_snapshot()
        if memory is None:
            self.app_memory_label.setText("—")
            self.available_memory_label.setText("—")
            return

        resident_bytes, available_bytes = memory
        gibibyte = 1024**3
        self.app_memory_label.setText(
            self.tr("%1 GB").replace("%1", f"{resident_bytes / gibibyte:.1f}")
        )
        self.available_memory_label.setText(
            self.tr("%1 GB").replace("%1", f"{available_bytes / gibibyte:.1f}")
        )
        critical = available_bytes < gibibyte
        if self.available_memory_label.property("critical") != critical:
            self.available_memory_label.setProperty("critical", critical)
            self.available_memory_label.style().unpolish(self.available_memory_label)
            self.available_memory_label.style().polish(self.available_memory_label)

    def _memory_snapshot(self) -> tuple[int, int] | None:
        """Return resident process and system-available memory in bytes."""
        try:
            return (
                self._memory_process.memory_info().rss,
                psutil.virtual_memory().available,
            )
        except (psutil.Error, OSError):
            return None

    def _build_menu(self) -> None:
        file_menu = self.menuBar().addMenu(self.tr("File"))
        new_action = QAction(self.tr("New project…"), self)
        new_action.setShortcut("Ctrl+N")
        new_action.triggered.connect(self._create_project)
        open_action = QAction(self.tr("Open project…"), self)
        open_action.setShortcut("Ctrl+O")
        open_action.triggered.connect(self._open_project)
        self.close_project_action = QAction(self.tr("Close project"), self)
        self.close_project_action.setEnabled(False)
        self.close_project_action.triggered.connect(self._close_project)
        quit_action = QAction(self.tr("Quit"), self)
        quit_action.setShortcut("Ctrl+Q")
        quit_action.triggered.connect(QApplication.quit)
        self.copy_projects_action = QAction(
            self.tr("Copy projects from HawkEars 2.3…"), self
        )
        self.copy_projects_action.triggered.connect(self._copy_projects)
        file_menu.addActions(
            [
                new_action,
                open_action,
                self.copy_projects_action,
                self.close_project_action,
            ]
        )
        file_menu.addSeparator()
        file_menu.addAction(quit_action)

        help_menu = self.menuBar().addMenu(self.tr("Help"))
        page_help_action = QAction(self.tr("Help for this page"), self)
        page_help_action.setShortcut("F1")
        page_help_action.triggered.connect(self._show_current_page_help)
        documentation_action = QAction(self.tr("HawkEars documentation"), self)
        documentation_action.triggered.connect(
            lambda: self._open_help_url(f"{PROJECT_URL}/blob/main/GUI.md")
        )
        issue_action = QAction(self.tr("Report an issue"), self)
        issue_action.triggered.connect(
            lambda: self._open_help_url(f"{PROJECT_URL}/issues")
        )
        log_action = QAction(self.tr("Open log folder"), self)
        log_action.triggered.connect(self._open_log_folder)
        diagnostics_action = QAction(self.tr("Copy diagnostic information"), self)
        diagnostics_action.triggered.connect(self._copy_diagnostic_information)
        about_action = QAction(self.tr("About HawkEars"), self)
        about_action.triggered.connect(self._show_about)
        help_menu.addActions(
            [page_help_action, documentation_action, issue_action, log_action]
        )
        help_menu.addSeparator()
        help_menu.addActions([diagnostics_action, about_action])

    def _show_current_page_help(self) -> None:
        topics = {
            0: "overview",
            1: "project",
            2: "analyze",
            3: "results",
            4: "review",
            5: "reports",
        }
        self._show_page_help(topics.get(self.pages.currentIndex(), "overview"))

    def _show_page_help(self, topic: str) -> None:
        title, html = self._page_help_content(topic)
        if self._page_help_dialog is None:
            self._page_help_dialog = PageHelpDialog(title, html, self)
            self._page_help_dialog.documentation_requested.connect(
                lambda: self._open_help_url(f"{PROJECT_URL}/blob/main/GUI.md")
            )
        else:
            self._page_help_dialog.set_content(title, html)
        self._page_help_dialog.show()
        self._page_help_dialog.raise_()
        self._page_help_dialog.activateWindow()

    def _page_help_content(self, topic: str) -> tuple[str, str]:
        content = {
            "overview": (
                self.tr("HawkEars"),
                self.tr(
                    "<h2>HawkEars workflow</h2>"
                    "<p>Create or open a project, choose target species and recordings, "
                    "run an analysis, inspect its detections, review selected detections, "
                    "and export reports or labels.</p>"
                    "<p>A project stores settings, analysis runs, detections, review "
                    "queues, and review history. It does not copy the audio recordings, "
                    "so keep those recordings available at their original paths.</p>"
                ),
            ),
            "project": (
                self.tr("Project"),
                self.tr(
                    "<h2>Define the project scope</h2>"
                    "<p>Canada / Northern USA uses regional filters. Global uses the worldwide "
                    "BirdNET catalog. Changing scope clears targets and location settings. "
                    "After a run, create another project to reuse the same recordings in a different scope.</p>"
                    "<h3>Target species</h3>"
                    "<p>Search by common or scientific name, species code, eBird code or BirdNET ID. "
                    "Use Group to show all targets or only birds, amphibians or mammals. "
                    "Preview model coverage here and choose the actual models on Analyze. "
                    "Select supported adds only supported species matching the current filters. "
                    "Clearing visible rows preserves hidden selections.</p>"
                    "<p>In Canada / Northern USA projects, <b>Yes</b> in the "
                    "<b>Songs only</b> column means the song filter is available for "
                    "that bird. Enable it on the Analyze page.</p>"
                    "<p>Select the species HawkEars should include in analysis results. "
                    "The selection is saved with each analysis run, so changing it later "
                    "does not alter earlier runs.</p>"
                    "<h3>Recording directory</h3>"
                    "<p>Choose the directory containing the audio recordings. Enable "
                    "<b>Include recordings in subdirectories</b> when recordings are "
                    "organized below that directory.</p>"
                    "<p>The project stores paths to recordings rather than copies of the "
                    "audio. Moving or deleting them prevents later review and playback.</p>"
                ),
            ),
            "analyze": (
                self.tr("Analyze"),
                self.tr(
                    "<h2>Run inference</h2>"
                    "<p><b>Models</b> selects HawkEars, BirdCODE, BirdNET or a combination. "
                    "The coverage summary counts target species supported by at least one "
                    "selected model with a positive weight. Choose <b>View species</b> "
                    "to inspect unsupported targets. Change models or confirm removal "
                    "from the project selection. Previous runs keep their original targets.</p>"
                    "<p>Use the install buttons for missing model files. "
                    "<b>View details</b> explains setup issues, including the separate "
                    "BirdCODE runtime. Global BirdCODE requires the full 9,422-label "
                    "checkpoint. Resume checks the saved models and species.</p>"
                    "<p><b>Minimum score</b> excludes lower-confidence detections.</p>"
                    "<p><b>Songs only</b> suppresses calls for supported birds in "
                    "Canada / Northern USA projects. Check the Songs only column in "
                    "Edit species. Other species and retained confidence scores are unchanged.</p>"
                    "<p><b>HawkEars models</b> selects 1 to 4 models for the HawkEars ensemble. Using more "
                    "models improves accuracy, but takes longer and uses more memory.</p>"
                    "<p>Increasing <b>Worker threads</b> may reduce elapsed time, but uses "
                    "more memory. There is usually little benefit to using more than three "
                    "worker threads.</p>"
                    "<p>Use <b>Label format</b> to choose either variable- or fixed-length "
                    "detection labels. If you choose variable-length labels, you can specify "
                    "a minimum length to omit shorter detections, or a maximum length to "
                    "split longer detections into multiple labels.</p>"
                    "<h3>Cache inference results</h3>"
                    "<p>Keep this checked to reuse scores when changing the minimum "
                    "score or target species. HawkEars saves separate caches for each "
                    "scope and model configuration under <b>HawkEars-cache</b> in the "
                    "recording directory. Uncheck it to run without reading or writing cached scores.</p>"
                    "<p>Turning on Songs only reuses cached main scores. HawkEars adds song "
                    "scores when a selected, supported bird reaches the minimum score.</p>"
                    "<p>The sidebar shows total cache use, estimated additional space before "
                    "compression and free space on the recording drive. To reclaim space, "
                    "choose <b>Clear cache…</b> from the project menu. This affects all "
                    "projects using that directory and keeps recordings and saved results.</p>"
                    "<h3>Location and date</h3>"
                    "<p>Canada / Northern USA supports geographic occurrence filtering and "
                    "location-specific heuristics. Set a location for the whole project "
                    "or per recording in a CSV file. Global runs skip regional filters and "
                    "Canadian heuristics.</p>"
                    "<h3>Runs, cancellation, and resuming</h3>"
                    "<p>A new run preserves its settings and results. Cancellation is "
                    "cooperative: active recordings finish and are saved, but no more are "
                    "started. Resume continues an incomplete run with its original inference "
                    "settings, skips completed recordings, and uses the currently selected "
                    "worker-thread count and cache option.</p>"
                    "<p>Manage runs shows the saved scope and models. Initialization and "
                    "inference times add up across attempts. Processing speed divides "
                    "audio duration by inference time and excludes time between attempts.</p>"
                    "<p><b>Import analysis results</b> loads compatible Audacity or CSV "
                    "output produced by the HawkEars command-line interface or exported "
                    "from Reports. Imports keep only selected targets. Include corrected "
                    "and manually added species in your selection before reimporting labels.</p>"
                ),
            ),
            "results": (
                self.tr("Results"),
                self.tr(
                    "<h2>Find and organize detections</h2>"
                    "<p><b>Analysis run</b> selects the inference results to display. "
                    "<b>Review queue</b> selects a saved subset created for a particular "
                    "review purpose. Search by name, species code, eBird code or BirdNET ID. "
                    "Search, species, and review-state filters narrow the "
                    "full result set. Use <b>Previous page</b> and <b>Next page</b> "
                    "to browse the matches.</p>"
                    "<p>Click a table heading to sort all matching detections in a run. "
                    "Table sorting changes only the display. <b>Review order</b> controls which pending queue "
                    "member is presented next without changing queue membership.</p>"
                    "<h3>Review queues</h3>"
                    "<p>A queue is a saved, reproducible sample of one species from one "
                    "analysis run. It is useful when reviewing every detection would be "
                    "impractical. Sampling order preserves the order produced by the queue's "
                    "strategy; the other review orders prioritize score or recording time.</p>"
                    "<p>Location and time strategies appear only when the selected species "
                    "have the required recording metadata.</p>"
                    "<p><b>Delete queue</b> removes the saved queue and its membership. "
                    "It does not delete detections or completed reviews.</p>"
                    "<p>For supported presence queues, <b>Skip remaining after confirmation</b> "
                    "marks remaining detections for the same location, or location and date, "
                    "as skipped after the queued species is confirmed. Turning it off or "
                    "changing the confirming review restores applicable detections.</p>"
                    "<h3>Opening a detection</h3>"
                    "<p>Choose <b>Review displayed results</b> to review the results matching "
                    "the current filters. Review begins with the selected row, or the first "
                    "displayed result if no row is selected. You can also double-click a row "
                    "to begin there.</p>"
                    "<p><b>Time of day</b> is derived from the recording timestamp. "
                    "<b>Detection offset</b> is the detection's position relative to the "
                    "start of its recording. A dash means the required recording time is "
                    "not available.</p>"
                ),
            ),
            "review": (
                self.tr("Review"),
                self.tr(
                    "<h2>Validate a detection</h2>"
                    "<p>The spectrogram shows ten seconds around the detection. Play the "
                    "whole context or only the detected interval. Playback gain and high- "
                    "or low-pass filters affect listening only; they do not change the "
                    "recording or analysis scores.</p>"
                    "<p>Drag on the spectrogram and choose <b>Apply bounds</b> to revise time "
                    "and frequency bounds. Mark the identification correct, incorrect, or "
                    "uncertain. For an incorrect identification, you may select a corrected "
                    "species different from the original detected species, or leave Correct "
                    "species blank when the correct identification is unknown.</p>"
                    "<p>Enter a unique name or code for corrections. Choose <b>Add detection</b> "
                    "to save the selected area as a separate annotation under <b>All detections</b>.</p>"
                    "<p><b>Save and next</b> stores the review and advances according to the "
                    "Results ordering selected at the start of the session. "
                    "<b>Save and stop</b> stores it and "
                    "returns without advancing. <b>Previous detection</b> returns to the "
                    "detection you previously opened without saving current unsaved edits. "
                    "<b>Next without saving</b> discards unsaved review edits and moves "
                    "forward without changing the stored review or marking it skipped. "
                    "At the end, <b>Finish without saving</b> returns to Results. "
                    "The position indicator counts the initial session selection, not "
                    "completed reviews; filtered-out detections are bypassed. "
                    "Reviews and corrections append revision "
                    "history; original inference values remain available for reporting.</p>"
                    "<h3>Keyboard workflow</h3>"
                    "<p>Use <b>Alt+C</b>, <b>Alt+I</b>, or <b>Alt+U</b> to mark a detection "
                    "correct, incorrect, or uncertain. Correct and uncertain move focus to "
                    "Save and next; incorrect moves focus to the optional Correct species "
                    "field. Selecting a corrected species then moves focus to Save and next; "
                    "you can also leave it blank and use the save shortcut.</p>"
                    "<p>Use <b>Ctrl+Enter</b> to save and advance, <b>Ctrl+Shift+Enter</b> to "
                    "save and stop, <b>Alt+Left</b> for the previous detection, and "
                    "<b>Alt+Right</b> to move on without saving. "
                    "<b>Space</b> plays or stops the detection unless you are typing in Notes, "
                    "choosing a species, or using a focused button. Tab moves through verdicts, "
                    "review details, save actions, and then playback controls.</p>"
                ),
            ),
            "reports": (
                self.tr("Reports"),
                self.tr(
                    "<h2>Summarize and export work</h2>"
                    "<p>Select an analysis run or all detections. Analysis coverage shows "
                    "which target species were processed even when none were detected. Review "
                    "queue and species tables summarize completed and remaining work.</p>"
                    "<p><b>Review progress</b> reports detection and verdict counts. "
                    "<b>Validated results</b> include accepted detections—those marked correct "
                    "or reassigned to a corrected species—and can summarize presence, score "
                    "accuracy, or first detections.</p>"
                    "<p><b>Export detections</b> creates a detailed filtered CSV containing "
                    "all detections or selected review states. "
                    "<b>Export audio labels</b> creates Audacity label files or Raven selection "
                    "tables per recording, or one combined CSV. Global codes use eBird codes "
                    "when available and BirdNET IDs otherwise. You can also export BirdNET IDs "
                    "for every global label. The CSV buttons export the table or validated "
                    "summary currently shown.</p>"
                ),
            ),
        }
        return content.get(topic, content["overview"])

    def _open_help_url(self, url: str) -> None:
        if not QDesktopServices.openUrl(QUrl(url)):
            QMessageBox.warning(
                self,
                self.tr("Could not open link"),
                self.tr("Open this address in a web browser:\n%1").replace("%1", url),
            )

    def _open_log_folder(self) -> None:
        path = diagnostic_directory()
        if not QDesktopServices.openUrl(QUrl.fromLocalFile(str(path))):
            QMessageBox.warning(
                self,
                self.tr("Could not open log folder"),
                self.tr("The HawkEars logs are stored in:\n%1").replace(
                    "%1", str(path)
                ),
            )

    def _diagnostic_information(self) -> str:
        project_path = str(self._database.path) if self._database is not None else "—"
        memory = self._memory_snapshot()
        if memory is None:
            resident_memory = available_memory = "—"
        else:
            gibibyte = 1024**3
            resident_memory = f"{memory[0] / gibibyte:.1f} GB"
            available_memory = f"{memory[1] / gibibyte:.1f} GB"
        return "\n".join(
            (
                self.tr("HawkEars: %1").replace("%1", __version__),
                self.tr("Python: %1").replace("%1", platform.python_version()),
                self.tr("Qt: %1").replace("%1", qVersion()),
                self.tr("Platform: %1").replace("%1", platform.platform()),
                self.tr("Inference device: %1").replace("%1", str(util.get_device())),
                self.tr("HawkEars resident memory: %1").replace("%1", resident_memory),
                self.tr("System memory available: %1").replace("%1", available_memory),
                self.tr("Data directory: %1").replace(
                    "%1", str(self._application_paths.data_root)
                ),
                self.tr("Project: %1").replace("%1", project_path),
                self.tr("Log directory: %1").replace("%1", str(diagnostic_directory())),
            )
        )

    def _copy_diagnostic_information(self) -> None:
        QApplication.clipboard().setText(self._diagnostic_information())
        self.statusBar().showMessage(self.tr("Diagnostic information copied."), 4000)

    def _show_about(self) -> None:
        QMessageBox.about(
            self,
            self.tr("About HawkEars"),
            self.tr(
                "<h3>HawkEars %1</h3>"
                "<p>A bioacoustic classifier for birds and amphibians.</p>"
                '<p><a href="%2">GitHub project</a> · MIT License</p>'
            )
            .replace("%1", __version__)
            .replace("%2", PROJECT_URL),
        )

    def _create_project(self) -> None:
        scope = "canada"
        if self._project_task_running():
            self._show_project_busy_message()
            return
        project_directory = self._project_directory(create=True)
        path, _ = QFileDialog.getSaveFileName(
            self,
            self.tr("Create HawkEars project"),
            str(project_directory / self.tr("Untitled.hawkears")),
            self.tr("HawkEars projects (*.hawkears)"),
        )
        if path:
            project_path = Path(path)
            if not project_path.suffix:
                project_path = project_path.with_suffix(".hawkears")
            try:
                if not self._catalogs.for_scope(scope):
                    raise ValueError(
                        self.tr("The requested species catalog is unavailable.")
                    )
                database = ProjectDatabase.create(
                    project_path, project_path.stem, scope=scope
                )
            except (
                FileExistsError,
                OSError,
                MigrationError,
                ValueError,
                sqlite3.DatabaseError,
            ) as error:
                QMessageBox.critical(
                    self, self.tr("Could not create project"), str(error)
                )
                return
            self._activate_project(database.project.get().name, database=database)

    def _open_project(self) -> None:
        if self._project_task_running():
            self._show_project_busy_message()
            return
        project_directory = self._project_directory()
        path, _ = QFileDialog.getOpenFileName(
            self,
            self.tr("Open HawkEars project"),
            str(project_directory),
            self.tr("HawkEars projects (*.hawkears);;SQLite databases (*.sqlite *.db)"),
        )
        if path:
            self._open_project_path(Path(path))

    def _open_project_path(self, path: Path) -> None:
        logger.info("Opening project: %s", path)
        if self._project_task_running():
            self._show_project_busy_message()
            return
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        QApplication.processEvents()
        error: Exception | None = None
        try:
            database = ProjectDatabase.open(path)
            self._activate_project(database.project.get().name, database=database)
        except (
            InvalidProjectError,
            MigrationError,
            OSError,
            sqlite3.DatabaseError,
            ValueError,
        ) as caught:
            error = caught
        finally:
            QApplication.restoreOverrideCursor()
        if error is not None:
            logger.error(
                "Could not open project %s",
                path,
                exc_info=(type(error), error, error.__traceback__),
            )
            QMessageBox.critical(self, self.tr("Could not open project"), str(error))
        else:
            logger.info("Project opened: %s", path)

    def _project_directory(self, create: bool = False) -> Path:
        """Return the projects directory beside HawkEars' data directory."""
        directory = self._application_paths.projects_directory
        if create:
            directory.mkdir(parents=True, exist_ok=True)
        return directory if directory.is_dir() else self._application_paths.data_root

    def _activate_project(self, name: str, *, database: ProjectDatabase) -> None:
        # Resolve resources before replacing the active project. A missing or
        # malformed global catalog must not leave a Canadian project half-open.
        scope = database.project.get().scope
        catalog = self._catalogs.for_scope(scope)
        if scope == "canada":
            database.species.reconcile_catalog_keys(catalog)
        else:
            database.species.refresh_global_names(catalog)
        self._clear_review()
        self._class_catalog = catalog
        self.review_page.set_class_catalog(catalog)
        self._reset_results_page()
        # Run and queue IDs are local to a project.
        self.results_page.configure_runs([])
        self.results_page.configure_queues([])
        self.results_page.reset_filters()
        self.reports_page.configure_runs([])
        self._project_open = True
        self.close_project_action.setEnabled(True)
        self._database = database
        recovered_runs = database.analysis.recover_interrupted_runs()
        if recovered_runs:
            logger.warning("Recovered interrupted analysis runs: %s", recovered_runs)
        self._remember_project(database.path)
        self._refresh_welcome_recent_projects()
        self.setWindowTitle(name)
        self.project_chip.setText(self.tr("CURRENT PROJECT\n%1").replace("%1", name))
        self._update_navigation()
        self._load_recording_scope()
        self.analysis_page.reset_run_status()
        self._load_results()
        self._show_page(1)

    def _update_navigation(self) -> None:
        """Enable pages whose project prerequisites have been satisfied."""
        assert self._database is not None
        project = self._database.project.get()
        recording_directory = project.resolved_recording_directory(self._database.path)
        self.project_page.configure_scope(
            project.scope, locked=self._database.project.scope_locked()
        )
        analysis_ready = (
            recording_directory is not None
            and recording_directory.is_dir()
            and self._database.species.has_project_species()
        )
        has_completed_run = any(
            run.status == "completed" or run.detection_count > 0
            for run in self._database.analysis.list_runs()
        )
        for index, button in enumerate(self.nav_buttons):
            button.setEnabled(
                index == 0 or (index == 1 and analysis_ready) or has_completed_run
            )

    def offer_project_copy(self) -> None:
        """Offer legacy projects once, after setup and on a normal launch."""
        self._copy_projects(automatic=True)

    def _copy_projects(self, *, automatic: bool = False) -> None:
        settings = QSettings()
        key = "offeredProjectCopy23"
        if automatic and settings.value(key, False, type=bool):
            return
        directory = self._application_paths.projects_directory
        sources = legacy_projects()
        if automatic and not any(
            not target_exists(directory / p.name) for p in sources
        ):
            return
        dialog = ProjectCopyDialog(self, sources, directory)
        settings.setValue(key, True)
        dialog.exec()
        worker = dialog.worker
        dialog.deleteLater()
        if worker is None:
            return
        worker.wait()
        for path in reversed(worker.copied):
            self._remember_project(path)
        self._refresh_welcome_recent_projects()
        summary = self.tr("Projects copied: %1").replace("%1", str(len(worker.copied)))
        if worker.errors:
            QMessageBox.warning(
                self,
                self.tr("Some projects could not be copied"),
                summary + "\n\n" + "\n".join(worker.errors),
            )
        else:
            QMessageBox.information(
                self, self.tr("Projects copied"), summary + "\n" + str(directory)
            )

    def _populate_project_menu(self) -> None:
        self.project_menu.clear()
        new_action = self.project_menu.addAction(self.tr("New project…"))
        new_action.triggered.connect(self._create_project)
        open_action = self.project_menu.addAction(self.tr("Open project…"))
        open_action.triggered.connect(self._open_project)
        self.project_menu.addAction(self.copy_projects_action)

        recent_paths = self._recent_projects()
        if recent_paths:
            recent_menu = self.project_menu.addMenu(self.tr("Recent projects"))
            for path in recent_paths:
                action = recent_menu.addAction(f"{path.stem} — {path.parent}")
                action.setToolTip(str(path))
                action.triggered.connect(
                    lambda checked=False, project_path=path: self._open_project_path(
                        project_path
                    )
                )

        self.project_menu.addSeparator()
        clear_action = self.project_menu.addAction(self.tr("Clear cache…"))
        clear_action.setEnabled(
            bool(
                self._project_open
                and not self._project_task_running()
                and self.cache_panel.space
                and self.cache_panel.space.used
            )
        )
        clear_action.triggered.connect(self.cache_panel.confirm_clear)
        close_action = self.project_menu.addAction(self.tr("Close current project"))
        close_action.setEnabled(self._project_open)
        close_action.triggered.connect(self._close_project)

    @staticmethod
    def _recent_projects() -> list[Path]:
        stored = QSettings().value("recentProjects", [])
        if isinstance(stored, str):
            stored = [stored]
        return [Path(value) for value in stored if Path(value).is_file()][:8]

    @staticmethod
    def _remember_project(path: Path) -> None:
        resolved = path.resolve()
        recent = [item for item in MainWindow._recent_projects() if item != resolved]
        QSettings().setValue(
            "recentProjects", [str(item) for item in [resolved, *recent][:8]]
        )

    def _refresh_welcome_recent_projects(self) -> None:
        self.welcome.configure_recent_projects(self._recent_projects()[:3])

    def _load_recording_scope(self) -> None:
        assert self._database is not None
        project = self._database.project.get()
        target_species = self._database.species.list_project_species()
        self.project_page.configure_species_summary(
            [species.common_name for species in target_species],
            selection_enabled=bool(self._class_catalog),
        )
        recording_directory = project.resolved_recording_directory(self._database.path)
        self.project_page.configure_recording_scope(
            recording_directory,
            recurse=project.recurse,
            browse_root=self._database.path.parent,
            editable=True,
        )
        self.analysis_page.configure(
            analysis_settings(project.analysis_settings_json),
            recording_directory=recording_directory,
            recurse=project.recurse,
            target_species=target_species,
            project_path=self._database.path,
            editable=True,
            project_directory=self._database.path.parent,
        )
        self.cache_panel.configure(
            recording_directory,
            project.recurse,
            self.analysis_page.cache_settings(),
            grouse=any(
                species.canonical_key in {"hawkears:RUGR", "hawkears:SPGR"}
                for species in target_species
            ),
            force=True,
        )
        self.analysis_page.configure_runs(self._database.analysis.list_runs())
        self._update_navigation()

    def _change_scope(self, scope: str) -> None:
        database = self._database
        if database is None:
            return
        project = database.project.get()
        self.project_page.configure_scope(
            project.scope, locked=database.project.scope_locked()
        )
        if project.scope == scope:
            return
        if self._project_task_running():
            self._show_project_busy_message()
            return
        location = analysis_settings(project.analysis_settings_json).get("location")
        if database.species.has_project_species() or (
            isinstance(location, dict) and location.get("mode") != "none"
        ):
            if (
                QMessageBox.question(
                    self,
                    self.tr("Change analysis scope"),
                    self.tr(
                        "Changing scope clears the current species selection and location settings. The recording directory will be kept. Continue?"
                    ),
                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                    QMessageBox.StandardButton.No,
                )
                != QMessageBox.StandardButton.Yes
            ):
                return
        try:
            catalog = self._catalogs.for_scope(scope)
            if not catalog:
                raise ValueError(
                    self.tr("The requested species catalog is unavailable.")
                )
            database.project.set_scope(scope)
        except (ValueError, OSError, sqlite3.DatabaseError) as error:
            QMessageBox.critical(
                self, self.tr("Could not change analysis scope"), str(error)
            )
            return
        self._activate_project(project.name, database=database)

    def _save_recording_scope(self, directory: Path | None, recurse: bool) -> None:
        if self._database is None:
            return
        try:
            self._database.project.set_recording_scope(directory, recurse=recurse)
        except (OSError, ValueError, sqlite3.DatabaseError) as error:
            QMessageBox.critical(
                self, self.tr("Could not update recording directory"), str(error)
            )
        self._load_recording_scope()

    def _save_analysis_settings(self, settings: dict[str, object]) -> None:
        if self._database is None:
            return
        try:
            project = self._database.project.set_analysis_settings(settings)
            self.cache_panel.configure(
                project.resolved_recording_directory(self._database.path),
                project.recurse,
                self.analysis_page.cache_settings(),
            )
        except (TypeError, ValueError, sqlite3.DatabaseError) as error:
            QMessageBox.critical(
                self, self.tr("Could not update analysis settings"), str(error)
            )

    def _start_analysis(self) -> None:
        if self._database is None or self._analysis_thread is not None:
            self.analysis_page.analysis_failed()
            return
        project = self._database.project.get()
        recording_directory = project.resolved_recording_directory(self._database.path)
        species = self._database.species.list_project_species()
        if recording_directory is None or not species:
            self.analysis_page.analysis_failed()
            return

        runner = AnalysisRunner(
            self._database.path,
            recording_directory,
            project.recurse,
            species,
            self.analysis_page.current_settings(),
            self._application_paths.data_root,
            pause_callback=self._temperature_panel.pause_requested,
        )
        self._launch_analysis_runner(runner)

    def _resume_analysis(self, run_id: int) -> None:
        if self._database is None or self._analysis_thread is not None:
            self.analysis_page.analysis_failed()
            return
        project = self._database.project.get()
        recording_directory = project.resolved_recording_directory(self._database.path)
        if recording_directory is None:
            self.analysis_page.analysis_failed()
            return
        runner = AnalysisRunner(
            self._database.path,
            recording_directory,
            project.recurse,
            (),  # The worker loads the saved target species on resume.
            self.analysis_page.current_settings(),
            self._application_paths.data_root,
            resume_run_id=run_id,
            pause_callback=self._temperature_panel.pause_requested,
        )
        self._launch_analysis_runner(runner)

    def _launch_analysis_runner(self, runner: AnalysisRunner) -> None:
        self.cache_panel.set_running(True)
        self._temperature_panel.begin_analysis()
        thread = QThread(self)
        runner.moveToThread(thread)
        thread.started.connect(runner.run)
        runner.progress_changed.connect(self.analysis_page.update_progress)
        runner.saving_results.connect(self.analysis_page.analysis_saving_results)
        runner.completed.connect(self._analysis_completed)
        runner.cancelled.connect(self._analysis_cancelled)
        runner.failed.connect(self._analysis_failed)
        runner.completed.connect(thread.quit)
        runner.cancelled.connect(thread.quit)
        runner.failed.connect(thread.quit)
        thread.finished.connect(runner.deleteLater)
        thread.finished.connect(self._analysis_thread_finished)
        self._analysis_thread = thread
        self._analysis_runner = runner
        self.project_page.analysis_scope.setEnabled(False)
        thread.start()

    def _analysis_completed(self, run_id: int, detection_count: int) -> None:
        self.analysis_page.analysis_loading_results()
        QApplication.processEvents()
        self._update_navigation()
        self._load_results(selected_run_id=run_id)
        self.analysis_page.analysis_completed(detection_count)
        self._load_recording_scope()

    def _start_import(self, output_directory: Path) -> None:
        if self._database is None or self._analysis_thread is not None:
            self.analysis_page.analysis_failed()
            return
        project = self._database.project.get()
        recording_directory = project.resolved_recording_directory(self._database.path)
        if recording_directory is None:
            self.analysis_page.analysis_failed()
            return

        thread = QThread(self)
        runner = HawkEarsImportRunner(
            self._database.path,
            recording_directory,
            project.recurse,
            self._class_catalog,
            self.analysis_page.current_settings(),
            output_directory,
        )
        runner.moveToThread(thread)
        thread.started.connect(runner.run)
        runner.completed.connect(self._import_completed)
        runner.failed.connect(self._import_failed)
        runner.completed.connect(thread.quit)
        runner.failed.connect(thread.quit)
        thread.finished.connect(runner.deleteLater)
        thread.finished.connect(self._analysis_thread_finished)
        self._analysis_thread = thread
        self._analysis_runner = runner
        self.project_page.analysis_scope.setEnabled(False)
        thread.start()

    def _import_completed(
        self, run_id: int, detection_count: int, format_name: str, file_count: int
    ) -> None:
        self.analysis_page.import_completed(detection_count, format_name, file_count)
        self._update_navigation()
        self._load_results(selected_run_id=run_id)

    def _import_failed(self, message: str) -> None:
        self.analysis_page.analysis_failed()
        QMessageBox.critical(self, self.tr("Import failed"), message)

    def _cancel_analysis(self) -> None:
        if self._analysis_runner is not None:
            self._analysis_runner.cancel()

    def _analysis_cancelled(self, run_id: int, detection_count: int) -> None:
        self.analysis_page.analysis_loading_results()
        QApplication.processEvents()
        self._update_navigation()
        self._load_results(selected_run_id=run_id)
        self.analysis_page.analysis_cancelled(detection_count)
        self._load_recording_scope()

    def _analysis_failed(self, message: str, details: str) -> None:
        self.analysis_page.analysis_failed()
        self._update_navigation()
        self._load_results()
        self._load_recording_scope()
        dialog = QMessageBox(self)
        dialog.setIcon(QMessageBox.Icon.Critical)
        dialog.setWindowTitle(self.tr("Analysis failed"))
        dialog.setText(message)
        dialog.setInformativeText(
            self.tr(
                "Technical details are available below and have been written "
                "to the HawkEars log."
            )
        )
        dialog.setDetailedText(details)
        dialog.setStandardButtons(QMessageBox.StandardButton.Ok)
        dialog.exec()

    def _analysis_thread_finished(self) -> None:
        if self._analysis_thread is not None:
            self._analysis_thread.deleteLater()
        self._analysis_thread = None
        self._analysis_runner = None
        self.cache_panel.set_running(False)
        self._temperature_panel.end_analysis()
        if self._database is not None:
            self.project_page.configure_scope(
                self._database.project.get().scope, locked=self._database.project.scope_locked()
            )

    def _remove_unsupported(self, unsupported: tuple[Species, ...]) -> None:
        if self._database is None or self.analysis_page.is_running:
            return
        try:
            ids = {item.id for item in unsupported}
            selected = self._database.species.list_project_species()
            remaining = [item.id for item in selected if item.id not in ids]
            if remaining:
                self._database.species.set_project_species(remaining)
        except sqlite3.DatabaseError as error:
            QMessageBox.critical(
                self, self.tr("Could not update target species"), str(error)
            )
        self._load_recording_scope()

    def _edit_species(self) -> None:
        if self._database is None:
            return
        if not self._class_catalog:
            QMessageBox.critical(
                self,
                self.tr("HawkEars setup required"),
                self.tr(
                    "Root directory is not configured for HawkEars. "
                    "Run 'hawkears init' to set it up."
                ),
            )
            return
        selected_keys = {
            species.canonical_key
            for species in self._database.species.list_project_species()
            if species.canonical_key is not None
        }
        modes = self.analysis_page.model_mode
        dialog = SpeciesDialog(
            self._class_catalog,
            selected_keys,
            self,
            data_root=self._application_paths.data_root,
            settings=self.analysis_page.current_settings(),
            modes=[
                (modes.itemText(i), modes.itemData(i)) for i in range(modes.count())
            ],
            openvino=self.analysis_page._uses_cpu_openvino,
        )
        try:
            if dialog.exec():
                self._database.species.set_project_species_from_catalog(
                    dialog.selected_definitions()
                )
                self._load_recording_scope()
        except (ValueError, sqlite3.DatabaseError) as error:
            QMessageBox.critical(
                self, self.tr("Could not update target species"), str(error)
            )
        finally:
            dialog.deleteLater()

    def _close_project(self) -> None:
        if self._analysis_thread is not None or self._export_thread is not None:
            self._show_project_busy_message()
            return
        if not self._project_open:
            return
        self._clear_review()
        self._project_open = False
        self.close_project_action.setEnabled(False)
        self._database = None
        self.cache_panel.configure(None)
        self.analysis_page.clear_checks()
        self.setWindowTitle("HawkEars")
        self.project_chip.setText(self.tr("NO PROJECT\nCreate or open…"))
        self.project_page.configure_recording_scope(
            None,
            recurse=False,
            browse_root=self._project_directory(),
            editable=False,
        )
        self.project_page.configure_species_summary([], selection_enabled=False)
        self.analysis_page.reset_run_status()
        self.analysis_page.configure_runs([])
        self.results_page.configure_runs([])
        self.results_page.configure_queues([])
        self._reset_results_page()
        self.reports_page.configure_runs([])
        self.reports_page.set_summary(ReportSummary(0, 0, 0, 0, 0, 0, 0, ()))
        self.reports_page.set_processing_summary([])
        self.reports_page.set_queue_summaries([])
        self._refresh_welcome_recent_projects()
        for button in self.nav_buttons:
            button.setEnabled(False)
            button.setChecked(False)
        self.pages.setCurrentIndex(0)

    def _show_project_busy_message(self) -> None:
        if self._analysis_thread is not None:
            title = self.tr("Analysis is running")
        elif self._run_delete_thread is not None:
            title = self.tr("Analysis run deletion is in progress")
        else:
            title = self.tr("Export is running")
        QMessageBox.information(
            self,
            title,
            self.tr("Wait for the current task to finish before changing projects."),
        )

    def _project_task_running(self) -> bool:
        return any(
            task is not None
            for task in (
                self._analysis_thread,
                self._export_thread,
                self._run_delete_thread,
            )
        )

    def _review_results_selection(self) -> None:
        if self._results_dirty or not self.results_page.table.viewport().isEnabled():
            self._show_page(3)
            return
        detection_id = self.results_page.selected_or_first_visible_detection_id()
        if detection_id is None:
            self._clear_review()
            self._show_page(4)
            return
        self._start_review(detection_id)

    def _show_page(self, index: int) -> None:
        if index == 2 and not self.analysis_page.is_running:
            self.cache_panel.refresh()
        if index == 5:
            self._load_reports()
        if index != 4:
            if self._review_task is not None:
                self._clear_review()
            self.review_page._stop_playback()
        if index == 3:
            focus_id = (
                self._review_position.detection_id
                if self.pages.currentIndex() == 4 and self._review_position is not None
                else None
            )
            if self._results_dirty or focus_id is not None:
                self._refresh_results_page(focus_id)
        self.pages.setCurrentIndex(index)
        if index > 0:
            self.nav_buttons[index - 1].setChecked(True)

    def _load_results(
        self,
        selected_run_id: int | None = None,
        selected_queue_id: int | None = None,
    ) -> None:
        if self._database is None:
            self.results_page.configure_runs([])
            self.results_page.configure_queues([])
            self._reset_results_page()
            return
        runs = self._database.analysis.list_runs()
        self.results_page.configure_runs(runs)
        self.analysis_page.configure_runs(runs, selected_run_id)
        queues = self._database.review_queues.list_queues()
        self.results_page.configure_queues(queues)
        if selected_run_id is not None:
            index = self.results_page.run.findData(selected_run_id)
            if index >= 0:
                self.results_page.run.setCurrentIndex(index)
            if selected_queue_id is None:
                self.results_page.select_queue(None)
        if selected_queue_id is not None:
            self.results_page.select_queue(selected_queue_id)
        queue_id = self.results_page.current_queue_id()
        if queue_id is not None:
            self._load_queue_results(queue_id, queues=queues)
        else:
            self._load_detection_results(self.results_page.current_run_id())

    def _results_run_changed(self, run_id: object = None) -> None:
        self.results_page.queue.blockSignals(True)
        self.results_page.select_queue(None)
        self.results_page.queue.blockSignals(False)
        self._load_detection_results(run_id)

    def _rename_analysis_run(self, run_id: int) -> None:
        if self._database is None:
            return
        run = next(
            (item for item in self._database.analysis.list_runs() if item.id == run_id),
            None,
        )
        if run is None:
            return
        dialog = RenameAnalysisRunDialog(run_id, run.name, self)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        self._database.analysis.rename_run(run_id, dialog.run_name())
        self._load_results(selected_run_id=run_id)
        self.reports_page.configure_runs(self._database.analysis.list_runs())

    def _view_analysis_results(self, run_id: int) -> None:
        self._load_results(selected_run_id=run_id)
        self._show_page(3)

    def _manage_analysis_runs(self, selected_run_id: int | None = None) -> None:
        if self._database is None:
            return
        dialog = AnalysisRunsDialog(self._database.analysis.list_runs(), self)
        if selected_run_id is not None:
            dialog.run.setCurrentIndex(dialog.run.findData(selected_run_id))

        def rename(run_id: int) -> None:
            run = next(
                (
                    item
                    for item in self._database.analysis.list_runs()
                    if item.id == run_id
                ),
                None,
            )
            if run is None:
                return
            rename_dialog = RenameAnalysisRunDialog(run_id, run.name, dialog)
            if rename_dialog.exec() != QDialog.DialogCode.Accepted:
                return
            try:
                self._database.analysis.rename_run(run_id, rename_dialog.run_name())
            except (ValueError, sqlite3.DatabaseError) as error:
                QMessageBox.critical(
                    self, self.tr("Could not rename analysis run"), str(error)
                )
                return
            runs = self._database.analysis.list_runs()
            dialog.configure_runs(runs, run_id)
            self._load_results(selected_run_id=run_id)
            self.reports_page.configure_runs(runs)

        def delete(run_id: int) -> None:
            run = next(
                (
                    item
                    for item in self._database.analysis.list_runs()
                    if item.id == run_id
                ),
                None,
            )
            if run is None:
                return
            run_name = run.name or self.tr("Run %1").replace("%1", str(run.id))
            confirmation = QMessageBox(dialog)
            confirmation.setIcon(QMessageBox.Icon.Warning)
            confirmation.setWindowTitle(self.tr("Delete analysis run?"))
            confirmation.setText(
                self.tr(
                    "Permanently delete “%1”?\n\nIts detections, revisions, reviews, "
                    "and review queues will also be deleted. This cannot be undone."
                ).replace("%1", run_name)
            )
            delete_button = confirmation.addButton(
                self.tr("Delete run"), QMessageBox.ButtonRole.DestructiveRole
            )
            cancel_button = confirmation.addButton(QMessageBox.StandardButton.Cancel)
            confirmation.setDefaultButton(cancel_button)
            confirmation.exec()
            if confirmation.clickedButton() is not delete_button:
                return
            self._start_analysis_run_delete(run_id, run_name, dialog)

        dialog.rename_requested.connect(rename)
        dialog.delete_requested.connect(delete)
        self._run_management_dialog = dialog
        dialog.exec()
        if self._run_delete_thread is None:
            self._run_management_dialog = None

    def _start_analysis_run_delete(
        self, run_id: int, run_name: str, dialog: AnalysisRunsDialog
    ) -> None:
        if self._database is None or self._run_delete_thread is not None:
            return
        progress = QProgressDialog(dialog)
        progress.setWindowTitle(self.tr("Deleting analysis run"))
        progress.setLabelText(
            self.tr("Deleting “%1” and its associated results…").replace("%1", run_name)
        )
        progress.setCancelButton(None)
        progress.setRange(0, 0)
        progress.setMinimumDuration(0)
        progress.setWindowModality(Qt.WindowModality.WindowModal)
        progress.setAutoClose(False)
        progress.show()
        QApplication.processEvents()

        thread = QThread(self)
        runner = AnalysisRunDeleteRunner(self._database.path, run_id)
        runner.moveToThread(thread)
        thread.started.connect(runner.run)
        runner.completed.connect(self._analysis_run_delete_completed)
        runner.failed.connect(self._analysis_run_delete_failed)
        runner.completed.connect(thread.quit)
        runner.failed.connect(thread.quit)
        thread.finished.connect(runner.deleteLater)
        thread.finished.connect(self._run_delete_finished)
        self._run_delete_thread = thread
        self._run_delete_runner = runner
        self._run_delete_progress = progress
        thread.start()

    @Slot(int)
    def _analysis_run_delete_completed(self, _run_id: int) -> None:
        if self._run_delete_progress is not None:
            self._run_delete_progress.close()
        if self._database is None:
            return
        runs = self._database.analysis.list_runs()
        if self._run_management_dialog is not None:
            self._run_management_dialog.configure_runs(runs)
        self._clear_review()
        self._load_results()
        self.reports_page.configure_runs(runs)
        self.analysis_page.configure_runs(runs)
        self._update_navigation()

    @Slot(str)
    def _analysis_run_delete_failed(self, message: str) -> None:
        if self._run_delete_progress is not None:
            self._run_delete_progress.close()
        QMessageBox.critical(self, self.tr("Could not delete analysis run"), message)

    def _run_delete_finished(self) -> None:
        if self._run_delete_thread is not None:
            self._run_delete_thread.deleteLater()
        self._run_delete_thread = None
        self._run_delete_runner = None
        self._run_delete_progress = None
        if (
            self._run_management_dialog is not None
            and not self._run_management_dialog.isVisible()
        ):
            self._run_management_dialog = None

    def _results_queue_changed(self, queue_id: object = None) -> None:
        logger.info("Review queue selection changed: queue_id=%s", queue_id)
        if queue_id is not None:
            self.results_page.review.blockSignals(True)
            self.results_page.select_unreviewed()
            self.results_page.review.blockSignals(False)
        self._load_queue_results(queue_id)

    def _results_review_order_changed(self, queue_id: int, review_order: str) -> None:
        if self._database is None:
            return
        try:
            self._database.review_queues.set_review_order(queue_id, review_order)
        except (LookupError, ValueError, sqlite3.DatabaseError) as error:
            QMessageBox.critical(
                self, self.tr("Could not change review order"), str(error)
            )
            self.results_page.configure_queues(
                self._database.review_queues.list_queues()
            )
            return
        self._load_queue_results(queue_id)

    def _results_confirmation_changed(self, queue_id: int, enabled: bool) -> None:
        if self._database is None:
            return
        try:
            self._database.review_queues.set_confirmation_enabled(queue_id, enabled)
        except (LookupError, ValueError, sqlite3.DatabaseError) as error:
            QMessageBox.critical(
                self, self.tr("Could not change confirmation behavior"), str(error)
            )
        self._load_queue_results(queue_id)

    def _load_detection_results(self, _run_id: object = None) -> None:
        self._clear_review()
        self._request_results_page()

    def _reset_results_page(self) -> None:
        self._results_loader.reset_pages()
        self._results_filter_timer.stop()
        if self._page_task is not None:
            self._page_task.cancel.set()
            self._page_task = None
        if self._queue_species_task is not None:
            self._queue_species_task.cancel.set()
            self._queue_species_task = None
            self.results_page.create_queue_button.setEnabled(True)
        self._result_page = None
        self._results_dirty = False
        self.results_page.show_results(None)

    def _results_filters_changed(self) -> None:
        self._clear_review()
        if self._page_task is not None:
            self._page_task.cancel.set()
        self._result_page = None
        if self._database is not None:
            self.results_page.set_loading()
            self._results_filter_timer.start()

    def _change_results_page(self, direction: int) -> None:
        page = self._result_page
        if page is None:
            return
        self._request_results_page(
            offset=max(0, page.offset + direction * RESULTS_PAGE_SIZE),
        )

    def _request_results_page(
        self,
        *,
        offset: int = 0,
        focus_id: int | None = None,
    ) -> None:
        self._results_filter_timer.stop()
        if self._database is None:
            self._reset_results_page()
            return
        if self._page_task is not None:
            self._page_task.cancel.set()
        if self._queue_species_task is not None:
            self._queue_species_task.cancel.set()
            self._queue_species_task = None
            self.results_page.create_queue_button.setEnabled(True)
        path = self._database.path
        query = self.results_page.result_query()
        self._results_dirty = False
        selected_id = focus_id
        if selected_id is None:
            selected_id = self.results_page.selected_or_first_visible_detection_id()
        self.results_page.set_loading()
        self._page_task = self._results_loader.submit_page(
            path, query, RESULTS_PAGE_SIZE, offset, focus_id,
            lambda page: self._results_page_ready(page, selected_id),
            self._results_page_failed,
        )

    def _results_page_ready(self, page: ResultPage, selected_id: int | None) -> None:
        self._page_task = None
        self._result_page = page
        self.results_page.show_results(page, selected_id)

    def _results_page_failed(self, message: str) -> None:
        self._page_task = None
        self._result_page = None
        self.results_page.show_results(None)
        self.results_page.count.setText(
            self.tr("Could not load detections: %1").replace("%1", message)
        )

    def _refresh_results_page(self, focus_id: int | None = None) -> None:
        assert self._database is not None
        self.results_page.configure_queues(self._database.review_queues.list_queues())
        offset = self._result_page.offset if self._result_page else 0
        self._request_results_page(offset=offset, focus_id=focus_id)

    def _load_queue_results(
        self,
        queue_id: object = None,
        *,
        queues: list[ReviewQueueSummary] | None = None,
    ) -> None:
        if self._database is None or queue_id is None:
            self._load_detection_results(self.results_page.current_run_id())
            return
        selected_queue_id = int(queue_id)
        queues = queues or self._database.review_queues.list_queues()
        self.results_page.configure_queues(queues)
        self.results_page.select_queue(selected_queue_id)
        queue = next(
            (item for item in queues if item.id == selected_queue_id),
            None,
        )
        if queue is None:
            self._reset_results_page()
            return
        run_index = self.results_page.run.findData(queue.analysis_run_id)
        if run_index >= 0:
            self.results_page.run.blockSignals(True)
            self.results_page.run.setCurrentIndex(run_index)
            self.results_page.run.blockSignals(False)
            self.results_page.clear_reviews_button.setEnabled(True)
        self._clear_review()
        self._request_results_page()

    def _create_review_queue(self) -> None:
        if self._database is None:
            return
        run_id = self.results_page.current_run_id()
        if run_id is None:
            QMessageBox.information(
                self,
                self.tr("Select an analysis run"),
                self.tr("Select one analysis run before creating a review queue."),
            )
            return
        if self._queue_species_task is not None:
            return
        mode = ReviewQueueModeDialog(self)
        if not mode.exec():
            return
        multiple = mode.multiple_species.isChecked()
        path = self._database.path
        self.results_page.create_queue_button.setEnabled(False)
        self._queue_species_task = self._results_loader.submit(
            lambda _, cancel: queue_metadata(path, run_id, cancel),
            lambda metadata: self._show_create_review_queue(
                run_id, metadata, multiple=multiple
            ),
            self._create_review_queue_failed,
        )

    def _create_review_queue_failed(self, message: str) -> None:
        self._queue_species_task = None
        self.results_page.create_queue_button.setEnabled(True)
        QMessageBox.critical(self, self.tr("Could not load detected species"), message)

    def _show_create_review_queue(
        self, run_id: int, metadata: dict[int, set[str]], *, multiple: bool
    ) -> None:
        self._queue_species_task = None
        self.results_page.create_queue_button.setEnabled(True)
        if self._database is None or self.results_page.current_run_id() != run_id:
            return
        species = [
            item for item in self._database.species.list() if item.id in metadata
        ]
        if not species:
            QMessageBox.information(
                self,
                self.tr("No detections"),
                self.tr("This analysis run has no scored detections to queue."),
            )
            return
        if multiple:
            picker = ReviewQueueSpeciesDialog(species, self)
            if not picker.exec():
                return
            species = picker.selected_species()
        settings = self._database.analysis.settings(run_id)
        minimum_score = (
            float(settings.get("min_score", 0.6)) if isinstance(settings, dict) else 0.6
        )
        dialog = ReviewQueueDialog(
            self.results_page.run.currentText(),
            species,
            minimum_score=minimum_score,
            metadata=metadata,
            multiple=multiple,
            parent=self,
        )
        while dialog.exec():
            if not multiple or dialog.confirm_batch():
                break
        else:
            return

        repository = self._database.review_queues
        values = dialog.values()

        def create(name: str, species_id: int) -> int:
            return repository.create(name, run_id, species_id, **values)

        targets = dialog.queue_targets()
        if multiple:
            queue_id = self._create_review_queue_batch(targets, create)
            if queue_id is None:
                return
        else:
            try:
                queue_id = create(*targets[0])
            except (ValueError, sqlite3.DatabaseError) as error:
                QMessageBox.critical(
                    self, self.tr("Could not create review queue"), str(error)
                )
                return
        self.results_page.reset_filters()
        self._load_results(selected_run_id=run_id, selected_queue_id=queue_id)

    def _create_review_queue_batch(
        self,
        targets: list[tuple[str, int]],
        create: Callable[[str, int], int],
    ) -> int | None:
        created: dict[tuple[str, int], int] = {}
        total = len(targets)
        while targets:
            failures: list[tuple[tuple[str, int], str]] = []
            pending = iter(targets)
            progress = ReviewQueueBatchProgress(len(targets), self)

            def next_queue() -> None:
                target = next(pending, None)
                if target is None:
                    progress.accept()
                    return
                name, _ = target
                progress.species_label.setText(name)

                def completed(queue_id: int) -> None:
                    created[target] = queue_id
                    advance()

                def failed(message: str) -> None:
                    failures.append((target, message))
                    advance()

                self._results_loader.submit(
                    lambda _, cancel: create(*target), completed, failed
                )

            def advance() -> None:
                progress.progress.setValue(progress.progress.value() + 1)
                next_queue()

            QTimer.singleShot(0, next_queue)
            progress.exec()

            summary = QDialog(self)
            summary.setWindowTitle(self.tr("Review queue results"))
            summary.resize(520, 400)
            layout = QVBoxLayout(summary)
            layout.addWidget(
                QLabel(
                    self.tr("Created %1 of %2 queues.")
                    .replace("%1", str(len(created)))
                    .replace("%2", str(total))
                )
            )
            results = QListWidget()
            results.setAccessibleName(self.tr("Queue creation results"))
            for name, _ in created:
                results.addItem(self.tr("Created: %1").replace("%1", name))
            for (name, _), message in failures:
                results.addItem(
                    self.tr("Failed: %1 (%2)")
                    .replace("%1", name)
                    .replace("%2", message)
                )
            results.setWordWrap(True)
            layout.addWidget(results)
            buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
            buttons.rejected.connect(summary.reject)
            if failures:
                retry = buttons.addButton(
                    self.tr("Retry failed"), QDialogButtonBox.ButtonRole.AcceptRole
                )
                retry.clicked.connect(summary.accept)
            layout.addWidget(buttons)
            if not summary.exec():
                break
            targets = [target for target, _ in failures]
        return next(iter(created.values()), None)

    def _clear_run_reviews(self) -> None:
        database = self._database
        run_id = self.results_page.current_run_id()
        if database is None or run_id is None:
            return
        if self._project_task_running():
            self._show_project_busy_message()
            return

        confirmation = QMessageBox(self)
        confirmation.setIcon(QMessageBox.Icon.Warning)
        confirmation.setWindowTitle(self.tr("Clear reviews"))
        confirmation.setText(self.tr("Are you sure?"))
        confirmation.setInformativeText(
            self.tr(
                "Clear all review decisions and review notes for this analysis run? "
                "This affects every review queue in the run."
            )
        )
        clear_button = confirmation.addButton(
            self.tr("Clear reviews"), QMessageBox.ButtonRole.DestructiveRole
        )
        cancel_button = confirmation.addButton(QMessageBox.StandardButton.Cancel)
        confirmation.setDefaultButton(cancel_button)
        confirmation.exec()
        if confirmation.clickedButton() is not clear_button:
            return

        progress = QProgressDialog(self)
        progress.setWindowTitle(self.tr("Clear reviews"))
        progress.setLabelText(self.tr("Clearing reviews…"))
        progress.setCancelButton(None)
        progress.setRange(0, 0)
        progress.setWindowModality(Qt.WindowModality.WindowModal)
        progress.setWindowFlag(Qt.WindowType.WindowCloseButtonHint, False)
        progress.show()

        def completed(_result: object) -> None:
            progress.deleteLater()
            self._clear_review()
            self.results_page.review.blockSignals(True)
            self.results_page.select_unreviewed()
            self.results_page.review.blockSignals(False)
            self.results_page.configure_queues(database.review_queues.list_queues())
            self._request_results_page()

        def failed(message: str) -> None:
            progress.hide()
            progress.deleteLater()
            QMessageBox.critical(self, self.tr("Could not clear reviews"), message)

        self._results_loader.submit(
            lambda _, _cancel: database.detections.clear_run_reviews(run_id),
            completed,
            failed,
        )

    def _delete_review_queue(self, queue_id: int) -> None:
        """Confirm and delete a queue while preserving detections and reviews."""
        if self._database is None:
            return
        queue_name = self.results_page.current_queue_name()
        confirmation = QMessageBox(self)
        confirmation.setIcon(QMessageBox.Icon.Warning)
        confirmation.setWindowTitle(self.tr("Delete review queue?"))
        confirmation.setText(
            self.tr(
                "Delete the review queue “%1”?\n\nIts saved membership will be "
                "removed. Detections and completed reviews will be preserved."
            ).replace("%1", queue_name)
        )
        delete_button = confirmation.addButton(
            self.tr("Delete queue"), QMessageBox.ButtonRole.DestructiveRole
        )
        cancel_button = confirmation.addButton(QMessageBox.StandardButton.Cancel)
        confirmation.setDefaultButton(cancel_button)
        confirmation.exec()
        if confirmation.clickedButton() is not delete_button:
            return
        try:
            self._database.review_queues.delete(queue_id)
        except (LookupError, sqlite3.DatabaseError) as error:
            QMessageBox.critical(
                self, self.tr("Could not delete review queue"), str(error)
            )
            return
        self._clear_review()
        self._load_results(
            selected_run_id=self.results_page.current_run_id(),
            selected_queue_id=None,
        )

    def _load_reports(self) -> None:
        if self._database is None:
            self.reports_page.configure_runs([])
            self.reports_page.set_summary(ReportSummary(0, 0, 0, 0, 0, 0, 0, ()))
            self.reports_page.set_processing_summary([])
            self.reports_page.set_queue_summaries([])
            self.reports_page.set_validated_report(
                ValidatedReport(
                    self.reports_page.current_validated_report_type(), (), ()
                )
            )
            return
        self.reports_page.configure_runs(self._database.analysis.list_runs())
        self.reports_page.set_export_directory(self._database.path.parent)
        self._load_report_summary(self.reports_page.current_run_id())

    def _load_report_summary(self, run_id: object = None) -> None:
        if self._database is None:
            self.reports_page.set_summary(ReportSummary(0, 0, 0, 0, 0, 0, 0, ()))
            self.reports_page.set_processing_summary([])
            return
        selected_run_id = int(run_id) if run_id is not None else None
        self.reports_page.set_queue_summaries(self._report_queues(selected_run_id))
        self.reports_page.set_summary(
            self._database.detections.report_summary(selected_run_id)
        )
        self.reports_page.set_processing_summary(
            self._database.analysis.species_processing_summary(selected_run_id)
            if selected_run_id is not None
            else []
        )
        self._load_validated_report(self.reports_page.current_validated_report_type())

    def _load_validated_report(self, report_type: str) -> None:
        if self._database is None:
            self.reports_page.set_validated_report(ValidatedReport(report_type, (), ()))
            return
        self.reports_page.set_validated_report(
            self._database.detections.validated_report(
                report_type, self.reports_page.current_run_id()
            )
        )

    def _report_queues(self, run_id: int | None) -> list[ReviewQueueSummary]:
        assert self._database is not None
        return [
            queue
            for queue in self._database.review_queues.list_queues()
            if run_id is None or queue.analysis_run_id == run_id
        ]

    def _export_reviewed_detections(self) -> None:
        if self._database is None:
            return
        run_id = self.reports_page.current_run_id()
        repository = self._database.detections

        def preview(values):
            return repository.export_counts(run_id=run_id, **values)

        queues = self._report_queues(run_id)
        dialog = ReviewExportDialog(
            self.reports_page.current_run_label(),
            self._database.species.list(),
            queues,
            parent=self,
            preview_counter=preview,
        )
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        values = dialog.values()
        path, _ = QFileDialog.getSaveFileName(
            self,
            self.tr("Export detections"),
            str(self._database.path.parent / "hawkears-detections.csv"),
            self.tr("CSV files (*.csv)"),
        )
        if not path:
            return
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        QApplication.processEvents()
        try:
            export = self._database.detections.detection_export(
                run_id=run_id,
                outcome=str(values["outcome"]),
                species_id=(
                    int(values["species_id"])
                    if values["species_id"] is not None
                    else None
                ),
                queue_id=(
                    int(values["queue_id"]) if values["queue_id"] is not None else None
                ),
            )
            with Path(path).open("w", newline="", encoding="utf-8") as output:
                writer = csv.writer(output)
                writer.writerow(export.columns)
                writer.writerows(export.rows)
        except (OSError, ValueError, sqlite3.DatabaseError) as error:
            QMessageBox.critical(
                self, self.tr("Could not export detections"), str(error)
            )
        finally:
            QApplication.restoreOverrideCursor()

    def _export_audio_labels(self) -> None:
        if self._database is None or self._export_thread is not None:
            return
        run_id = self.reports_page.current_run_id()
        repository = self._database.detections

        def preview(values):
            return repository.export_counts(
                run_id=run_id,
                revision_mode=str(values["revision_mode"]),
                outcome=str(values["outcome"]),
            )

        dialog = LabelExportDialog(
            self.reports_page.current_run_label(),
            analysis_scope=self._database.project.get().scope,
            parent=self,
            preview_counter=preview,
        )
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        output_directory = QFileDialog.getExistingDirectory(
            self,
            self.tr("Choose audio label export folder"),
            str(self._database.path.parent),
        )
        if not output_directory:
            return
        values = dialog.values()
        thread = QThread(self)
        runner = LabelExportRunner(
            self._database.path,
            Path(output_directory),
            output_format=str(values["output_format"]),
            run_id=self.reports_page.current_run_id(),
            revision_mode=str(values["revision_mode"]),
            outcome=str(values["outcome"]),
            data_root=self._application_paths.data_root,
            label_field=str(values["label_field"]),
            overwrite_existing=bool(values["overwrite_existing"]),
        )
        runner.moveToThread(thread)
        thread.started.connect(runner.run)
        runner.completed.connect(self._audio_label_export_completed)
        runner.failed.connect(self._audio_label_export_failed)
        runner.completed.connect(thread.quit)
        runner.failed.connect(thread.quit)
        thread.finished.connect(runner.deleteLater)
        thread.finished.connect(self._export_thread_finished)
        self._export_thread = thread
        self._export_runner = runner
        self.reports_page.set_label_export_busy(True)
        thread.start()

    def _audio_label_export_completed(
        self, detection_count: int, recording_count: int, output_format: str
    ) -> None:
        format_names = {
            "audacity": self.tr("Audacity"),
            "csv": self.tr("HawkEars CSV"),
            "raven": self.tr("Raven"),
        }
        format_name = format_names.get(output_format, output_format)
        QMessageBox.information(
            self,
            self.tr("Audio labels exported"),
            self.tr("Exported %1 in %2 as %3.")
            .replace("%1", detection_count_text(detection_count))
            .replace(
                "%2",
                (
                    self.tr("1 file")
                    if recording_count == 1
                    else self.tr("%n files", None, recording_count)
                ),
            )
            .replace("%3", format_name),
        )

    def _audio_label_export_failed(self, message: str) -> None:
        QMessageBox.critical(self, self.tr("Could not export audio labels"), message)

    def _export_thread_finished(self) -> None:
        if self._export_thread is not None:
            self._export_thread.deleteLater()
        self._export_thread = None
        self._export_runner = None
        self.reports_page.set_label_export_busy(False)

    def _clear_review(self) -> None:
        if self._review_task is not None:
            self._review_task.cancel.set()
        if self._review_task is not None or self._review_position is not None:
            self._results_loader.submit(
                lambda seq, _: seq.close(), lambda _: None, logger.error
            )
        self._review_task = None
        self._review_history.clear()
        self._review_position = None
        self.review_page.setEnabled(True)
        self.review_page.clear_detection()

    def _start_review(self, detection_id: int) -> None:
        if self._database is None:
            return
        self._clear_review()
        path = self._database.path
        query = self.results_page.result_query()
        self.review_page.position.setText(self.tr("Preparing review…"))
        self._show_page(4)
        self._request_review(
            lambda seq, cancel: seq.start(path, query, detection_id, cancel)
        )

    def _request_review(self, operation, *, record_history: bool = True) -> None:
        self.review_page.setEnabled(False)
        self._review_task = self._results_loader.submit(
            operation,
            lambda position: self._review_ready(position, record_history),
            self._review_failed,
        )

    def _review_failed(self, message: str) -> None:
        self._clear_review()
        self._show_page(3)
        QMessageBox.warning(self, self.tr("Could not load review"), message)

    def _review_ready(
        self, position: ReviewPosition | None, record_history: bool
    ) -> None:
        if position is None:
            self._clear_review()
            self._show_page(3)
            return
        self._review_task = None
        self.review_page.setEnabled(True)
        self._review_position = position
        self._open_review(position, record_history=record_history)

    def _open_review(self, position: ReviewPosition, *, record_history: bool) -> None:
        detection_id = position.detection_id
        logger.info("Opening review: detection_id=%d", detection_id)
        if self._database is None:
            return
        try:
            detection = self._database.detections.get_result(detection_id)
        except LookupError:
            QMessageBox.warning(
                self,
                self.tr("Detection unavailable"),
                self.tr("Detection not found."),
            )
            return
        stored_detection = self._database.detections.get(detection_id)
        original_species = self._database.species.get(
            stored_detection.original.species_id
        )
        recording = self._database.recordings.get(stored_detection.recording_id)
        frequency_bounds = (
            (
                stored_detection.current.low_frequency_hz,
                stored_detection.current.high_frequency_hz,
            )
            if stored_detection.current.low_frequency_hz is not None
            and stored_detection.current.high_frequency_hz is not None
            else None
        )
        self.review_page.show_detection(
            detection,
            recording.resolved_path(self._database.path),
            frequency_bounds,
            original_species.common_name,
        )
        if record_history and (
            not self._review_history or self._review_history[-1] != detection_id
        ):
            self._review_history.append(detection_id)
        self.review_page.set_previous_enabled(len(self._review_history) > 1)
        self.review_page.set_navigation_position(
            position.ordinal, position.total, position.next_id is not None
        )
        self._show_page(4)

    def _next_without_saving(self) -> None:
        if self._review_position is None or self._review_task is not None:
            return
        next_id = self._review_position.next_id
        if next_id is None:
            self._clear_review()
            self._show_page(3)
        else:
            detection_id = self._review_position.detection_id
            self._request_review(lambda seq, cancel: seq.advance(detection_id, cancel))

    def _open_previous_review(self) -> None:
        if len(self._review_history) <= 1 or self._review_task is not None:
            return
        self._review_history.pop()
        previous_id = self._review_history[-1]
        self._request_review(
            lambda seq, cancel: seq.position(previous_id, cancel), record_history=False
        )

    def _add_manual_detection(self) -> None:
        selection = self.review_page.spectrogram.selection_bounds()
        if self._database is None or self._review_position is None or selection is None:
            return
        start, end, low, high = selection
        start_ms, end_ms = round(start * 1000), round(end * 1000)
        if not self.review_page.spectrogram.contains_interval(start_ms, end_ms):
            return
        dialog = QDialog(self)
        dialog.setWindowTitle(self.tr("Add manual detection"))
        layout = QVBoxLayout(dialog)
        layout.addWidget(QLabel(self.tr("Choose a species or enter its name or code.")))
        species = QComboBox()
        species.setModel(
            QStringListModel(self.review_page._correction_species_names, species)
        )
        species.setEditable(True)
        species.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
        species.completer().setFilterMode(Qt.MatchFlag.MatchContains)
        species.completer().setCaseSensitivity(Qt.CaseSensitivity.CaseInsensitive)
        species.setCurrentIndex(-1)
        layout.addWidget(species)
        layout.addWidget(
            QLabel(self.tr("This adds a separate annotation to All detections."))
        )
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Save
            | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        layout.addWidget(buttons)
        while dialog.exec():
            definition = self.review_page.species_by_label.resolve(
                species.currentText()
            )
            if definition is None:
                QMessageBox.warning(
                    dialog,
                    self.tr("Select a species"),
                    self.tr(
                        "Choose a unique species name or code from the project catalog."
                    ),
                )
                continue
            try:
                recording_id = self._database.detections.get(
                    self._review_position.detection_id
                ).recording_id
                target = self._database.species.ensure_catalog_species(definition)
                self._database.detections.create_manual(
                    recording_id,
                    target.id,
                    start_ms,
                    end_ms,
                    frequency_bounds=(low, high),
                )
            except (LookupError, ValueError, sqlite3.DatabaseError) as error:
                QMessageBox.critical(
                    self, self.tr("Could not add detection"), str(error)
                )
                break
            self._results_dirty = True
            self.review_page.spectrogram.clear_selection()
            self.review_page.bounds_status.setText(
                self.tr("Added %1 to All detections.").replace(
                    "%1", definition.common_name
                )
            )
            break
        dialog.deleteLater()

    def _apply_detection_bounds(
        self,
        detection_id: int,
        start_ms: int,
        end_ms: int,
        low_frequency_hz: int,
        high_frequency_hz: int,
    ) -> None:
        if (
            self._database is None
            or self._review_position is None
            or self._review_position.detection_id != detection_id
            or not self.review_page.spectrogram.contains_interval(start_ms, end_ms)
        ):
            return
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            updated = self._database.detections.revise(
                detection_id,
                start_ms=start_ms,
                end_ms=end_ms,
                frequency_bounds=(low_frequency_hz, high_frequency_hz),
                notes="Detection bounds adjusted during review.",
            )
            self._results_dirty = True
            recording = self._database.recordings.get(updated.recording_id)
            self.review_page.refresh_media(
                recording.display_name,
                recording.resolved_path(self._database.path),
                start_ms,
                end_ms,
                (low_frequency_hz, high_frequency_hz),
            )
        except (LookupError, ValueError, sqlite3.DatabaseError) as error:
            QMessageBox.critical(
                self, self.tr("Could not apply detection bounds"), str(error)
            )
        finally:
            QApplication.restoreOverrideCursor()

    def _save_review(
        self,
        detection_id: int,
        verdict: ReviewVerdict,
        corrected_species_name: str,
        notes: str,
        advance: bool,
    ) -> None:
        logger.info(
            "Saving review: detection_id=%d verdict=%s corrected_species=%s advance=%s",
            detection_id,
            verdict.value,
            corrected_species_name,
            advance,
        )
        if self._database is None:
            return
        correction_requested = verdict is ReviewVerdict.INCORRECT and bool(
            corrected_species_name
        )
        definition = (
            self.review_page.species_by_label.resolve(corrected_species_name)
            if correction_requested
            else None
        )
        if correction_requested and definition is None:
            QMessageBox.warning(
                self,
                self.tr("Select a species"),
                self.tr(
                    "Choose a unique species name or code from the project catalog."
                ),
            )
            return
        try:
            self._database.save_review(
                detection_id, verdict, correction=definition, notes=notes
            )
        except OriginalSpeciesError:
            QMessageBox.warning(
                self,
                self.tr("Select a different species"),
                self.tr(
                    "An incorrect detection must be reassigned to a species other "
                    "than the original detected species."
                ),
            )
            return
        except (LookupError, ValueError, sqlite3.DatabaseError) as error:
            QMessageBox.critical(self, self.tr("Could not save review"), str(error))
            return

        self._results_dirty = True
        if advance:
            self._request_review(lambda seq, cancel: seq.advance(detection_id, cancel))
        else:
            self._clear_review()
            self._show_page(3)

    def closeEvent(self, event) -> None:  # type: ignore[no-untyped-def]
        if self.analysis_page.is_running:
            QMessageBox.information(
                self,
                self.tr("Analysis is running"),
                self.tr(
                    "Wait for the current analysis to finish before closing HawkEars."
                ),
            )
            event.ignore()
            return
        if self._run_delete_thread is not None:
            QMessageBox.information(
                self,
                self.tr("Analysis run deletion is in progress"),
                self.tr(
                    "Wait for the analysis run to finish deleting before closing "
                    "HawkEars."
                ),
            )
            event.ignore()
            return
        if self._export_thread is not None:
            QMessageBox.information(
                self,
                self.tr("Export is running"),
                self.tr(
                    "Wait for the current export to finish before closing HawkEars."
                ),
            )
            event.ignore()
            return
        self._results_filter_timer.stop()
        self.analysis_page.coverage.shutdown()
        self.analysis_page.resume_coverage.shutdown()
        self._results_loader.shutdown()
        self.review_page.spectrogram.shutdown()
        self.review_page.cleanup_playback_file()
        self.cache_panel.shutdown()
        self._temperature_panel.shutdown()
        event.accept()
