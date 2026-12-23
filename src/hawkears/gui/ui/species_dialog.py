"""Select project targets without allocating a widget for every catalog cell."""

from collections.abc import Sequence
import csv
from pathlib import Path

from PySide6.QtCore import (
    QAbstractTableModel,
    QModelIndex,
    QObject,
    QSortFilterProxyModel,
    Qt,
    QThreadPool,
    Signal,
    Slot,
)
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QTableView,
    QVBoxLayout,
)

from hawkears.gui.database.records import Species, SpeciesDefinition
from hawkears.gui.services.model_coverage import check_models
from hawkears.gui.services.species_selection import (
    identifiers,
    match_species,
    read_species_list,
    species_class,
    supports_songs_only,
)


class SpeciesModel(QAbstractTableModel):
    selection_changed = Signal()

    def __init__(
        self,
        definitions: Sequence[SpeciesDefinition],
        selected_keys: set[str],
        parent=None,
    ):
        super().__init__(parent)
        self.items = sorted(definitions, key=lambda item: item.common_name.casefold())
        self.keys = [item.canonical_key for item in self.items]
        self.selected = selected_keys.intersection(self.keys)
        self.search_text = [
            " ".join(identifiers(item)).casefold() for item in self.items
        ]
        self.code_rows = {
            code.casefold(): row
            for row, item in enumerate(self.items)
            for code in identifiers(item)[2:]
            if code
        }
        self.classes = [species_class(item) for item in self.items]
        self.unsupported: set[str] | None = None
        global_catalog = bool(self.keys and self.keys[0].startswith("birdnet:"))
        self.headers = (
            self.tr("Common name"),
            self.tr("Scientific name"),
            self.tr("Code"),
            (self.tr("BirdNET ID") if global_catalog else self.tr("eBird code")),
            self.tr("Coverage"),
        )
        self.song_support = []
        if not global_catalog:
            self.headers += (self.tr("Songs only"),)
            self.song_support = [supports_songs_only(key) for key in self.keys]
        self.yes, self.no = self.tr("Supported"), self.tr("Unsupported")

    def rowCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else len(self.items)

    def columnCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else len(self.headers)

    def headerData(self, section, orientation, role=Qt.ItemDataRole.DisplayRole):
        if (
            orientation == Qt.Orientation.Horizontal
            and role == Qt.ItemDataRole.DisplayRole
        ):
            return self.headers[section]
        return None

    def flags(self, index):
        flags = super().flags(index)
        if index.isValid() and index.column() == 0:
            flags |= Qt.ItemFlag.ItemIsUserCheckable
        return flags

    def data(self, index, role=Qt.ItemDataRole.DisplayRole):
        if not index.isValid():
            return None
        item = self.items[index.row()]
        key = item.canonical_key
        column = index.column()
        if role == Qt.ItemDataRole.CheckStateRole and column == 0:
            return (
                Qt.CheckState.Checked
                if key in self.selected
                else Qt.CheckState.Unchecked
            )
        if column == 5 and role == Qt.ItemDataRole.TextAlignmentRole:
            return Qt.AlignmentFlag.AlignCenter
        if role not in (Qt.ItemDataRole.DisplayRole, Qt.ItemDataRole.ToolTipRole):
            return None
        if column == 0:
            return item.common_name
        if column == 1:
            return item.scientific_name or ""
        if column == 2:
            return item.species_code or ""
        if column == 3:
            return (
                key.removeprefix("birdnet:")
                if key.startswith("birdnet:")
                else item.ebird_code or ""
            )
        if column == 5:
            supported = self.song_support[index.row()]
            if role == Qt.ItemDataRole.ToolTipRole:
                return (
                    self.tr("Songs only keeps song detections for this species.")
                    if supported
                    else self.tr("Songs only leaves this species unchanged.")
                )
            return self.tr("Yes") if supported else "—"
        if self.unsupported is None:
            return "—"
        return self.no if key in self.unsupported else self.yes

    def setData(self, index, value, role=Qt.ItemDataRole.EditRole):
        if (
            not index.isValid()
            or index.column() != 0
            or role != Qt.ItemDataRole.CheckStateRole
        ):
            return False
        key = self.keys[index.row()]
        if Qt.CheckState(value) == Qt.CheckState.Checked:
            self.selected.add(key)
        else:
            self.selected.discard(key)
        self.dataChanged.emit(index, index, [role])
        self.selection_changed.emit()
        return True

    def select_keys(self, keys: set[str], checked: bool) -> None:
        if checked:
            self.selected.update(keys)
        else:
            self.selected.difference_update(keys)
        if self.items:
            self.dataChanged.emit(
                self.index(0, 0),
                self.index(len(self.items) - 1, 0),
                [Qt.ItemDataRole.CheckStateRole],
            )
        self.selection_changed.emit()

    def set_coverage(self, unsupported: set[str] | None) -> None:
        self.unsupported = unsupported
        if self.items:
            self.dataChanged.emit(self.index(0, 4), self.index(len(self.items) - 1, 4))


class SpeciesFilter(QSortFilterProxyModel):
    def __init__(self, source: SpeciesModel, parent=None):
        super().__init__(parent)
        self.source = source
        self.query = ""
        self.species_class: str | None = None
        self.selected_only = False
        self.coverage = "all"
        self.setDynamicSortFilter(False)
        self.setSourceModel(source)

    def filterAcceptsRow(self, row, parent):
        model = self.source
        key = model.keys[row]
        if self.species_class and model.classes[row] != self.species_class:
            return False
        if self.selected_only and key not in model.selected:
            return False
        if self.coverage != "all" and (
            model.unsupported is None
            or (key in model.unsupported) != (self.coverage == "unsupported")
        ):
            return False
        # A complete identifier must not also match a longer one (eurgol2).
        exact = model.code_rows.get(self.query)
        return (
            row == exact if exact is not None else self.query in model.search_text[row]
        )


class _PreviewSignals(QObject):
    finished = Signal(int, object, str)


class SpeciesDialog(QDialog):
    def __init__(
        self,
        definitions: Sequence[SpeciesDefinition],
        selected_keys: set[str],
        parent=None,
        *,
        data_root: Path | None = None,
        settings: dict[str, object] | None = None,
        modes: Sequence[tuple[str, str]] = (),
        openvino: bool = False,
    ):
        super().__init__(parent)
        self.setWindowTitle(self.tr("Select target species"))
        self.resize(990, 680)
        self._root = data_root
        self._settings = dict(settings or {})
        self._openvino = openvino
        self._generation = 0
        self._signals = _PreviewSignals()
        self._signals.finished.connect(
            self._preview_ready, Qt.ConnectionType.QueuedConnection
        )
        self._cache: dict[str, set[str]] = {}
        self.model = SpeciesModel(definitions, selected_keys, self)
        self.proxy = SpeciesFilter(self.model, self)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(22, 20, 22, 18)
        layout.setSpacing(12)
        title = QHBoxLayout()
        heading = QLabel(self.tr("Target species"))
        heading.setObjectName("pageTitle")
        title.addWidget(heading)
        title.addStretch()
        self.import_button = QPushButton(self.tr("Import species list…"))
        self.import_button.setToolTip(
            self.tr(
                "Import one name or code per line from text, or use a CSV with common_name, "
                "scientific_name, species_code, ebird_code or birdnet_id."
            )
        )
        self.import_button.clicked.connect(self._import_list)
        title.addWidget(self.import_button)
        layout.addLayout(title)

        search_row = QHBoxLayout()
        self.search = QLineEdit()
        self.search.setClearButtonEnabled(True)
        self.search.setPlaceholderText(
            self.tr("Search common or scientific names, codes or BirdNET IDs…")
            if self._settings.get("scope") == "global"
            else self.tr(
                "Search common or scientific names, species codes or eBird codes…"
            )
        )
        search_row.addWidget(self.search, 1)
        group_label = QLabel(self.tr("Group"))
        self.group_filter = QComboBox()
        group_label.setBuddy(self.group_filter)
        self.group_filter.addItem(self.tr("All"), None)
        self.group_filter.addItem(self.tr("Birds only"), "Aves")
        self.group_filter.addItem(self.tr("Amphibians only"), "Amphibia")
        self.group_filter.addItem(self.tr("Mammals only"), "Mammalia")
        self.selected_only = QCheckBox(self.tr("Selected only"))
        search_row.addWidget(group_label)
        search_row.addWidget(self.group_filter)
        search_row.addWidget(self.selected_only)
        layout.addLayout(search_row)

        filters = QHBoxLayout()
        filters.addWidget(QLabel(self.tr("Preview coverage")))
        self.preview_mode = QComboBox()
        self.preview_mode.setToolTip(
            self.tr(
                "Preview species coverage before installation. Set the models for the run on Analyze."
            )
        )
        for label, mode in modes:
            self.preview_mode.addItem(label, mode)
        self.preview_mode.setCurrentIndex(
            max(
                0,
                self.preview_mode.findData(
                    self._settings.get("model_mode", "hawkears")
                ),
            )
        )
        filters.addWidget(self.preview_mode)
        self.coverage_filter = QComboBox()
        for name, value in (
            (self.tr("All species"), "all"),
            (self.tr("Supported"), "supported"),
            (self.tr("Unsupported"), "unsupported"),
        ):
            self.coverage_filter.addItem(name, value)
        filters.addWidget(self.coverage_filter)
        self.preview_status = QLabel()
        self.preview_status.setObjectName("muted")
        self.preview_status.setWordWrap(True)
        filters.addWidget(self.preview_status, 1)
        layout.addLayout(filters)

        self.table = QTableView()
        self.table.setObjectName("speciesTable")
        self.table.setModel(self.proxy)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setAlternatingRowColors(True)
        self.table.setShowGrid(False)
        self.table.verticalHeader().hide()
        header = self.table.horizontalHeader()
        for col in (0, 1):
            header.setSectionResizeMode(col, QHeaderView.ResizeMode.Stretch)
        for col, width in ((2, 120), (3, 120), (4, 122)):
            self.table.setColumnWidth(col, width)
        if self.model.columnCount() > 5:
            header.setSectionResizeMode(5, QHeaderView.ResizeMode.ResizeToContents)
        layout.addWidget(self.table, 1)

        actions = QHBoxLayout()
        self.select_visible = QPushButton(self.tr("Select visible"))
        self.select_supported = QPushButton(self.tr("Select supported"))
        self.select_supported.setToolTip(
            self.tr("Add supported species matching the current filters.")
        )
        self.clear_visible = QPushButton(self.tr("Clear visible"))
        for button in (self.select_visible, self.select_supported, self.clear_visible):
            actions.addWidget(button)
        actions.addStretch()
        self.selection_count = QLabel()
        actions.addWidget(self.selection_count)
        layout.addLayout(actions)
        self.buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Save
            | QDialogButtonBox.StandardButton.Cancel
        )
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        layout.addWidget(self.buttons)
        for button in self.findChildren(QPushButton):
            button.setAutoDefault(False)
        self.search.textChanged.connect(self._filter_rows)
        self.group_filter.currentIndexChanged.connect(self._filter_rows)
        self.selected_only.toggled.connect(self._filter_rows)
        self.coverage_filter.currentIndexChanged.connect(self._filter_rows)
        self.preview_mode.currentIndexChanged.connect(self._preview)
        self.model.selection_changed.connect(self._selection_changed)
        self.select_visible.clicked.connect(lambda: self._bulk(True))
        self.clear_visible.clicked.connect(lambda: self._bulk(False))
        self.select_supported.clicked.connect(lambda: self._bulk(True, supported=True))
        self._preview()
        self.search.setFocus()

    def selected_definitions(self) -> list[SpeciesDefinition]:
        return [
            item
            for item in self.model.items
            if item.canonical_key in self.model.selected
        ]

    def _filter_rows(self) -> None:
        self.proxy.query = self.search.text().strip().casefold()
        self.proxy.species_class = self.group_filter.currentData()
        self.proxy.selected_only = self.selected_only.isChecked()
        self.proxy.coverage = self.coverage_filter.currentData()
        self.proxy.invalidateFilter()
        self._update_count()

    def _selection_changed(self) -> None:
        if self.proxy.selected_only:
            self.proxy.invalidateFilter()
        self._update_count()

    def _bulk(self, checked: bool, *, supported: bool = False) -> None:
        keys = {
            self.model.keys[self.proxy.mapToSource(self.proxy.index(i, 0)).row()]
            for i in range(self.proxy.rowCount())
        }
        if supported:
            if self.model.unsupported is None:
                return
            keys.difference_update(self.model.unsupported)
        self.model.select_keys(keys, checked)

    def _update_count(self) -> None:
        count = len(self.model.selected)
        shown = self.proxy.rowCount()
        text = (
            self.tr("%n visible", None, shown)
            + "  ·  "
            + self.tr("%n selected", None, count)
        )
        if self.model.unsupported:
            excluded = len(self.model.selected & self.model.unsupported)
            if excluded:
                text += "  ·  " + self.tr("%n unsupported", None, excluded)
        self.selection_count.setText(text)
        self.buttons.button(QDialogButtonBox.StandardButton.Save).setEnabled(count > 0)
        self.select_visible.setEnabled(bool(shown))
        self.clear_visible.setEnabled(bool(shown))
        self.select_supported.setEnabled(
            bool(shown)
            and self.model.unsupported is not None
            and self.proxy.coverage != "unsupported"
        )

    def _preview(self) -> None:
        self._generation += 1
        token = self._generation
        mode = self.preview_mode.currentData()
        if mode in self._cache:
            self._preview_ready(token, self._cache[mode], "")
            return
        self.model.set_coverage(None)
        self.coverage_filter.setEnabled(False)
        self.preview_status.setToolTip("")
        self.preview_status.setText(self.tr("Checking coverage…"))
        self._filter_rows()
        if self._root is None or not mode:
            self._preview_ready(token, None, self.tr("No model configured."))
            return
        root, openvino = self._root, self._openvino
        settings = {**self._settings, "model_mode": mode}
        items, signals = self.model.items, self._signals

        missing_message = self.tr("HawkEars checkpoints are missing.")

        def work():
            try:
                targets = [Species(id=i, **vars(item)) for i, item in enumerate(items)]
                result = check_models(
                    root, settings, targets, openvino=openvino, preview=True
                )
                if result.missing:
                    signals.finished.emit(token, None, missing_message)
                    return
                keys = {item.canonical_key for item in result.unsupported}
                signals.finished.emit(token, keys, "")
            except Exception as exc:
                signals.finished.emit(token, None, str(exc))

        QThreadPool.globalInstance().start(work)

    @Slot(int, object, str)
    def _preview_ready(self, token: int, keys: set[str] | None, error: str) -> None:
        if token != self._generation:
            return
        self.model.set_coverage(keys)
        if keys is not None:
            self._cache[self.preview_mode.currentData()] = keys
        else:
            self.coverage_filter.setCurrentIndex(0)
        self.coverage_filter.setEnabled(keys is not None)
        self.preview_status.setText(
            self.tr("Coverage unavailable. See Analyze for setup.")
            if error
            else self.tr("Choose run models on Analyze.")
        )
        self.preview_status.setToolTip(error)
        self._filter_rows()

    def _import_list(self) -> None:
        filename, _ = QFileDialog.getOpenFileName(
            self,
            self.tr("Import species list"),
            "",
            self.tr("Species list files (*.txt *.csv)"),
        )
        if not filename:
            return
        try:
            matched, unknown, ambiguous = match_species(
                self.model.items, read_species_list(Path(filename))
            )
        except (OSError, ValueError, csv.Error) as error:
            QMessageBox.warning(
                self, self.tr("Could not import species list"), str(error)
            )
            return
        if self._confirm_import(len(matched), unknown, ambiguous):
            self.model.select_keys(matched, True)

    def _confirm_import(
        self, count: int, unknown: list[str], ambiguous: list[str]
    ) -> bool:
        preview = QDialog(self)
        preview.setWindowTitle(self.tr("Review species import"))
        layout = QVBoxLayout(preview)
        layout.addWidget(QLabel(self.tr("%n species matched", None, count)))
        if unknown or ambiguous:
            entries = QPlainTextEdit()
            entries.setReadOnly(True)
            if ambiguous:
                entries.appendPlainText(
                    self.tr("Ambiguous names. Use a unique code or scientific name.")
                    + "\n"
                    + "\n".join(ambiguous)
                )
            if unknown:
                entries.appendPlainText(
                    self.tr("Unrecognized entries") + "\n" + "\n".join(unknown)
                )
            layout.addWidget(entries)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Cancel)
        apply_import = buttons.addButton(
            self.tr("Add matched species"), QDialogButtonBox.ButtonRole.AcceptRole
        )
        apply_import.setEnabled(count > 0)
        buttons.button(QDialogButtonBox.StandardButton.Cancel).setDefault(True)
        buttons.accepted.connect(preview.accept)
        buttons.rejected.connect(preview.reject)
        layout.addWidget(buttons)
        return preview.exec() == QDialog.DialogCode.Accepted
