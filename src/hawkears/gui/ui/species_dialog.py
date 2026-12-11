"""Dialog for choosing a project's HawkEars target species."""

# mypy: disable-error-code="union-attr"

import csv
from collections.abc import Sequence
from pathlib import Path

from PySide6.QtCore import QSignalBlocker, Qt
from PySide6.QtWidgets import (
    QAbstractItemView,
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
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
)

from hawkears.gui.database.records import SpeciesDefinition


class SpeciesDialog(QDialog):
    def __init__(
        self,
        definitions: Sequence[SpeciesDefinition],
        selected_keys: set[str],
        parent=None,  # type: ignore[no-untyped-def]
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(self.tr("Select target species"))
        self.resize(760, 620)
        self._definitions = list(definitions)

        layout = QVBoxLayout(self)
        heading = QLabel(self.tr("Target species"))
        heading.setObjectName("pageTitle")
        description = QLabel(
            self.tr("Select the species HawkEars should include in this project.")
        )
        description.setObjectName("pageSubtitle")
        description.setWordWrap(True)
        layout.addWidget(heading)
        layout.addWidget(description)

        self.search = QLineEdit()
        self.search.setPlaceholderText(
            self.tr("Search by common name, scientific name, or code…")
        )
        self.search.textChanged.connect(self._filter_rows)
        layout.addWidget(self.search)

        self.table = QTableWidget(len(self._definitions), 3)
        self.table.setHorizontalHeaderLabels(
            [self.tr("Common name"), self.tr("Scientific name"), self.tr("Code")]
        )
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setAlternatingRowColors(True)
        self.table.horizontalHeader().setSectionResizeMode(
            0, QHeaderView.ResizeMode.Stretch
        )
        self.table.horizontalHeader().setSectionResizeMode(
            1, QHeaderView.ResizeMode.Stretch
        )
        self.table.horizontalHeader().setSectionResizeMode(
            2, QHeaderView.ResizeMode.ResizeToContents
        )
        for row, definition in enumerate(self._definitions):
            common_name = QTableWidgetItem(definition.common_name)
            common_name.setFlags(common_name.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            common_name.setCheckState(
                Qt.CheckState.Checked
                if definition.canonical_key in selected_keys
                else Qt.CheckState.Unchecked
            )
            self.table.setItem(row, 0, common_name)
            self.table.setItem(
                row, 1, QTableWidgetItem(definition.scientific_name or "")
            )
            self.table.setItem(row, 2, QTableWidgetItem(definition.species_code or ""))
        layout.addWidget(self.table, 1)

        selection_row = QHBoxLayout()
        select_visible = QPushButton(self.tr("Select visible"))
        select_visible.clicked.connect(
            lambda: self._check_visible(Qt.CheckState.Checked)
        )
        clear_visible = QPushButton(self.tr("Clear visible"))
        clear_visible.clicked.connect(
            lambda: self._check_visible(Qt.CheckState.Unchecked)
        )
        import_codes = QPushButton(self.tr("Import species codes…"))
        import_codes.setAutoDefault(False)
        import_codes.setToolTip(
            self.tr(
                "Choose a text file with one code per line or a CSV with a species_code column."
            )
        )
        import_codes.clicked.connect(self._import_codes)
        self.selection_count = QLabel()
        self.selection_count.setObjectName("muted")
        selection_row.addWidget(select_visible)
        selection_row.addWidget(clear_visible)
        selection_row.addWidget(import_codes)
        selection_row.addStretch()
        selection_row.addWidget(self.selection_count)
        layout.addLayout(selection_row)

        self.table.itemChanged.connect(self._update_count)
        self.buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Save
            | QDialogButtonBox.StandardButton.Cancel
        )
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        layout.addWidget(self.buttons)
        self._update_count()

    def selected_definitions(self) -> list[SpeciesDefinition]:
        return [
            definition
            for row, definition in enumerate(self._definitions)
            if self.table.item(row, 0).checkState() == Qt.CheckState.Checked
        ]

    def _filter_rows(self, text: str) -> None:
        query = text.strip().casefold()
        for row, definition in enumerate(self._definitions):
            searchable = " ".join(
                (
                    definition.common_name,
                    definition.scientific_name or "",
                    definition.species_code or "",
                )
            ).casefold()
            self.table.setRowHidden(row, bool(query) and query not in searchable)

    def _import_codes(self) -> None:
        filename, _ = QFileDialog.getOpenFileName(
            self,
            self.tr("Import species codes"),
            "",
            self.tr("Species code files (*.txt *.csv)"),
        )
        if not filename:
            return

        path = Path(filename)
        try:
            with path.open(encoding="utf-8-sig", newline="") as source:
                if path.suffix.lower() == ".txt":
                    values = list(source)
                elif path.suffix.lower() == ".csv":
                    reader = csv.DictReader(source, strict=True)
                    if (reader.fieldnames or []).count("species_code") != 1:
                        QMessageBox.warning(
                            self,
                            self.tr("Could not import species codes"),
                            self.tr("The CSV must contain one species_code column."),
                        )
                        return
                    values = [row["species_code"] or "" for row in reader]
                else:
                    QMessageBox.warning(
                        self,
                        self.tr("Could not import species codes"),
                        self.tr("Choose a .txt or .csv file."),
                    )
                    return
        except (OSError, UnicodeError, csv.Error) as error:
            QMessageBox.warning(
                self, self.tr("Could not import species codes"), str(error)
            )
            return

        codes = {}
        for value in values:
            code = value.strip()
            if code:
                codes.setdefault(code.casefold(), code)

        matched_rows = []
        recognized_codes = set()
        for row, definition in enumerate(self._definitions):
            code = (definition.species_code or "").casefold()
            if code in codes:
                matched_rows.append(row)
                recognized_codes.add(code)
        unrecognized = [
            code for key, code in codes.items() if key not in recognized_codes
        ]
        if self._confirm_import(len(matched_rows), unrecognized):
            with QSignalBlocker(self.table):
                for row in matched_rows:
                    self.table.item(row, 0).setCheckState(Qt.CheckState.Checked)
            self._update_count()

    def _confirm_import(self, count: int, unrecognized: list[str]) -> bool:
        preview = QDialog(self)
        preview.setWindowTitle(self.tr("Review species import"))
        layout = QVBoxLayout(preview)
        layout.addWidget(QLabel(self.tr("%n species matched", None, count)))
        if unrecognized:
            layout.addWidget(
                QLabel(self.tr("%n unrecognized code(s)", None, len(unrecognized)))
            )
            codes = QPlainTextEdit()
            codes.setReadOnly(True)
            codes.setPlainText("\n".join(unrecognized))
            layout.addWidget(codes)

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

    def _check_visible(self, state: Qt.CheckState) -> None:
        self.table.blockSignals(True)
        for row in range(self.table.rowCount()):
            if not self.table.isRowHidden(row):
                self.table.item(row, 0).setCheckState(state)
        self.table.blockSignals(False)
        self._update_count()

    def _update_count(self) -> None:
        count = sum(
            self.table.item(row, 0).checkState() == Qt.CheckState.Checked
            for row in range(self.table.rowCount())
        )
        self.selection_count.setText(self.tr("%n selected", None, count))
        self.buttons.button(QDialogButtonBox.StandardButton.Save).setEnabled(count > 0)
