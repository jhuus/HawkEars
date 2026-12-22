"""Dialog for creating a reproducible detection review queue."""

from typing import Any

from PySide6.QtCore import QSignalBlocker, Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QLineEdit,
    QProgressBar,
    QPushButton,
    QRadioButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from hawkears.gui.database.records import ReviewQueueSummary, Species


class ReviewQueueModeDialog(QDialog):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle(self.tr("Create Queue"))
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel(self.tr("How many species do you want to review?")))
        one_species = QRadioButton(self.tr("One species"))
        one_species.setChecked(True)
        layout.addWidget(one_species)
        self.multiple_species = QRadioButton(self.tr("Multiple species"))
        layout.addWidget(self.multiple_species)
        description = QLabel(
            self.tr(
                "Create a separate queue for each selected species using shared settings."
            )
        )
        description.setWordWrap(True)
        layout.addWidget(description)
        layout.addWidget(_continue_buttons(self))


def _continue_buttons(dialog: QDialog) -> QDialogButtonBox:
    buttons = QDialogButtonBox(
        QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
    )
    buttons.button(QDialogButtonBox.StandardButton.Ok).setText(dialog.tr("Continue"))
    buttons.accepted.connect(dialog.accept)
    buttons.rejected.connect(dialog.reject)
    return buttons


class ReviewQueueSpeciesDialog(QDialog):
    def __init__(self, species: list[Species], parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle(self.tr("Select species"))
        self.resize(460, 460)
        self._species = species
        layout = QVBoxLayout(self)
        search = QLineEdit()
        search.setPlaceholderText(self.tr("Search species"))
        search.setAccessibleName(self.tr("Search species"))
        search.textChanged.connect(self._filter)
        layout.addWidget(search)
        self._select_all = QPushButton(self.tr("Select all"))
        self._select_all.clicked.connect(self._select_visible)
        layout.addWidget(self._select_all)
        self._list = QListWidget()
        self._list.setAccessibleName(self.tr("Species"))
        for item in species:
            row = QListWidgetItem(item.common_name, self._list)
            row.setCheckState(Qt.CheckState.Unchecked)
        self._list.itemChanged.connect(self._update_count)
        layout.addWidget(self._list)
        self._count = QLabel()
        layout.addWidget(self._count)
        self._buttons = _continue_buttons(self)
        layout.addWidget(self._buttons)
        self._update_count()

    def selected_species(self) -> list[Species]:
        return [
            item
            for index, item in enumerate(self._species)
            if self._list.item(index).checkState() == Qt.CheckState.Checked
        ]

    def _filter(self, text: str) -> None:
        query = text.strip().casefold()
        matches = 0
        for index, species in enumerate(self._species):
            visible = any(
                query in value.casefold()
                for value in (
                    species.common_name,
                    species.scientific_name or "",
                    species.species_code or "",
                    species.ebird_code or "",
                    (species.canonical_key or "").removeprefix("birdnet:"),
                )
            )
            self._list.item(index).setHidden(not visible)
            matches += visible
        label = (
            self.tr("Select all matching (%1)").replace("%1", str(matches))
            if query
            else self.tr("Select all")
        )
        self._select_all.setText(label)
        self._select_all.setEnabled(matches > 0)

    def _select_visible(self) -> None:
        with QSignalBlocker(self._list):
            for index in range(self._list.count()):
                row = self._list.item(index)
                if not row.isHidden():
                    row.setCheckState(Qt.CheckState.Checked)
        self._update_count()

    def _update_count(self) -> None:
        count = len(self.selected_species())
        self._count.setText(self.tr("%1 selected").replace("%1", str(count)))
        self._buttons.button(QDialogButtonBox.StandardButton.Ok).setEnabled(count > 0)


class ReviewQueueBatchProgress(QDialog):
    def __init__(self, total: int, parent: QWidget) -> None:
        super().__init__(parent)
        self.setWindowTitle(self.tr("Creating review queues"))
        self.setWindowFlag(Qt.WindowType.WindowCloseButtonHint, False)
        layout = QVBoxLayout(self)
        self.species_label = QLabel()
        self.species_label.setTextFormat(Qt.TextFormat.PlainText)
        layout.addWidget(self.species_label)
        self.progress = QProgressBar()
        self.progress.setRange(0, total)
        self.progress.setValue(0)
        layout.addWidget(self.progress)

    def reject(self) -> None:
        # Keep the parent modal until the outstanding write has completed.
        pass


class ReviewQueueDialog(QDialog):
    def __init__(
        self,
        run_label: str,
        species: list[Species],
        *,
        minimum_score: float,
        metadata: dict[int, set[str]] | None = None,
        multiple: bool = False,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._metadata = metadata
        self._multiple = multiple
        self._selected_species = species
        self.setWindowTitle(
            self.tr("Shared queue settings")
            if multiple
            else self.tr("Create review queue")
        )
        self.setMinimumWidth(430)

        layout = QVBoxLayout(self)
        explanation = QLabel(
            self.tr(
                "Select a reproducible subset of detections to review. The queue is "
                "saved with the project and can be resumed later."
            )
        )
        explanation.setWordWrap(True)
        layout.addWidget(explanation)

        form = self._form = QFormLayout()
        form.addRow(self.tr("Analysis run"), QLabel(run_label))
        self.species = QComboBox()
        for item in species:
            self.species.addItem(item.common_name, item.id)
        form.addRow(self.tr("Species"), self.species)

        self.name = QLineEdit()
        self._automatic_name = self._default_name(self.species.currentText())
        self.name.setText(self._automatic_name)
        self.species.currentTextChanged.connect(self._species_changed)
        form.addRow(self.tr("Queue name"), self.name)
        if multiple:
            form.setRowVisible(self.species, False)
            form.setRowVisible(self.name, False)
            explanation.setText(
                self.tr("Set up one review queue per selected species (%1).").replace(
                    "%1", str(len(species))
                )
            )

        self.min_score = QDoubleSpinBox()
        self.min_score.setRange(minimum_score, 1)
        self.min_score.setDecimals(2)
        self.min_score.setSingleStep(0.05)
        self.min_score.setValue(minimum_score)
        form.addRow(self.tr("Minimum score"), self.min_score)

        self.max_per_recording = QSpinBox()
        self.max_per_recording.setRange(1, 1000)
        self.max_per_recording.setValue(10)
        form.addRow(self.tr("Maximum per recording"), self.max_per_recording)

        self.min_spacing = QDoubleSpinBox()
        self.min_spacing.setRange(0, 600)
        self.min_spacing.setDecimals(1)
        self.min_spacing.setSingleStep(1)
        self.min_spacing.setValue(6)
        self.min_spacing.setSuffix(self.tr(" seconds"))
        form.addRow(self.tr("Minimum spacing"), self.min_spacing)

        self.goal = QComboBox()
        self.goal.addItem(self.tr("General review"), "general")
        self.goal.addItem(self.tr("Prioritize likely presence"), "presence")
        self.goal.addItem(self.tr("Coverage and calibration"), "coverage")
        form.addRow(self.tr("Review goal"), self.goal)

        self._strategies = self.strategies()
        self.ordering = QComboBox()
        self._populate_strategies()
        form.addRow(self.tr("Sampling strategy"), self.ordering)

        self.confirmation_enabled = QCheckBox(
            self.tr("Skip remaining detections after confirmation")
        )
        form.addRow(self.tr("Confirmation"), self.confirmation_enabled)
        self.confirmation_scope = QLabel()
        self.confirmation_scope.setObjectName("muted")
        form.addRow("", self.confirmation_scope)

        self.score_band_width = QDoubleSpinBox()
        self.score_band_width.setRange(0.01, 0.5)
        self.score_band_width.setDecimals(2)
        self.score_band_width.setSingleStep(0.05)
        self.score_band_width.setValue(0.1)
        form.addRow(self.tr("Score band width"), self.score_band_width)
        self.score_band_width_label = form.labelForField(self.score_band_width)

        self.max_per_score_band = QSpinBox()
        self.max_per_score_band.setRange(1, 10_000)
        self.max_per_score_band.setValue(20)
        form.addRow(self.tr("Maximum per score band"), self.max_per_score_band)
        self.max_per_score_band_label = form.labelForField(self.max_per_score_band)

        self.max_per_location_date = QSpinBox()
        self.max_per_location_date.setRange(1, 10_000)
        self.max_per_location_date.setValue(10)
        form.addRow(
            self.tr("Maximum per location and date"), self.max_per_location_date
        )
        self.max_per_location_date_label = form.labelForField(
            self.max_per_location_date
        )

        self.random_sample_size = QSpinBox()
        self.random_sample_size.setRange(1, 1_000_000)
        self.random_sample_size.setValue(100)
        form.addRow(self.tr("Total sample size"), self.random_sample_size)
        self.random_sample_size_label = form.labelForField(self.random_sample_size)

        self.random_seed = QSpinBox()
        self.random_seed.setRange(0, 999_999_999)
        self.random_seed.setValue(42)
        form.addRow(self.tr("Random seed"), self.random_seed)
        self.random_seed_label = form.labelForField(self.random_seed)

        self.percentile_points = QSpinBox()
        self.percentile_points.setRange(2, 10)
        self.percentile_points.setValue(5)
        form.addRow(self.tr("Percentile points per recording"), self.percentile_points)
        self.percentile_points_label = form.labelForField(self.percentile_points)

        self.diel_bin_count = QSpinBox()
        self.diel_bin_count.setRange(2, 24)
        self.diel_bin_count.setValue(6)
        form.addRow(self.tr("Time-of-day bins"), self.diel_bin_count)
        self.diel_bin_count_label = form.labelForField(self.diel_bin_count)

        self.max_per_diel_bin = QSpinBox()
        self.max_per_diel_bin.setRange(1, 10_000)
        self.max_per_diel_bin.setValue(10)
        form.addRow(self.tr("Maximum per time bin"), self.max_per_diel_bin)
        self.max_per_diel_bin_label = form.labelForField(self.max_per_diel_bin)
        self.goal.currentIndexChanged.connect(self._goal_changed)
        self.ordering.currentIndexChanged.connect(self._strategy_changed)
        self._strategy_changed()
        layout.addLayout(form)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        if multiple:
            buttons.button(QDialogButtonBox.StandardButton.Ok).setText(
                self.tr("Review")
            )
        buttons.accepted.connect(self._accept_if_valid)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    @classmethod
    def strategies(cls) -> dict[str, tuple[tuple[str, str], ...]]:
        return {
            "general": (
                (cls.tr("Highest score first"), "score"),
                (cls.tr("Chronological by recording"), "chronological"),
                (cls.tr("Reproducible random sample"), "random"),
            ),
            "presence": (
                (
                    cls.tr("Recordings with most detected time"),
                    "duration_ranked",
                ),
                (
                    cls.tr("Recording with highest score per location"),
                    "location_max_score",
                ),
                (
                    cls.tr("Recording with most detections per location"),
                    "location_max_count",
                ),
                (
                    cls.tr("Recording with highest summed score per location"),
                    "location_max_score_sum",
                ),
                (cls.tr("Earliest dates by location"), "location_first_date"),
                (
                    cls.tr("Highest scores for each location and date"),
                    "location_date_high_score",
                ),
                (
                    cls.tr("Earliest detections for each location and date"),
                    "location_date_first_detection",
                ),
            ),
            "coverage": (
                (cls.tr("Evenly across score bands"), "score_stratified"),
                (
                    cls.tr("Score percentiles within each recording"),
                    "recording_percentiles",
                ),
                (
                    cls.tr("Coverage across location and date"),
                    "location_date",
                ),
                (cls.tr("Coverage across time of day"), "diel_bins"),
            ),
        }

    def _default_name(self, species_name: str) -> str:
        return self.tr("%1 review").replace("%1", species_name or self.tr("Detection"))

    def _species_changed(self, species_name: str) -> None:
        self._populate_strategies()
        previous_automatic_name = self._automatic_name
        self._automatic_name = self._default_name(species_name)
        if self.name.text() == previous_automatic_name:
            self.name.setText(self._automatic_name)

    def _accept_if_valid(self) -> None:
        if self._multiple or (
            self.name.text().strip() and self.species.currentData() is not None
        ):
            self.accept()

    def _populate_strategies(self) -> None:
        required = {
            "location_first_date": "location_date",
            "location_date": "location_date",
            "location_date_high_score": "location_date",
            "location_date_first_detection": "location_clock",
            "diel_bins": "clock",
        }
        available = None
        if self._metadata is not None:
            ids = (
                [item.id for item in self._selected_species]
                if self._multiple
                else [self.species.currentData()]
            )
            available = (
                set.intersection(*(self._metadata.get(key, set()) for key in ids))
                if ids
                else set()
            )
        previous = self.ordering.currentData()
        self.ordering.clear()
        for label, value in self._strategies[str(self.goal.currentData())]:
            field = required.get(
                value, "location" if value.startswith("location_") else None
            )
            if available is None or field is None or field in available:
                self.ordering.addItem(label, value)
        if self.ordering.findData(previous) >= 0:
            self.ordering.setCurrentIndex(self.ordering.findData(previous))

    def _goal_changed(self) -> None:
        self._populate_strategies()
        self._strategy_changed()

    def _strategy_changed(self) -> None:
        confirmation_scopes = {
            "location_max_score": self.tr("Applies separately to each location."),
            "location_max_count": self.tr("Applies separately to each location."),
            "location_max_score_sum": self.tr("Applies separately to each location."),
            "location_first_date": self.tr("Applies separately to each location."),
            "location_date_high_score": self.tr(
                "Applies separately to each location and date."
            ),
            "location_date_first_detection": self.tr(
                "Applies separately to each location and date."
            ),
        }
        scope_text = confirmation_scopes.get(str(self.ordering.currentData()), "")
        self.confirmation_enabled.setEnabled(bool(scope_text))
        self.confirmation_enabled.setChecked(bool(scope_text))
        self.confirmation_scope.setText(scope_text)
        self.confirmation_scope.setVisible(bool(scope_text))
        stratified = self.ordering.currentData() == "score_stratified"
        location_date = self.ordering.currentData() in {
            "location_date",
            "location_date_high_score",
            "location_date_first_detection",
        }
        random_sample = self.ordering.currentData() == "random"
        recording_percentiles = self.ordering.currentData() == "recording_percentiles"
        diel_bins = self.ordering.currentData() == "diel_bins"
        self.score_band_width.setEnabled(stratified)
        self.max_per_score_band.setEnabled(stratified)
        self.max_per_location_date.setEnabled(location_date)
        self.random_sample_size.setEnabled(random_sample)
        self.random_seed.setEnabled(random_sample)
        self.percentile_points.setEnabled(recording_percentiles)
        self.diel_bin_count.setEnabled(diel_bins)
        self.max_per_diel_bin.setEnabled(diel_bins)
        self.score_band_width_label.setEnabled(stratified)
        self.max_per_score_band_label.setEnabled(stratified)
        self.max_per_location_date_label.setEnabled(location_date)
        self.random_sample_size_label.setEnabled(random_sample)
        self.random_seed_label.setEnabled(random_sample)
        self.percentile_points_label.setEnabled(recording_percentiles)
        self.diel_bin_count_label.setEnabled(diel_bins)
        self.max_per_diel_bin_label.setEnabled(diel_bins)

    def queue_targets(self) -> list[tuple[str, int]]:
        if self._multiple:
            return [
                (self._default_name(species.common_name), species.id)
                for species in self._selected_species
            ]
        return [(self.name.text().strip(), int(self.species.currentData()))]

    def confirm_batch(self) -> bool:
        review = QDialog(self)
        review.setWindowTitle(self.tr("Review queues to create"))
        review.resize(480, 520)
        layout = QVBoxLayout(review)
        summary = QFormLayout()
        for field in (
            self.goal,
            self.ordering,
            self.min_score,
            self.max_per_recording,
            self.min_spacing,
            self.confirmation_enabled,
            self.score_band_width,
            self.max_per_score_band,
            self.max_per_location_date,
            self.random_sample_size,
            self.random_seed,
            self.percentile_points,
            self.diel_bin_count,
            self.max_per_diel_bin,
        ):
            if not field.isEnabled():
                continue
            if isinstance(field, QComboBox):
                value = field.currentText()
            elif isinstance(field, QCheckBox):
                value = self.tr("Yes") if field.isChecked() else self.tr("No")
            else:
                value = field.text()
            label = self._form.labelForField(field)
            summary.addRow(label.text(), QLabel(value))
        layout.addLayout(summary)
        queues = QListWidget()
        queues.setAccessibleName(self.tr("Queues to create"))
        targets = self.queue_targets()
        for name, _ in targets:
            queues.addItem(name)
        layout.addWidget(queues)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.button(QDialogButtonBox.StandardButton.Ok).setText(
            self.tr("Create 1 queue")
            if len(targets) == 1
            else self.tr("Create %1 queues").replace("%1", str(len(targets)))
        )
        buttons.accepted.connect(review.accept)
        buttons.rejected.connect(review.reject)
        layout.addWidget(buttons)
        return bool(review.exec())

    def values(self) -> dict[str, Any]:
        return {
            "min_score": self.min_score.value(),
            "max_per_recording": self.max_per_recording.value(),
            "min_spacing_ms": round(self.min_spacing.value() * 1000),
            "ordering": str(self.ordering.currentData()),
            "confirmation_enabled": self.confirmation_enabled.isChecked(),
            "score_band_width": (
                self.score_band_width.value()
                if self.ordering.currentData() == "score_stratified"
                else None
            ),
            "max_per_score_band": (
                self.max_per_score_band.value()
                if self.ordering.currentData() == "score_stratified"
                else None
            ),
            "max_per_location_date": (
                self.max_per_location_date.value()
                if self.ordering.currentData()
                in {
                    "location_date",
                    "location_date_high_score",
                    "location_date_first_detection",
                }
                else None
            ),
            "random_sample_size": (
                self.random_sample_size.value()
                if self.ordering.currentData() == "random"
                else None
            ),
            "random_seed": (
                self.random_seed.value()
                if self.ordering.currentData() == "random"
                else None
            ),
            "percentile_points": (
                self.percentile_points.value()
                if self.ordering.currentData() == "recording_percentiles"
                else None
            ),
            "diel_bin_count": (
                self.diel_bin_count.value()
                if self.ordering.currentData() == "diel_bins"
                else None
            ),
            "max_per_diel_bin": (
                self.max_per_diel_bin.value()
                if self.ordering.currentData() == "diel_bins"
                else None
            ),
        }


class ReviewQueueInfoDialog(QDialog):
    def __init__(
        self,
        queue: ReviewQueueSummary,
        run_label: str,
        *,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(self.tr("Review queue info"))
        self.setMinimumWidth(430)

        layout = QVBoxLayout(self)
        form = QFormLayout()
        layout.addLayout(form)

        strategy_labels = {
            value: label
            for strategies in ReviewQueueDialog.strategies().values()
            for label, value in strategies
        }
        fields = (
            (self.tr("Queue name"), queue.name),
            (self.tr("Analysis run"), run_label),
            (self.tr("Species"), queue.species_name),
            (
                self.tr("Sampling strategy"),
                strategy_labels.get(queue.ordering, queue.ordering),
            ),
            (self.tr("Minimum score"), queue.min_score),
            (self.tr("Maximum per recording"), queue.max_per_recording),
            (self.tr("Minimum spacing (seconds)"), queue.min_spacing_ms / 1000),
            (self.tr("Score band width"), queue.score_band_width),
            (self.tr("Maximum per score band"), queue.max_per_score_band),
            (self.tr("Maximum per location and date"), queue.max_per_location_date),
            (self.tr("Total sample size"), queue.random_sample_size),
            (self.tr("Random seed"), queue.random_seed),
            (self.tr("Percentile points per recording"), queue.percentile_points),
            (self.tr("Time-of-day bins"), queue.diel_bin_count),
            (self.tr("Maximum per time bin"), queue.max_per_diel_bin),
        )
        for label, value in fields:
            if value is not None:
                self._add_row(form, label, str(value))

        if queue.confirmation_scope != "none":
            if not queue.confirmation_enabled:
                confirmation = self.tr("Off")
            elif queue.confirmation_scope == "location_date":
                confirmation = self.tr("On, per location and date")
            else:
                confirmation = self.tr("On, per location")
            self._add_row(
                form, self.tr("Skip remaining after confirmation"), confirmation
            )

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    @staticmethod
    def _add_row(form: QFormLayout, label: str, text: str) -> None:
        value = QLabel()
        value.setTextFormat(Qt.TextFormat.PlainText)
        value.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        value.setWordWrap(True)
        value.setText(text)
        form.addRow(label, value)
