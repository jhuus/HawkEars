import os
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PySide6.QtCore import QRect
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QTableWidgetItem

from hawkears.gui.database.records import (
    AnalysisRunSummary,
    DetectionResult,
    ResumableAnalysisRun,
    ReviewVerdict,
    SpeciesDefinition,
    Species,
    SpeciesSource,
)
from hawkears.core.app_paths import ApplicationPaths
from hawkears.gui.services.spectrogram import ReviewSpectrogram
from hawkears.gui.ui import main_window
from hawkears.gui.ui.main_window import (
    AnalysisRunsDialog,
    AnalysisPage,
    RenameAnalysisRunDialog,
    ResultsPage,
    ReviewPage,
    SpectrogramView,
)


@pytest.mark.parametrize(
    ("device", "configured_models", "checkpoint_count", "expected_models"),
    (("cpu", 2, 0, 2), ("mps", 2, 0, 2), ("cuda", None, 7, 4)),
)
def test_analysis_defaults_choose_model_count_for_device(
    tmp_path: Path,
    monkeypatch,
    device: str,
    configured_models: int | None,
    checkpoint_count: int,
    expected_models: int,
):
    checkpoint_directory = tmp_path / "data" / "ckpt"
    checkpoint_directory.mkdir(parents=True)
    for index in range(checkpoint_count):
        (checkpoint_directory / f"model-{index}.ckpt").touch()
    config = SimpleNamespace(
        infer=SimpleNamespace(
            min_score=0.7,
            max_models=configured_models,
            num_threads=3,
            segment_len=None,
        ),
        hawkears=SimpleNamespace(max_label_length=None),
        misc=SimpleNamespace(ckpt_folder=str(checkpoint_directory)),
    )
    monkeypatch.setattr(main_window, "get_config", lambda **kwargs: config)
    monkeypatch.setattr(main_window.util, "get_device", lambda: device)
    monkeypatch.setattr(main_window.importlib.util, "find_spec", lambda name: None)

    defaults = main_window.analysis_setting_defaults(ApplicationPaths(tmp_path))

    assert defaults == {
        "min_score": 0.7,
        "max_models": expected_models,
        "num_threads": 3,
        "segment_len": None,
        "max_label_length": None,
        "min_label_length": None,
    }


def test_analysis_page_uses_device_defaults_for_unset_project_settings(
    tmp_path: Path, monkeypatch
):
    monkeypatch.setattr(
        main_window,
        "analysis_setting_defaults",
        lambda paths: {
            "min_score": 0.7,
            "max_models": 3,
            "num_threads": 4,
            "segment_len": None,
            "max_label_length": None,
        },
    )
    app = QApplication.instance() or QApplication([])
    page = AnalysisPage(ApplicationPaths(tmp_path))

    assert (page.models.minimum(), page.models.maximum()) == (1, 4)
    assert page.models.value() == 3

    page.configure(
        {},
        recording_directory=None,
        recurse=False,
        target_species=[],
        editable=True,
    )

    assert page.current_settings()["min_score"] == 0.7
    assert page.current_settings()["max_models"] == 3
    assert page.current_settings()["num_threads"] == 4
    assert page.min_label_length.value() == 0
    assert page.min_label_length.singleStep() == 0.25
    assert page.min_label_length.decimals() == 2
    assert page.current_settings()["min_label_length"] is None
    page.close()
    app.processEvents()


def test_analysis_page_offers_resume_with_current_thread_count(
    tmp_path: Path, monkeypatch
):
    monkeypatch.setattr(
        main_window,
        "analysis_setting_defaults",
        lambda paths: {
            "min_score": 0.7,
            "max_models": 3,
            "num_threads": 3,
            "segment_len": None,
            "max_label_length": None,
        },
    )
    app = QApplication.instance() or QApplication([])
    page = AnalysisPage(ApplicationPaths(tmp_path))
    resumed: list[int] = []
    page.resume_requested.connect(resumed.append)
    page.threads.setValue(1)
    page.configure_resume(ResumableAnalysisRun(7, "failed", 3, 5))

    assert not page.resume_button.isHidden()
    assert page.resume_button.text() == "Resume run 7"
    page._start_resume()

    assert resumed == [7]
    assert page.current_settings()["num_threads"] == 1
    page.close()
    app.processEvents()


def test_analysis_page_defaults_to_four_models_for_cuda(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(
        main_window,
        "analysis_setting_defaults",
        lambda paths: {
            "min_score": 0.7,
            "max_models": 4,
            "num_threads": 3,
            "segment_len": None,
            "max_label_length": None,
        },
    )
    app = QApplication.instance() or QApplication([])
    page = AnalysisPage(ApplicationPaths(tmp_path))

    assert (page.models.minimum(), page.models.maximum()) == (1, 4)
    assert page.models.value() == 4

    for count in range(1, 5):
        page.configure(
            {"max_models": count},
            recording_directory=None,
            recurse=False,
            target_species=[],
            editable=True,
        )
        assert page.current_settings()["max_models"] == count
    page.close()
    app.processEvents()


def test_zero_threshold_forces_fixed_length_labels(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(
        main_window,
        "analysis_setting_defaults",
        lambda paths: {
            "min_score": 0.7,
            "max_models": 3,
            "num_threads": 3,
            "segment_len": None,
            "max_label_length": None,
        },
    )
    app = QApplication.instance() or QApplication([])
    page = AnalysisPage(ApplicationPaths(tmp_path))
    page.configure(
        {"min_score": 0.7, "segment_len": None},
        recording_directory=None,
        recurse=False,
        target_species=[Species(1, "Marsh Wren", SpeciesSource.HAWKEARS)],
        editable=True,
    )

    assert page.output.currentData() is None
    assert page.output.isEnabled()
    page.threshold.setValue(0)

    assert page.output.currentData() == "fixed"
    assert not page.output.isEnabled()
    assert page.segment_length.isEnabled()
    assert not page.min_label_length.isEnabled()
    assert not page.max_label_length.isEnabled()
    assert page.current_settings()["segment_len"] == 3.0

    page.threshold.setValue(0.1)
    assert page.output.isEnabled()
    assert page.output.currentData() == "fixed"
    page.close()
    app.processEvents()


def test_analysis_page_saves_variable_label_length_limits(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(
        main_window,
        "analysis_setting_defaults",
        lambda paths: {
            "min_score": 0.7,
            "max_models": 3,
            "num_threads": 1,
            "segment_len": None,
            "max_label_length": None,
            "min_label_length": None,
        },
    )
    app = QApplication.instance() or QApplication([])
    page = AnalysisPage(ApplicationPaths(tmp_path))
    page.configure(
        {"min_label_length": 0.5, "max_label_length": 3.0},
        recording_directory=None,
        recurse=False,
        target_species=[Species(1, "Marsh Wren", SpeciesSource.HAWKEARS)],
        editable=True,
    )

    assert page.min_label_length.isEnabled()
    assert page.min_label_length.value() == 0.5
    assert page.current_settings()["min_label_length"] == 0.5
    assert page.current_settings()["max_label_length"] == 3.0

    page.max_label_length.setValue(0)
    assert page.min_label_length.maximum() == 600
    page.min_label_length.setValue(0)
    assert page.current_settings()["min_label_length"] is None
    page.close()
    app.processEvents()


def test_configured_zero_threshold_overrides_variable_labels(
    tmp_path: Path, monkeypatch
):
    monkeypatch.setattr(
        main_window,
        "analysis_setting_defaults",
        lambda paths: {
            "min_score": 0.7,
            "max_models": 3,
            "num_threads": 3,
            "segment_len": None,
            "max_label_length": None,
        },
    )
    app = QApplication.instance() or QApplication([])
    page = AnalysisPage(ApplicationPaths(tmp_path))

    page.configure(
        {"min_score": 0.0, "segment_len": None},
        recording_directory=None,
        recurse=False,
        target_species=[Species(1, "Marsh Wren", SpeciesSource.HAWKEARS)],
        editable=True,
    )

    assert page.output.currentData() == "fixed"
    assert not page.output.isEnabled()
    assert page.current_settings()["segment_len"] == 3.0
    page.close()
    app.processEvents()


def test_analysis_page_shows_post_inference_phases(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(
        main_window,
        "analysis_setting_defaults",
        lambda paths: {
            "min_score": 0.7,
            "max_models": 3,
            "num_threads": 3,
            "segment_len": None,
            "max_label_length": None,
        },
    )
    app = QApplication.instance() or QApplication([])
    page = AnalysisPage(ApplicationPaths(tmp_path))

    page.analysis_saving_results()
    assert page.status.text() == "Saving detections…"
    assert page.progress.minimum() == 0
    assert page.progress.maximum() == 0

    page.analysis_loading_results()
    assert page.status.text() == "Loading results…"
    assert page.progress.maximum() == 0

    page.analysis_completed(42)
    assert page.status.text() == "Complete · 42 detections"
    assert page.progress.maximum() == 100
    assert page.progress.isHidden()
    assert page.status.isHidden()
    assert page.run_button.text() == "Start new run"
    page.close()
    app.processEvents()


def test_correct_species_is_enabled_only_for_incorrect_verdict():
    app = QApplication.instance() or QApplication([])
    catalog = [
        SpeciesDefinition(
            canonical_key=f"hawkears:{code}",
            class_name=name,
            common_name=name,
            scientific_name=None,
            species_code=code,
            ebird_code=None,
            model_class_index=index,
        )
        for index, (name, code) in enumerate(
            (("Alder Flycatcher", "ALFL"), ("Willow Flycatcher", "WIFL"))
        )
    ]
    page = ReviewPage(catalog)
    page.spectrogram.load = lambda *args, **kwargs: None
    detection = DetectionResult(
        detection_id=1,
        analysis_run_id=1,
        analysis_run_name="Run 1",
        species_name="Alder Flycatcher",
        score=0.8,
        recording_name="marsh.wav",
        start_ms=1_000,
        end_ms=4_000,
        recorded_at=None,
        latitude=None,
        longitude=None,
        region_code=None,
        location_name=None,
        review_verdict=None,
        review_notes="",
    )
    try:
        page.show_detection(detection, Path("marsh.wav"))
        assert not page.correction.isEnabled()
        assert not page.correction_label.isEnabled()

        page.incorrect_button.click()
        assert page.correction.isEnabled()
        assert page.correction_label.isEnabled()
        assert page.correction.findText("Alder Flycatcher") == -1
        assert page.correction.currentIndex() == -1
        page.correction.setCurrentText("Willow Flycatcher")

        page.correct_button.click()
        assert not page.correction.isEnabled()
        assert not page.correction_label.isEnabled()
        assert page.correction.currentIndex() == -1

        page.uncertain_button.click()
        assert not page.correction.isEnabled()
        assert page.correction.currentIndex() == -1

        corrected = replace(
            detection,
            species_name="Willow Flycatcher",
            review_verdict=ReviewVerdict.INCORRECT,
        )
        page.show_detection(
            corrected,
            Path("marsh.wav"),
            original_species_name="Alder Flycatcher",
        )
        assert page.correction.findText("Alder Flycatcher") == -1
        assert page.correction.currentText() == "Willow Flycatcher"
    finally:
        page.spectrogram.shutdown()
        page.close()
        app.processEvents()


@pytest.mark.parametrize(
    ("processed_us", "elapsed_us", "previous_processed_us", "expected_us"),
    (
        (250_000, 900_000, 200_000, 250_000),
        (250_000, 900_000, 250_000, 900_000),
        (0, 900_000, 0, 900_000),
    ),
)
def test_review_cursor_falls_back_when_processed_audio_time_does_not_advance(
    processed_us: int,
    elapsed_us: int,
    previous_processed_us: int,
    expected_us: int,
):
    audio_sink = SimpleNamespace(
        processedUSecs=lambda: processed_us,
        elapsedUSecs=lambda: elapsed_us,
    )

    progress_us, latest_processed_us = main_window.playback_progress_us(
        audio_sink, 0, 0, previous_processed_us  # type: ignore[arg-type]
    )
    assert progress_us == expected_us
    assert latest_processed_us == processed_us


@pytest.mark.parametrize(
    ("sink_progress_us", "previous_progress_us", "timer_progress_us", "expected_us"),
    (
        (250_000, 200_000, 900_000, 250_000),
        (250_000, 250_000, 900_000, 900_000),
        (100_000, 250_000, 200_000, 250_000),
    ),
)
def test_review_cursor_uses_monotonic_timer_when_sink_clocks_stall(
    sink_progress_us: int,
    previous_progress_us: int,
    timer_progress_us: int,
    expected_us: int,
):
    assert (
        main_window.unstalled_playback_progress_us(
            sink_progress_us, previous_progress_us, timer_progress_us
        )
        == expected_us
    )


def test_results_choose_selected_visible_detection_or_first_visible():
    app = QApplication.instance() or QApplication([])
    page = ResultsPage()
    page.table.setSortingEnabled(False)
    page.table.setRowCount(3)
    for row, detection_id in enumerate((10, 20, 30)):
        item = QTableWidgetItem(str(detection_id))
        item.setData(Qt.ItemDataRole.UserRole, detection_id)
        page.table.setItem(row, 0, item)
    page.table.setCurrentCell(1, 0)

    assert page.selected_or_first_visible_detection_id() == 20

    page.table.setRowHidden(1, True)
    assert page.selected_or_first_visible_detection_id() == 10

    page.table.setRowHidden(0, True)
    assert page.selected_or_first_visible_detection_id() == 30

    page.table.setRowHidden(2, True)
    assert page.selected_or_first_visible_detection_id() is None
    page.close()
    app.processEvents()


def test_results_defaults_to_score_descending_sort():
    app = QApplication.instance() or QApplication([])
    page = ResultsPage()
    header = page.table.horizontalHeader()

    assert header.sortIndicatorSection() == 1
    assert header.sortIndicatorOrder() == Qt.SortOrder.DescendingOrder

    page.close()
    app.processEvents()


def test_results_defaults_to_latest_run_and_preserves_explicit_all_selection():
    app = QApplication.instance() or QApplication([])
    page = ResultsPage()
    runs = [
        AnalysisRunSummary(
            id=2,
            name="Latest run",
            status="complete",
            created_at="2026-09-02T12:00:00",
            detection_count=20,
        ),
        AnalysisRunSummary(
            id=1,
            name="Earlier run",
            status="complete",
            created_at="2026-09-01T12:00:00",
            detection_count=10,
        ),
    ]

    page.configure_runs(runs)
    assert page.current_run_id() == 2
    assert page.run.itemData(page.run.count() - 1) is None
    assert page.run.itemText(page.run.count() - 1) == "All detections"

    page.run.setCurrentIndex(page.run.findData(None))
    page.configure_runs(runs)
    assert page.current_run_id() is None

    page.configure_runs([])
    page.configure_runs(runs)
    assert page.current_run_id() == 2
    page.close()
    app.processEvents()


def test_analysis_requests_selected_run_management(tmp_path):
    app = QApplication.instance() or QApplication([])
    page = AnalysisPage(ApplicationPaths(tmp_path))
    assert not page.manage_run_button.isEnabled()
    page.configure_runs(
        [AnalysisRunSummary(1, None, "completed", "2026-09-02T12:00:00", 3)]
    )
    requested = []
    page.manage_run_requested.connect(requested.append)

    assert page.manage_run_button.text() == "Manage runs…"
    page.manage_run_button.click()

    assert requested == [1]
    page.close()
    app.processEvents()


def test_rename_analysis_run_dialog_has_room_for_its_title():
    app = QApplication.instance() or QApplication([])
    dialog = RenameAnalysisRunDialog(2, "Basic inference")

    assert dialog.windowTitle() == "Rename analysis run"
    assert dialog.minimumWidth() == 400
    assert dialog.run_name() == "Basic inference"

    dialog.close()
    app.processEvents()


def test_analysis_runs_dialog_offers_rename_and_delete_actions():
    app = QApplication.instance() or QApplication([])
    runs = [AnalysisRunSummary(2, "Night run", "completed", "2026-09-02", 3)]
    dialog = AnalysisRunsDialog(runs)
    renamed = []
    deleted = []
    dialog.rename_requested.connect(renamed.append)
    dialog.delete_requested.connect(deleted.append)

    dialog.rename_button.click()
    dialog.delete_button.click()

    assert dialog.windowTitle() == "Manage analysis runs"
    assert renamed == [2]
    assert deleted == [2]
    dialog.configure_runs([])
    assert not dialog.rename_button.isEnabled()
    assert not dialog.delete_button.isEnabled()
    dialog.close()
    app.processEvents()


def test_previous_runs_keep_status_and_resume_attached_to_selection(tmp_path):
    app = QApplication.instance() or QApplication([])
    page = AnalysisPage(ApplicationPaths(tmp_path))
    completed = AnalysisRunSummary(2, None, "completed", "2026-09-06", 3818, 46, 46)
    failed = AnalysisRunSummary(
        1,
        None,
        "failed",
        "2026-09-06",
        0,
        1,
        100,
        "Cannot load empty.mp3",
        '{"min_score": 0.7}',
    )
    page.configure_runs([completed, failed])
    assert "Completed" in page.previous_run.currentText()
    assert page.previous_summary.text() == (
        "46/46 recordings completed · 3818 detections"
    )
    assert page.resume_button.isHidden()
    assert page.progress.isHidden()
    page.previous_run.setCurrentIndex(1)
    assert "Failed" in page.previous_run.currentText()
    assert page.previous_summary.text() == "1/100 recordings completed · 0 detections"
    assert not page.resume_explanation.isHidden()
    resumed = []
    viewed = []
    page.resume_requested.connect(resumed.append)
    page.results_requested.connect(viewed.append)
    page.view_results_button.click()
    assert viewed == [1]
    page.resume_button.click()
    assert resumed == [1]
    assert not page.progress.isHidden()
    assert not page.previous_run.isEnabled()
    page.analysis_cancelled(0)
    assert page.progress.isHidden()
    page.analysis_failed()
    assert page.progress.isHidden()
    page.configure_runs([completed, replace(failed, imported=True)])
    assert page.resume_button.isHidden()
    dialog = AnalysisRunsDialog([completed, failed])
    dialog.run.setCurrentIndex(1)
    assert "Cannot load empty.mp3" in dialog.details.toPlainText()
    assert "Score threshold: 0.7" in dialog.details.toPlainText()
    assert "1/100 recordings completed" in dialog.details.toPlainText()
    dialog.close()
    page.close()
    app.processEvents()


def test_results_delete_button_tracks_and_emits_selected_queue():
    app = QApplication.instance() or QApplication([])
    page = ResultsPage()
    queue = SimpleNamespace(
        id=17,
        name="Nighthawk sample",
        species_name="Common Nighthawk",
        reviewed_count=3,
        detection_count=10,
        skipped_count=1,
        review_order="queue",
        confirmation_scope="none",
        confirmation_enabled=False,
    )
    requested = []
    page.delete_queue_requested.connect(requested.append)

    page.configure_queues([queue])
    assert not page.delete_queue_button.isEnabled()
    page.select_queue(17)
    assert page.delete_queue_button.isEnabled()
    assert page.current_queue_name() == "Nighthawk sample"
    page.delete_queue_button.click()
    assert requested == [17]

    page.close()
    app.processEvents()


def test_review_previous_detection_button_is_explicit_and_opt_in():
    app = QApplication.instance() or QApplication([])
    page = main_window.ReviewPage([])
    requested = []
    page.previous_requested.connect(lambda: requested.append(True))

    assert page.previous_button.text() == "Previous detection"
    assert not page.previous_button.isEnabled()
    assert "Unsaved changes" in page.previous_button.toolTip()

    page.set_previous_enabled(True)
    page.previous_button.click()
    assert requested == [True]

    page.spectrogram.shutdown()
    page.close()
    app.processEvents()


def test_save_and_next_emits_the_current_review():
    app = QApplication.instance() or QApplication([])
    page = main_window.ReviewPage([])
    saved = []
    page.save_requested.connect(lambda *values: saved.append(values))
    page._detection_id = 42
    page._displayed_species_name = "American Robin"
    page._original_species_name = "American Robin"
    page._correction_species_names = ["American Robin"]
    page.correction.addItems(page._correction_species_names)
    page.correction.setCurrentText("American Robin")
    page.show()
    app.processEvents()

    page.correct_button.click()
    assert page.save_button.isEnabled()
    assert page.save_button.hasFocus()
    page.save_button.click()

    assert len(saved) == 1
    assert saved[0][0] == 42
    assert saved[0][1] == ReviewVerdict.CORRECT
    assert saved[0][2] == ""
    assert saved[0][4] is True

    page.spectrogram.shutdown()
    page.close()
    app.processEvents()


def test_incorrect_review_can_be_saved_without_a_corrected_species():
    app = QApplication.instance() or QApplication([])
    page = main_window.ReviewPage([])
    saved = []
    page.save_requested.connect(lambda *values: saved.append(values))
    page._detection_id = 42
    page._displayed_species_name = "American Robin"
    page._original_species_name = "American Robin"
    page.show()
    app.processEvents()

    page.incorrect_button.click()
    assert page.correction.currentIndex() == -1
    assert "unknown" in page.correction.toolTip()
    page.save_button.click()

    assert len(saved) == 1
    assert saved[0][1] == ReviewVerdict.INCORRECT
    assert saved[0][2] == ""

    page.spectrogram.shutdown()
    page.close()
    app.processEvents()


def test_review_keyboard_shortcuts_and_contextual_focus():
    app = QApplication.instance() or QApplication([])
    page = main_window.ReviewPage([])
    page._detection_id = 42
    page._displayed_species_name = "American Robin"
    page._original_species_name = "American Robin"
    page._correction_species_names = ["American Robin", "Blue Jay"]
    page.correction.addItems(page._correction_species_names)
    saved = []
    page.save_requested.connect(lambda *values: saved.append(values))
    page.show()
    page.correct_button.setFocus()
    app.processEvents()

    play_requests = []
    page.play_detection_button.setEnabled(True)
    page.play_detection_button.clicked.connect(lambda: play_requests.append(True))
    QTest.keyClick(
        page.play_detection_button,
        Qt.Key.Key_P,
        Qt.KeyboardModifier.AltModifier,
    )
    assert play_requests == [True]
    assert page.play_detection_button.toolTip() == "Play detection (Alt+P)"

    QTest.keyClick(page.correct_button, Qt.Key.Key_I, Qt.KeyboardModifier.AltModifier)
    assert page.incorrect_button.isChecked()
    assert page.correction.hasFocus()

    blue_jay_index = page.correction.findText("Blue Jay")
    page.correction.setCurrentIndex(blue_jay_index)
    page.correction.activated.emit(blue_jay_index)
    assert page.save_button.hasFocus()

    QTest.keyClick(
        page.save_button,
        Qt.Key.Key_Return,
        Qt.KeyboardModifier.ControlModifier,
    )
    assert len(saved) == 1
    assert saved[0][1] == ReviewVerdict.INCORRECT
    assert saved[0][2] == "Blue Jay"
    assert saved[0][4] is True

    page.notes.setFocus()
    QTest.keyClick(page.notes, Qt.Key.Key_Space)
    assert page.notes.toPlainText() == " "

    saved.clear()
    page.correct_button.click()
    assert page.save_button.hasFocus()
    QTest.keyClick(page.save_button, Qt.Key.Key_Return)
    assert len(saved) == 1
    assert saved[0][1] == ReviewVerdict.CORRECT
    assert saved[0][4] is True

    page.spectrogram.shutdown()
    page.close()
    app.processEvents()


def test_spectrogram_selection_maps_to_time_and_frequency_bounds():
    app = QApplication.instance() or QApplication([])
    view = SpectrogramView()
    try:
        view.resize(1000, 400)
        view._data = ReviewSpectrogram(
            values=np.zeros((10, 10)),
            audio_samples=np.zeros(10),
            sample_rate=16_000,
            start_seconds=20.0,
            duration_seconds=10.0,
            min_frequency=200,
            max_frequency=12_000,
            recording_end_ms=30_000,
        )
        plot = view._plot_rect()
        selection = QRect(
            plot.left() + round(plot.width() * 0.25),
            plot.top() + round(plot.height() * 0.20),
            round(plot.width() * 0.50),
            round(plot.height() * 0.60),
        )

        start, end, low, high = view._coordinates_for_rect(selection)

        assert start == pytest.approx(22.5, abs=0.02)
        assert end == pytest.approx(27.5, abs=0.02)
        assert low == pytest.approx(2_560, abs=80)
        assert high == pytest.approx(9_640, abs=80)
    finally:
        view.shutdown()
        app.processEvents()


def test_review_short_window_scrolls_without_overlapping_spectrogram():
    from hawkears.gui.ui.theme import STYLESHEET

    app = QApplication.instance() or QApplication([])
    previous_style = app.styleSheet()
    app.setStyleSheet(STYLESHEET)
    page = ReviewPage([])
    try:
        page.show()
        for width, height in ((996, 500), (760, 420), (1400, 1100), (996, 500)):
            page.resize(width, height)
            app.processEvents()
            app.processEvents()
            plot = page.spectrogram.geometry()
            for control in (
                page.bounds_status,
                page.clear_bounds_button,
                page.apply_bounds_button,
                page.play_context_button,
            ):
                assert plot.bottom() < control.geometry().top()
            assert page.spectrogram.height() >= page.spectrogram.minimumHeight()
            scrollbar = page.scroll_area.verticalScrollBar()
            if height < 600:
                assert scrollbar.maximum() > 0
                page.scroll_area.ensureWidgetVisible(page.playback_gain)
                app.processEvents()
                assert scrollbar.value() > 0
            else:
                assert scrollbar.maximum() == 0
    finally:
        page.spectrogram.shutdown()
        page.close()
        app.setStyleSheet(previous_style)
        app.processEvents()


def test_birdnet_overlap_choices_and_restore(tmp_path):
    app = QApplication.instance() or QApplication([])
    page = AnalysisPage(ApplicationPaths(tmp_path))

    def configure(settings, editable=True):
        page.configure(
            settings,
            recording_directory=tmp_path,
            recurse=False,
            target_species=[],
            editable=editable,
        )

    configure({"model_mode": "birdnet"})
    combo = page.bn_overlap
    assert [combo.itemData(i) for i in range(combo.count())] == [0, 0.5, 1, 1.5]
    assert combo.isEnabled() and combo.currentData() == 1.0
    combo.setCurrentIndex(0)
    saved = page.current_settings()
    assert saved["bn_overlap"] == 0
    configure({})
    assert not combo.isEnabled() and combo.currentData() == 1.0
    configure(saved)
    assert combo.currentData() == 0
    page.model_mode.setCurrentIndex(page.model_mode.findData("hawkears+birdnet"))
    assert combo.isEnabled() and combo.currentData() == 0
    configure(saved, editable=False)
    assert not combo.isEnabled()
    page.close()
    app.processEvents()


def test_analysis_page_restores_model_selection_and_offers_missing_install(
    tmp_path, monkeypatch
):
    app = QApplication.instance() or QApplication([])
    page = AnalysisPage(ApplicationPaths(tmp_path))
    from hawkears.gui.services.model_coverage import ModelCheck

    installed = set()

    def check(root, settings, targets, **kwargs):
        families = set(settings["model_mode"].split("+"))
        return ModelCheck(
            missing=frozenset(families - installed - {"hawkears"}),
            runtime_error="No runtime" if "birdcode" in families else "",
        )

    def wait_for_check():
        for _ in range(200):
            if page.coverage.result is not None:
                return
            QTest.qWait(10)
        pytest.fail("Model check did not complete")

    monkeypatch.setattr(main_window, "check_models", check)
    page.configure(
        {"model_mode": "birdcode+birdnet"},
        recording_directory=tmp_path,
        recurse=False,
        target_species=[Species(1, "Marsh Wren", SpeciesSource.HAWKEARS)],
        editable=True,
    )
    wait_for_check()
    assert page.current_settings()["model_mode"] == "birdcode+birdnet"
    assert not page.models.isEnabled()
    assert not page.model_install_buttons["birdcode"].isHidden()
    assert not page.model_install_buttons["birdnet"].isHidden()
    assert not page.run_button.isEnabled()
    assert page.import_button.isEnabled()

    page.model_mode.setCurrentIndex(page.model_mode.findData("hawkears+birdnet"))
    wait_for_check()
    assert page.models.isEnabled()
    assert page.model_install_buttons["birdcode"].isHidden()
    assert not page.model_install_buttons["birdnet"].isHidden()
    page.model_mode.setCurrentIndex(page.model_mode.findData("birdcode"))
    wait_for_check()

    class InstallDialog:
        def __init__(self, directory, *, models, parent):
            assert models == "birdcode"
            assert directory == tmp_path

        def exec(self):
            installed.add("birdcode")

    monkeypatch.setattr(main_window, "SetupDialog", InstallDialog)
    page.model_install_buttons["birdcode"].click()
    wait_for_check()
    assert page.model_install_buttons["birdcode"].isHidden()
    assert "BirdCODE runtime unavailable" in page.coverage.summary.text()
    assert "repair instructions" in page.coverage.summary.text()
    assert not page.run_button.isEnabled()
    page.model_mode.setCurrentIndex(page.model_mode.findData("hawkears"))
    wait_for_check()
    assert page.run_button.isEnabled()
    assert "1 of 1" in page.coverage.summary.text()
    page.close()
    app.processEvents()


def test_manage_analysis_runs_shows_saved_elapsed_time(tmp_path):
    from hawkears.gui.database import ProjectDatabase
    from hawkears.gui.database.connection import transaction

    app = QApplication.instance() or QApplication([])
    db = ProjectDatabase.create(tmp_path / "survey.hawkears", "Survey")
    finished = db.analysis.create_run("test", {}, species_ids=[], recording_ids=[])
    pending = db.analysis.create_run("test", {}, species_ids=[], recording_ids=[])
    with transaction(db.path) as connection:
        connection.execute(
            """
            UPDATE analysis_run
            SET status = 'completed', started_at = ?, finished_at = ?
            WHERE id = ?
            """,
            ("2026-12-13T02:00:00.000Z", "2026-12-14T03:02:03.000Z", finished),
        )

    dialog = AnalysisRunsDialog(db.analysis.list_runs())
    dialog.run.setCurrentIndex(dialog.run.findData(finished))
    assert "Elapsed time: 25 h 02 m 03 s" in dialog.details.toPlainText()
    dialog.run.setCurrentIndex(dialog.run.findData(pending))
    assert "Elapsed time" not in dialog.details.toPlainText()
    dialog.close()
    app.processEvents()


def test_run_history_shows_saved_models_and_measured_audio(tmp_path):
    from hawkears.core.analysis_result import AnalysisTiming

    app = QApplication.instance() or QApplication([])
    run = AnalysisRunSummary(
        1,
        None,
        "completed",
        "2026-12-01",
        2,
        3,
        3,
        settings_json='{"scope":"global","model_mode":"birdcode+birdnet"}',
        timing=AnalysisTiming(1.25, 5, 60),
        timed_recordings=2,
    )
    dialog = AnalysisRunsDialog([run])
    page = AnalysisPage(ApplicationPaths(tmp_path))
    page.configure_runs([run])
    assert "Global · BirdCODE + BirdNET" in dialog.run.currentText()
    assert "Audio processed 60.00 s" in dialog.details.toPlainText()
    for text in (dialog.details.toPlainText(), page.previous_summary.text()):
        assert "Initialization time 1.2 s" in text
        assert "Inference time 0 h 00 m 05 s" in text
        assert "Processing speed 12.0× real time" in text
        assert "Timing available for 2 of 3" in text
    page.configure_runs([replace(run, timing=AnalysisTiming(1.25, 90119.8, 60))])
    assert "Inference time 25 h 02 m 00 s" in page.previous_summary.text()
    dialog.configure_runs([replace(run, imported=True)])
    assert "Imported results" in dialog.run.currentText()
    assert "Processing speed" not in dialog.details.toPlainText()
    dialog.close()
    page.close()
    app.processEvents()


@pytest.mark.parametrize("reverse", [False, True])
def test_review_drag_clips_to_real_audio_and_clears_padded_selection(reverse):
    from PySide6.QtCore import QPoint

    app = QApplication.instance() or QApplication([])
    view = SpectrogramView()
    try:
        view.resize(1000, 400)
        view._data = ReviewSpectrogram(
            np.zeros((8, 8)), np.zeros(160_000), 16_000, 4.701, 10.0, 0, 13000, 10402
        )
        plot = view._plot_rect()

        def drag(left, right):
            a = QPoint(plot.left() + round(left * plot.width()), plot.top() + 40)
            b = QPoint(plot.left() + round(right * plot.width()), plot.bottom() - 40)
            if reverse:
                a, b = b, a
            QTest.mousePress(view, Qt.LeftButton, Qt.NoModifier, a)
            QTest.mouseRelease(view, Qt.LeftButton, Qt.NoModifier, b)

        drag(0.4, 0.95)
        start, end, low, high = view.selection_bounds()
        assert start == pytest.approx(8.701, abs=0.02)
        assert end == 10.402
        assert high > low
        drag(0.7, 0.95)
        assert view.selection_bounds() is None
    finally:
        view.shutdown()
        app.processEvents()
