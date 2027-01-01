import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from hawkears.core.app_paths import ApplicationPaths
from hawkears.gui.database import ProjectDatabase
from hawkears.gui.database.records import ReviewVerdict, SpeciesDefinition
from hawkears.gui.services.spectrogram import ReviewSpectrogram
from hawkears.gui.ui import main_window
from hawkears.gui.ui.main_window import MainWindow


def wait_for(condition):
    for _ in range(300):
        if condition():
            return
        QTest.qWait(20)
    assert condition()


def displayed_ids(window):
    table = window.results_page.table
    return [
        table.item(row, 0).data(Qt.ItemDataRole.UserRole)
        for row in range(table.rowCount())
    ]


@pytest.mark.parametrize("use_queue", [False, True])
def test_review_next_without_saving_and_stable_session_position(
    tmp_path, monkeypatch, use_queue
):
    app = QApplication.instance() or QApplication([])
    definition = SpeciesDefinition(
        "hawkears:CONI", "Common Nighthawk", "Common Nighthawk", None, "CONI", None, 0
    )
    database = ProjectDatabase.create(tmp_path / "navigation.hawkears", "Navigation")
    species = database.species.ensure_catalog_species(definition)
    recording = database.recordings.add(tmp_path / "night.wav")
    run_id = database.analysis.create_run(
        "test", {}, species_ids=[species.id], recording_ids=[recording.id]
    )
    item_id = database.analysis.item_ids(run_id)[recording.id]
    monkeypatch.setattr(main_window, "RESULTS_PAGE_SIZE", 1)
    ids = []
    for index in range(3):
        detection = database.detections.create_inferred(
            recording.id, item_id, species.id, index * 3000, (index + 1) * 3000, 0.9
        )
        ids.append(detection.id)
    window = MainWindow(
        class_catalog=[definition], application_paths=ApplicationPaths(tmp_path)
    )
    page = window.review_page
    monkeypatch.setattr(page.spectrogram, "_start_load", lambda _: None)
    try:
        window._activate_project("Navigation", database=database)
        if use_queue:
            queue_id = database.review_queues.create(
                "Review sample", run_id, species.id, min_score=0,
                max_per_recording=10, min_spacing_ms=0, ordering="chronological"
            )
            window._load_results(selected_queue_id=queue_id)
        window.results_page.select_unreviewed()
        wait_for(lambda: window.results_page.open_button.isEnabled())
        assert displayed_ids(window) == ids[:1]
        window.results_page.open_button.click()
        wait_for(lambda: page._detection_id == ids[0])
        assert page.position.text() == "Detection 1 of 3 in this review session"
        assert page.next_button.isEnabled()
        assert not page.save_button.isEnabled()
        page.correct_button.click()
        page.notes.setPlainText("Unsaved notes")
        page.next_button.click()
        wait_for(lambda: page._detection_id == ids[1])
        assert page.position.text() == "Detection 2 of 3 in this review session"
        assert database.detections.get_result(ids[0]).review_verdict is None
        assert database.detections.get_result(ids[0]).review_notes == ""
        window.nav_buttons[2].click()
        wait_for(lambda: displayed_ids(window) == [ids[1]])
        assert window.results_page.table.currentRow() == 0
        window._show_page(4)
        page.previous_button.click()
        wait_for(lambda: page._detection_id == ids[0])
        window.nav_buttons[2].click()
        wait_for(lambda: displayed_ids(window) == [ids[0]])
        window._show_page(4)
        assert page.notes.toPlainText() == ""
        assert page.verdict_group.checkedButton() is None
        page.correct_button.click()
        page.save_button.click()
        wait_for(lambda: page._detection_id == ids[1])
        assert page.position.text() == "Detection 2 of 3 in this review session"
        window.nav_buttons[2].click()
        wait_for(lambda: window.results_page.open_button.isEnabled())
        assert displayed_ids(window) == [ids[1]]
        assert window.results_page.count.text() == "1–1 of 2 detections"
        window._show_page(4)
        page.previous_button.click()
        wait_for(lambda: page._detection_id == ids[0])
        page.uncertain_button.click()
        page.next_button.click()
        assert (
            database.detections.get_result(ids[0]).review_verdict
            is ReviewVerdict.CORRECT
        )
        wait_for(lambda: page._detection_id == ids[1])
        page.next_button.click()
        wait_for(lambda: page._detection_id == ids[2])
        assert page.next_button.text() == "Finish without saving"
        page.next_button.click()
        assert window.pages.currentWidget() is window.results_page
        assert page._detection_id is None
        assert not page.next_button.isEnabled()
        assert window._review_position is None
        wait_for(lambda: window.results_page.open_button.isEnabled())
        assert displayed_ids(window) == ids[1:2]
        assert database.detections.get_result(ids[1]).review_verdict is None
        assert database.detections.get_result(ids[2]).review_verdict is None
    finally:
        page.spectrogram.shutdown()
        window.close()
        app.processEvents()


def test_analysis_history_opens_selected_results_and_clears_on_close(tmp_path):
    app = QApplication.instance() or QApplication([])
    database = ProjectDatabase.create(tmp_path / "history.hawkears", "History")
    older = database.analysis.create_run("test", {}, species_ids=[], recording_ids=[])
    database.analysis.set_run_status(older, "failed", error_message="No recordings")
    newer = database.analysis.create_run("test", {}, species_ids=[], recording_ids=[])
    database.analysis.set_run_status(newer, "completed")
    window = MainWindow(class_catalog=[], application_paths=ApplicationPaths(tmp_path))
    window._activate_project("History", database=database)
    page = window.analysis_page
    assert page.previous_run.currentData() == newer
    page.previous_run.setCurrentIndex(page.previous_run.findData(older))
    page.view_results_button.click()
    assert window.pages.currentWidget() is window.results_page
    assert window.results_page.current_run_id() == older
    assert "Failed" in window.results_page.run.currentText()
    window._load_results(selected_run_id=newer)
    assert page.previous_run.currentData() == newer
    window._close_project()
    assert page.previous_run.count() == 0
    assert page.progress.isHidden()
    window.close()
    app.processEvents()


@pytest.mark.parametrize("close_first", [False, True])
def test_project_switch_clears_review_and_ignores_pending_spectrogram(
    tmp_path, monkeypatch, close_first
):
    app = QApplication.instance() or QApplication([])
    definition = SpeciesDefinition(
        "hawkears:MAWR", "Marsh Wren", "Marsh Wren", None, "MAWR", None, 0
    )
    projects = []
    for name in ("first", "second"):
        database = ProjectDatabase.create(tmp_path / f"{name}.hawkears", name)
        species = database.species.ensure_catalog_species(definition)
        recording = database.recordings.add(tmp_path / f"{name}.wav")
        run_id = database.analysis.create_run(
            "test", {}, species_ids=[species.id], recording_ids=[recording.id]
        )
        detection = database.detections.create_inferred(
            recording.id,
            database.analysis.item_ids(run_id)[recording.id],
            species.id,
            0,
            3000,
            0.8,
        )
        database.analysis.set_run_status(run_id, "completed")
        projects.append((database, detection.id))
    first, first_id = projects[0]
    second, second_id = projects[1]
    assert first_id == second_id
    window = MainWindow(
        class_catalog=[definition],
        application_paths=ApplicationPaths(tmp_path / "app-data"),
    )
    page = window.review_page
    pending_requests = []
    monkeypatch.setattr(page.spectrogram, "_start_load", pending_requests.append)
    try:
        window._activate_project("first", database=first)
        window._start_review(first_id)
        wait_for(lambda: page._detection_id == first_id)
        page.correct_button.click()
        page.notes.setPlainText("Review of the first project's recording")
        old_request_id = pending_requests[-1][0]
        window.results_page.search.setText("no matching recordings")

        if close_first:
            window._close_project()
            assert page._detection_id is None
            assert not page.save_button.isEnabled()
        window._activate_project("second", database=second)
        assert page._detection_id is None
        assert window._review_history == []
        window._review_results_selection()

        # A worker may finish the old project's request after the switch.
        page.spectrogram._spectrogram_ready(
            old_request_id,
            ReviewSpectrogram(
                np.zeros((8, 8), dtype=np.float32),
                np.zeros(100, dtype=np.float32),
                24000,
                0.0,
                10.0,
                0,
                12000,
                recording_end_ms=10_000,
            ),
        )
        assert page._detection_id is None
        assert window._review_history == []
        assert page.notes.toPlainText() == ""
        assert page.verdict_group.checkedButton() is None
        assert page.spectrogram._data is None
        assert page.spectrogram._pixmap is None
        assert not page.play_context_button.isEnabled()
        assert not page.save_button.isEnabled()
        assert not page.save_stop_button.isEnabled()
        assert not page.previous_button.isEnabled()
        page.correct_button.click()
        page._save(False)
        assert second.detections.get_result(second_id).review_verdict is None
        assert second.detections.get_result(second_id).review_notes == ""

        # Opening a visible result in the new project still permits review.
        window.results_page.search.clear()
        wait_for(lambda: window.results_page.open_button.isEnabled())
        window._review_results_selection()
        wait_for(lambda: "second.wav" in page.detection_meta.text())
        page.correct_button.click()
        page.notes.setPlainText("Review of the second project's recording")
        page._save(False)
        assert (
            second.detections.get_result(second_id).review_verdict
            is ReviewVerdict.CORRECT
        )
        assert first.detections.get_result(first_id).review_verdict is None

        window.results_page.search.setText("no matching recordings")
        window._review_results_selection()
        assert page._detection_id is None
        assert not page.save_button.isEnabled()
    finally:
        page.spectrogram.shutdown()
        window.close()
        app.processEvents()


def test_window_title_uses_project_name_without_repeating_application_name(tmp_path):
    app = QApplication.instance() or QApplication([])
    window = MainWindow(
        class_catalog=[], application_paths=ApplicationPaths(tmp_path / "app-data")
    )
    database = ProjectDatabase.create(tmp_path / "survey.hawkears", "Wetland Survey")

    try:
        assert window.windowTitle() == "HawkEars"

        window._activate_project("Wetland Survey", database=database)
        assert window.windowTitle() == "Wetland Survey"

        window._close_project()
        assert window.windowTitle() == "HawkEars"
    finally:
        window.review_page.spectrogram.shutdown()
        window.close()
        app.processEvents()


@pytest.mark.parametrize(
    ("final_verdict", "stale_correction"),
    (
        (ReviewVerdict.CORRECT, "Willow Flycatcher"),
        (ReviewVerdict.UNCERTAIN, "Willow Flycatcher"),
        (ReviewVerdict.INCORRECT, ""),
    ),
)
def test_review_without_a_correction_restores_original_species(
    tmp_path, monkeypatch, final_verdict, stale_correction
):
    app = QApplication.instance() or QApplication([])
    definitions = [
        SpeciesDefinition(f"hawkears:{code}", name, name, None, code, None, index)
        for index, (name, code) in enumerate(
            (("Alder Flycatcher", "ALFL"), ("Willow Flycatcher", "WIFL"))
        )
    ]
    database = ProjectDatabase.create(tmp_path / "survey.hawkears", "Survey")
    original_species = database.species.ensure_catalog_species(definitions[0])
    recording = database.recordings.add(tmp_path / "survey.wav")
    run_id = database.analysis.create_run(
        "test",
        {},
        species_ids=[original_species.id],
        recording_ids=[recording.id],
    )
    detection = database.detections.create_inferred(
        recording.id,
        database.analysis.item_ids(run_id)[recording.id],
        original_species.id,
        0,
        3000,
        0.8,
    )
    database.analysis.set_run_status(run_id, "completed")
    window = MainWindow(
        class_catalog=definitions,
        application_paths=ApplicationPaths(tmp_path / "app-data"),
    )
    monkeypatch.setattr(window.review_page.spectrogram, "_start_load", lambda _: None)
    try:
        window._activate_project("Survey", database=database)
        window._save_review(
            detection.id,
            ReviewVerdict.INCORRECT,
            "Willow Flycatcher",
            "",
            False,
        )
        corrected = database.detections.get(detection.id)
        assert corrected.current.species_id != original_species.id
        window._start_review(detection.id)
        wait_for(lambda: window.review_page._detection_id == detection.id)
        assert window.review_page.detection_title.text().startswith("Alder Flycatcher")
        assert window.review_page.correction.currentText() == "Willow Flycatcher"
        window.review_page.correct_button.click()
        assert window.review_page.detection_title.text().startswith("Alder Flycatcher")
        assert window.review_page.correction.currentText() == ""

        window._save_review(
            detection.id,
            final_verdict,
            stale_correction,
            "reviewed again",
            False,
        )

        restored = database.detections.get(detection.id)
        result = database.detections.get_result(detection.id)
        assert restored.current.species_id == original_species.id
        assert result.species_name == "Alder Flycatcher"
        assert result.review_verdict is final_verdict
        assert [
            revision.species_id
            for revision in database.detections.revisions(detection.id)
        ] == [
            original_species.id,
            corrected.current.species_id,
            original_species.id,
        ]
    finally:
        window.review_page.spectrogram.shutdown()
        window.close()
        app.processEvents()


def test_queue_save_and_next_preserves_successor_with_all_review_states(
    tmp_path, monkeypatch
):
    app = QApplication.instance() or QApplication([])
    definition = SpeciesDefinition(
        "hawkears:MAWR", "Marsh Wren", "Marsh Wren", None, "MAWR", None, 0
    )
    database = ProjectDatabase.create(tmp_path / "survey.hawkears", "Survey")
    species = database.species.ensure_catalog_species(definition)
    recording = database.recordings.add(tmp_path / "survey.wav")
    run_id = database.analysis.create_run(
        "test", {}, species_ids=[species.id], recording_ids=[recording.id]
    )
    item_id = database.analysis.item_ids(run_id)[recording.id]
    database.detections.create_inferred_many(
        [
            (recording.id, item_id, species.id, 0, 3_000, 0.9),
            (recording.id, item_id, species.id, 4_000, 7_000, 0.8),
        ]
    )
    database.analysis.set_run_status(run_id, "completed")
    queue_id = database.review_queues.create(
        "Wren review",
        run_id,
        species.id,
        min_score=0,
        max_per_recording=2,
        min_spacing_ms=0,
        ordering="score",
    )
    queued_ids = database.review_queues.detection_ids(queue_id)
    window = MainWindow(
        class_catalog=[definition],
        application_paths=ApplicationPaths(tmp_path / "app-data"),
    )
    monkeypatch.setattr(window.review_page.spectrogram, "_start_load", lambda _: None)
    try:
        window._activate_project("Survey", database=database)
        window._load_results(selected_run_id=run_id, selected_queue_id=queue_id)
        window.results_page.review.setCurrentText("All review states")
        window._start_review(queued_ids[0])
        wait_for(lambda: window.review_page._detection_id == queued_ids[0])

        window._save_review(queued_ids[0], ReviewVerdict.CORRECT, "", "", advance=True)

        wait_for(lambda: window.review_page._detection_id == queued_ids[1])

        window._save_review(queued_ids[1], ReviewVerdict.CORRECT, "", "", advance=True)

        wait_for(lambda: window.pages.currentIndex() == 3)
    finally:
        window.review_page.spectrogram.shutdown()
        window.close()
        app.processEvents()


def test_analyze_navigation_requires_recording_directory_and_species(tmp_path):
    app = QApplication.instance() or QApplication([])
    window = MainWindow(
        class_catalog=[], application_paths=ApplicationPaths(tmp_path / "app-data")
    )
    database = ProjectDatabase.create(tmp_path / "survey.hawkears", "Survey")
    recordings = tmp_path / "recordings"
    recordings.mkdir()

    try:
        window._database = database

        window._load_recording_scope()
        assert window.nav_buttons[0].isEnabled()
        assert not window.nav_buttons[1].isEnabled()

        database.project.set_recording_scope(recordings, recurse=False)
        window._load_recording_scope()
        assert not window.nav_buttons[1].isEnabled()

        species = database.species.add("Marsh Wren")
        database.species.set_project_species([species.id])
        window._load_recording_scope()
        assert window.nav_buttons[1].isEnabled()

        database.project.set_recording_scope(None, recurse=False)
        window._load_recording_scope()
        assert not window.nav_buttons[1].isEnabled()
    finally:
        window.review_page.spectrogram.shutdown()
        window.close()
        app.processEvents()



def test_results_filter_and_sort_apply_to_the_entire_run(tmp_path, monkeypatch):
    app = QApplication.instance() or QApplication([])
    monkeypatch.setattr(main_window, "RESULTS_PAGE_SIZE", 2)
    database = ProjectDatabase.create(tmp_path / "paging.hawkears", "Paging")
    species = database.species.add("Marsh Wren")
    a = database.recordings.add(tmp_path / "a.wav", recorded_at="2014-06-15")
    b = database.recordings.add(tmp_path / "b.wav", recorded_at="2015-06-15")
    run_id = database.analysis.create_run(
        "test", {}, species_ids=[species.id], recording_ids=[a.id, b.id]
    )
    items = database.analysis.item_ids(run_id)
    detections = [
        database.detections.create_inferred(
            rec.id, items[rec.id], species.id, start, start + 1000, score
        ).id
        for rec, start, score in (
            (b, 1000, 0.95),
            (a, 8000, 0.9),
            (b, 3000, 0.8),
            (a, 2000, 0.7),
            (b, 5000, 0.5),
        )
    ]
    window = MainWindow(class_catalog=[], application_paths=ApplicationPaths(tmp_path))
    try:
        window._activate_project("Paging", database=database)
        page = window.results_page

        def row_numbers():
            return [
                page.table.verticalHeaderItem(row).text()
                for row in range(page.table.rowCount())
            ]

        wait_for(lambda: page.next_page.isEnabled())
        assert displayed_ids(window) == detections[:2]
        assert row_numbers() == ["1", "2"]
        page.next_page.click()
        wait_for(lambda: displayed_ids(window) == detections[2:4])
        assert row_numbers() == ["3", "4"]
        page.next_page.click()
        wait_for(lambda: not page.next_page.isEnabled() and page.previous_page.isEnabled())
        assert displayed_ids(window) == detections[4:]
        assert row_numbers() == ["5"]
        page.previous_page.click()
        wait_for(lambda: displayed_ids(window) == detections[2:4])
        assert row_numbers() == ["3", "4"]

        page.search.setText("2014-06")
        wait_for(lambda: page.open_button.isEnabled())
        assert displayed_ids(window) == [detections[1], detections[3]]
        assert row_numbers() == ["1", "2"]
        assert page.count.text() == "1–2 of 2 detections"
        assert not page.previous_page.isEnabled()

        page.search.clear()
        page.table.horizontalHeader().setSortIndicator(2, Qt.SortOrder.AscendingOrder)
        wait_for(lambda: page.next_page.isEnabled())
        assert displayed_ids(window) == [detections[3], detections[1]]
        page.next_page.click()
        wait_for(lambda: displayed_ids(window) == [detections[0], detections[2]])
    finally:
        window.close()
        app.processEvents()


def test_project_switch_replaces_catalog_and_review_choices(tmp_path, monkeypatch):
    app = QApplication.instance() or QApplication([])
    canada = ProjectDatabase.create(tmp_path / "local.hawkears", "Local")
    world = ProjectDatabase.create(tmp_path / "world.hawkears", "World", scope="global")
    local = SpeciesDefinition(
        "hawkears:COYE", "Canadian name", "Canadian name", None, "COYE", "comyel", 0
    )
    window = MainWindow(class_catalog=[local], application_paths=ApplicationPaths(tmp_path))
    monkeypatch.setattr(window, "_remember_project", lambda path: None)
    try:
        window._activate_project("Local", database=canada)
        assert window.review_page.correction.count() == 1
        window._open_project_path(world.path)
        assert len(window._class_catalog) == 11560
        assert window.review_page.correction.findText("European Goldfinch") >= 0
        assert window.review_page.correction.findText("Canadian name") == -1
        assert window.analysis_page.current_settings()["scope"] == "global"
        window.analysis_page.threshold.setValue(0.82)
        assert world.project.get().scope == "global"
        window._open_project_path(canada.path)
        assert window._class_catalog == [local]
        assert window.review_page.correction.count() == 1
        assert window.review_page.correction.itemText(0) == "Canadian name"
        assert window.analysis_page.current_settings()["scope"] == "canada"
    finally:
        window.close()
        app.processEvents()


def test_cache_panel_and_project_preference(tmp_path):
    from hawkears.gui.services.cache_space import CacheSpace

    app = QApplication.instance() or QApplication([])
    window = MainWindow(
        class_catalog=[], application_paths=ApplicationPaths(tmp_path / "data")
    )
    database = ProjectDatabase.create(tmp_path / "test.hawkears", "Survey")
    database.project.set_recording_scope(tmp_path, recurse=False)
    try:
        window._database = database
        window._load_recording_scope()
        page = window.analysis_page
        assert page.cache_checkbox.isChecked()
        page.cache_checkbox.setChecked(False)
        window._load_recording_scope()
        assert page.current_settings()["cache"] is False
        page.update_progress(50, "test.wav", True)
        assert "cached" in page.status.text()
        panel = window.cache_panel
        layout = panel.parentWidget().layout()
        assert (
            layout.indexOf(window.app_memory_label.parentWidget())
            < layout.indexOf(panel)
            < layout.indexOf(window._temperature_panel)
        )
        panel._apply(panel._generation, CacheSpace(2000, 1000, 3000))
        assert panel.values[-1].property("critical")
        panel.configure(None)
        panel._apply(panel._generation - 1, CacheSpace(2000, 1000, 3000))
        assert all(label.text() == "—" for label in panel.values)
    finally:
        window.close()
        app.processEvents()


@pytest.mark.parametrize(
    "start_ms, end_ms, expected",
    [
        (0, 10_402, "00:00.0–00:10.4"),
        (59_949, 59_950, "00:59.9–01:00.0"),
        (59_975, 60_005, "01:00.0–01:00.0"),
        (3_599_990, 3_600_100, "60:00.0–60:00.1"),
    ],
)
def test_detection_offsets_round_before_minute_rollover(start_ms, end_ms, expected):
    assert main_window.ResultsPage._time_range(start_ms, end_ms) == expected
