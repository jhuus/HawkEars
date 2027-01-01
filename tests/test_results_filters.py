import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from hawkears.core.app_paths import ApplicationPaths
from hawkears.gui.database import ProjectDatabase
from hawkears.gui.database.records import SpeciesDefinition
from hawkears.gui.ui import main_window


def wait_for_results(page):
    for _ in range(300):
        if page.table.viewport().isEnabled():
            return
        QTest.qWait(20)
    pytest.fail(page.count.text())


@pytest.fixture
def projects(tmp_path):
    app = QApplication.instance() or QApplication([])
    definition = SpeciesDefinition(
        "hawkears:CONI", "Common Nighthawk", "Common Nighthawk", None, "CONI", None, 0
    )
    window = main_window.MainWindow(
        class_catalog=[definition], application_paths=ApplicationPaths(tmp_path)
    )

    def create(name):
        db = ProjectDatabase.create(tmp_path / f"{name}.hawkears", name)
        species = db.species.ensure_catalog_species(definition)
        recording = db.recordings.add(tmp_path / f"{name}.wav")
        run = db.analysis.create_run(
            "test", {}, species_ids=[species.id], recording_ids=[recording.id]
        )
        item = db.analysis.item_ids(run)[recording.id]
        db.detections.create_inferred(recording.id, item, species.id, 0, 3000, 0.9)
        db.analysis.set_run_status(run, "completed")
        return db, run, species.id

    try:
        first, run, species = create("first")
        window._activate_project("first", database=first)
        page = window.results_page
        wait_for_results(page)
        page.species.setCurrentIndex(1)
        page.review.setCurrentIndex(page.review.findData("incorrect"))
        page.search.setText("robin")
        wait_for_results(page)
        assert not page.table.rowCount()
        assert page.count.text() == "0 detections"
        assert page.run.currentText().endswith("1 detection")
        yield window, create, run, species
    finally:
        window.close()
        app.processEvents()


def assert_reset(page):
    wait_for_results(page)
    query = page.result_query()
    assert (query.search, query.species, query.review_state) == ("", None, "")
    assert page.table.rowCount() == 1
    assert page.count.text() == "1 detection"
    assert page.open_button.isEnabled()


def test_switch_projects_resets_results_filters(projects):
    window, create, _, _ = projects
    second, run, _ = create("second")
    window._activate_project("second", database=second)
    assert_reset(window.results_page)
    assert window.results_page.current_run_id() == run
    assert window.results_page.table.item(0, 2).text() == "second.wav"


def test_queue_filters_reset_only_on_success(projects, monkeypatch):
    window, _, run, species = projects
    page = window.results_page
    before = page.result_query()
    for accepted in (False, True):
        monkeypatch.setattr(
            main_window.ReviewQueueDialog, "exec", lambda self: accepted
        )
        window._show_create_review_queue(run, {species: set()}, multiple=False)
        if not accepted:
            assert page.result_query() == before
            assert page.current_queue_id() is None
    assert_reset(page)
    assert page.current_queue_id() is not None
    assert page.current_run_id() == run


def test_project_switch_does_not_reuse_queue_ids(projects):
    window, create, run, species = projects
    second, other_run, other_species = create("second")

    def queue(db, run_id, species_id):
        return db.review_queues.create(
            "Sample",
            run_id,
            species_id,
            min_score=0,
            max_per_recording=1,
            min_spacing_ms=0,
            ordering="score",
        )

    first_id = queue(window._database, run, species)
    assert first_id == queue(second, other_run, other_species)
    window._load_results(selected_queue_id=first_id)
    assert window.results_page.current_queue_id() == first_id
    window._activate_project("second", database=second)
    assert_reset(window.results_page)
    assert window.results_page.current_queue_id() is None


def test_review_return_preserves_filters(projects, monkeypatch):
    window, _, _, _ = projects
    page = window.results_page
    monkeypatch.setattr(window.review_page.spectrogram, "_start_load", lambda _: None)
    page.search.setText("night")
    page.select_unreviewed()
    wait_for_results(page)
    before = page.result_query()
    assert page.open_button.isEnabled()
    page.open_button.click()
    for _ in range(300):
        if window.review_page._detection_id is not None:
            break
        QTest.qWait(20)
    assert window.review_page._detection_id is not None
    window.nav_buttons[2].click()
    wait_for_results(page)
    assert window.pages.currentWidget() is page
    assert page.result_query() == before
