"""Exercise review failures with real SQLite transactions and Qt save handling."""

import os
from contextlib import closing
from dataclasses import replace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtWidgets import QApplication, QMessageBox

from hawkears.core.app_paths import ApplicationPaths
from hawkears.gui.database import ProjectDatabase
from hawkears.gui.database.connection import connect, transaction
from hawkears.gui.database.errors import OriginalSpeciesError
from hawkears.gui.database.records import ReviewVerdict, SpeciesDefinition
from hawkears.gui.ui.main_window import MainWindow


def snapshot(path):
    with closing(connect(path, readonly=True)) as connection:
        return list(connection.iterdump())


@pytest.fixture
def survey(tmp_path):
    definitions = [
        SpeciesDefinition(f"hawkears:{code}", name, name, None, code, None, index)
        for index, (name, code) in enumerate(
            (("Alder Flycatcher", "ALFL"), ("Willow Flycatcher", "WIFL"))
        )
    ]
    db = ProjectDatabase.create(tmp_path / "survey.hawkears", "Survey")
    species = db.species.ensure_catalog_species(definitions[0])
    recording = db.recordings.add(tmp_path / "survey.wav")
    run = db.analysis.create_run(
        "test", {}, species_ids=[species.id], recording_ids=[recording.id]
    )
    detection = db.detections.create_inferred(
        recording.id, db.analysis.item_ids(run)[recording.id], species.id, 0, 3000, 0.8
    )
    db.analysis.set_run_status(run, "completed")
    return db, definitions, detection, run, species


@pytest.mark.parametrize(
    "failure", ["revision", "new_verdict", "existing_verdict", "second_queue"]
)
def test_failed_review_preserves_project(tmp_path, monkeypatch, failure, survey):
    app = QApplication.instance() or QApplication([])
    db, definitions, detection, run, species = survey
    queues = [
        db.review_queues.create(
            name,
            run,
            species.id,
            min_score=0,
            max_per_recording=10,
            min_spacing_ms=0,
            ordering="chronological",
        )
        for name in ("First", "Second")
    ]
    if failure == "existing_verdict":
        db.detections.set_review(detection.id, ReviewVerdict.CORRECT, notes="keep me")
        db.review_queues.recalculate_for_detection(detection.id)
    event = {
        "revision": "AFTER INSERT ON detection_revision",
        "new_verdict": "AFTER INSERT ON review",
        "existing_verdict": "AFTER UPDATE ON review",
        "second_queue": (
            "AFTER UPDATE ON review_queue_item "
            f"WHEN NEW.review_queue_id = {queues[1]}"
        ),
    }[failure]
    window = MainWindow(
        class_catalog=definitions, application_paths=ApplicationPaths(tmp_path)
    )
    errors = []
    monkeypatch.setattr(
        QMessageBox, "critical", lambda _, title, msg: errors.append(msg)
    )
    try:
        window._activate_project("Survey", database=db)
        with transaction(db.path) as connection:
            connection.execute(
                f"CREATE TRIGGER fail_save {event} "
                "BEGIN SELECT RAISE(ABORT, 'injected failure'); END"
            )
        before = snapshot(db.path)
        window._save_review(
            detection.id, ReviewVerdict.INCORRECT, "WIFL", "new note", advance=False
        )
        assert errors == ["injected failure"]
        assert snapshot(db.path) == before

        # Retry the same save after the failure clears.
        with transaction(db.path) as connection:
            connection.execute("DROP TRIGGER fail_save")
        window._save_review(
            detection.id, ReviewVerdict.INCORRECT, "WIFL", "new note", advance=False
        )
        assert errors == ["injected failure"]
        result = db.detections.get_result(detection.id)
        assert result.species_code == "WIFL"
        assert result.review_verdict == ReviewVerdict.INCORRECT
        assert result.review_notes == "new note"
        assert len(db.detections.revisions(detection.id)) == 2
        with closing(connect(db.path, readonly=True)) as connection:
            states = connection.execute("SELECT state FROM review_queue_item")
            assert [row[0] for row in states] == ["reviewed", "reviewed"]
    finally:
        window.close()
        app.processEvents()


def test_original_species_correction_rolls_back_catalog_update(survey):
    db, definitions, detection, _, _ = survey
    before = snapshot(db.path)
    with pytest.raises(OriginalSpeciesError):
        db.save_review(
            detection.id,
            ReviewVerdict.INCORRECT,
            correction=replace(definitions[0], common_name="Updated name"),
            notes="invalid correction",
        )
    assert snapshot(db.path) == before
