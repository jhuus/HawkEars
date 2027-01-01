"""Global identities from structured inference through review and reimport."""

import csv
import os
from contextlib import closing
from dataclasses import replace
from threading import Event

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PySide6.QtWidgets import QApplication, QComboBox, QDialog

from hawkears.core.app_paths import ApplicationPaths
from hawkears.gui.database import ProjectDatabase
from hawkears.gui.database.records import ReviewVerdict, SpeciesDefinition
from hawkears.gui.database.result_queries import (
    ResultQuery,
    ResultsPager,
    ReviewPosition,
    ReviewSequence,
    queue_metadata,
)
from hawkears.gui.services.class_catalog import load_global_catalog
from hawkears.gui.services.import_runner import HawkEarsImportRunner
from hawkears.gui.services.label_export_runner import LabelExportRunner
from hawkears.gui.services.result_importer import parse_hawkears_output
from hawkears.gui.services.species_selection import SpeciesLookup
from hawkears.gui.services.spectrogram import ReviewSpectrogram
from hawkears.gui.ui.label_export_dialog import LabelExportDialog
from hawkears.gui.ui.main_window import MainWindow
from hawkears.gui.ui.review_queue_dialog import ReviewQueueDialog


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture(scope="module")
def world():
    return load_global_catalog()


@pytest.fixture
def project(tmp_path, world):
    db = ProjectDatabase.create(tmp_path / "global.hawkears", "World", scope="global")
    db.species.set_project_species_from_catalog(
        [item for item in world if item.species_code in {"comyel", "eurgol", "BN-7767"}]
    )
    targets = {item.species_code: item for item in db.species.list_project_species()}
    path = tmp_path / "survey.wav"
    path.touch()
    recording = db.recordings.add(path)
    run = db.analysis.create_run(
        "test",
        {},
        species_ids=[item.id for item in targets.values()],
        recording_ids=[recording.id],
    )
    item_id = db.analysis.item_ids(run)[recording.id]
    db.detections.create_inferred(
        recording.id, item_id, targets["comyel"].id, 1000, 2000, 0.86
    )
    db.analysis.set_item_status(item_id, "completed")
    db.analysis.set_run_status(run, "completed")
    return db


def export(db, folder, field, fmt="csv", revision="current", run=1):
    runner = LabelExportRunner(
        db.path,
        folder,
        output_format=fmt,
        run_id=run,
        revision_mode=revision,
        data_root=folder.parent,
        label_field=field,
    )
    errors = []
    runner.failed.connect(errors.append)
    runner.run()
    assert not errors


def test_every_global_cli_label_resolves_without_losing_identity(world):
    lookup = SpeciesLookup(world)
    for item in world:
        for label in (
            item.common_name,
            item.scientific_name,
            item.species_code,
            item.canonical_key[8:],
        ):
            if label:
                assert lookup.resolve(label) == item
    assert lookup.resolve("HOMO SAPIENS") is None


def test_global_common_names_and_legacy_labels(world):
    lookup = SpeciesLookup(world)
    for code, scientific, common in (
        ("BN-468", "Alces alces", "Moose"),
        ("BN-2996", "Castor canadensis", "American Beaver"),
        ("BN-7929", "Hylobates agilis", "Agile Gibbon"),
    ):
        item = lookup.resolve(code)
        assert item.common_name == common
        assert item.scientific_name == scientific
        assert lookup.resolve(common.lower()) == lookup.resolve(scientific) == item
    assert all(item.common_name == item.common_name.strip() for item in world)
    assert not any(item.common_name[0].islower() for item in world)
    assert lookup.resolve("Mountain Plover") is None
    assert lookup.resolve("Mountain Plover [BN-767]").canonical_key == "birdnet:BN-767"


def test_global_project_refreshes_names_without_replacing_reviewed_species(
    tmp_path, app, world, monkeypatch
):
    db = ProjectDatabase.create(tmp_path / "survey.hawkears", "Survey", scope="global")
    moose = next(item for item in world if item.common_name == "Moose")
    old = replace(moose, class_name="Alces alces", common_name="Alces alces")
    db.species.set_project_species_from_catalog([old])
    (target,) = db.species.list_project_species()
    recording = db.recordings.add(tmp_path / "survey.wav")
    run = db.analysis.create_run(
        "old", {}, species_ids=[target.id], recording_ids=[recording.id]
    )
    item = db.analysis.item_ids(run)[recording.id]
    hit = db.detections.create_inferred(recording.id, item, target.id, 0, 2000, 0.9)
    db.detections.set_review(hit.id, ReviewVerdict.CORRECT, notes="verified")
    db.analysis.set_item_status(item, "completed")
    db.analysis.set_run_status(run, "completed")
    window = MainWindow(class_catalog=[], application_paths=ApplicationPaths(tmp_path))
    monkeypatch.setattr(window, "_remember_project", lambda path: None)
    try:
        window._activate_project("Survey", database=db)
        assert db.species.get(target.id).common_name == "Moose"
        assert db.species.list_for_analysis_run(run)[0].id == target.id
        result = db.detections.get_result(hit.id)
        assert (result.birdnet_id, result.species_name) == ("BN-468", "Moose")
        assert result.review_verdict == ReviewVerdict.CORRECT
        assert result.review_notes == "verified"
        export(db, tmp_path / "labels", "common_name")
        with (tmp_path / "labels/scores.csv").open() as stream:
            assert next(csv.DictReader(stream))["name"] == "Moose"
    finally:
        window.close()
        app.processEvents()


def test_import_rejects_ambiguous_name_instead_of_overwriting(world, tmp_path):
    path = tmp_path / "scores.csv"
    path.write_text(
        "recording,name,start_time,end_time,score\nbird,Spot-tailed Nightjar,1,2,0.8\n"
    )
    with pytest.raises(ValueError, match="Ambiguous species.*line 2"):
        parse_hawkears_output(tmp_path, [tmp_path / "bird.wav"], world)


def test_review_export_and_reimport_keep_global_identity(
    project, world, tmp_path, app, monkeypatch
):
    db = project
    window = MainWindow(class_catalog=[], application_paths=ApplicationPaths(tmp_path))
    monkeypatch.setattr(window, "_remember_project", lambda path: None)
    try:
        window._activate_project("World", database=db)
        window._save_review(1, ReviewVerdict.INCORRECT, "bn-2922", "corrected", False)
        result = db.detections.get_result(1)
        assert (result.birdnet_id, result.species_code) == ("BN-2922", "eurgol")
        assert db.detections.report_summary().species[0].birdnet_id == "BN-2922"
        detail = db.detections.detection_export()
        row = dict(zip(detail.columns, detail.rows[0]))
        assert row["original_birdnet_id"] == "BN-7001"
        assert row["current_birdnet_id"] == "BN-2922"
        for kind in (
            "species",
            "recording",
            "date_location",
            "score_accuracy",
            "first_detection",
        ):
            report = db.detections.validated_report(kind, 1)
            identity = report.rows[0][report.columns.index("birdnet_id")]
            assert identity == ("BN-7001" if kind == "score_accuracy" else "BN-2922")
        for field, label in (
            ("code", "eurgol"),
            ("alt_code", "BN-2922"),
            ("common_name", "European Goldfinch"),
            ("scientific_name", "Carduelis carduelis"),
        ):
            folder = tmp_path / field
            export(db, folder, field)
            with (folder / "scores.csv").open() as source:
                assert next(csv.DictReader(source))["name"] == label
            runner = HawkEarsImportRunner(db.path, tmp_path, False, world, {}, folder)
            errors = []
            runner.failed.connect(errors.append)
            runner.run()
            assert not errors
            (hit,) = db.detections.list_results(runner.run_id)
            assert (hit.birdnet_id, hit.score, hit.start_ms, hit.end_ms) == (
                "BN-2922",
                None,
                1000,
                2000,
            )
        export(db, tmp_path / "original", "alt_code", "audacity", "original")
        assert "BN-7001;0.860" in (tmp_path / "original/survey_scores.txt").read_text()
    finally:
        window.close()
        app.processEvents()


def test_search_and_review_use_same_paged_query(project):
    db = project
    with closing(ResultsPager()) as pager, closing(ReviewSequence()) as sequence:
        for term in ("BN-7001", "COMYEL", "Geothlypis trichas", "yellowthroat"):
            query = ResultQuery(run_id=1, search=term)
            page = pager.fetch(db.path, query, 1, 0, Event())
            assert page.total == 1 and page.detections[0].birdnet_id == "BN-7001"
            assert sequence.start(db.path, query, 1, Event()).detection_id == 1
        assert (
            pager.fetch(db.path, ResultQuery(search="BN-700"), 1, 0, Event()).total == 0
        )


def test_accent_insensitive_results_and_review(tmp_path):
    db = ProjectDatabase.create(tmp_path / "accents.hawkears", "Accents")
    species = db.species.ensure_catalog_species(
        SpeciesDefinition(
            "hawkears:TEST", "Test", "Mésange", "Genus spéciès", "TEST", None, 0
        )
    )
    recording = db.recordings.add(tmp_path / "Fore\u0302t.wav", location_name="Québec")
    run = db.analysis.create_run(
        "test", {}, species_ids=[species.id], recording_ids=[recording.id]
    )
    item = db.analysis.item_ids(run)[recording.id]
    detection = db.detections.create_inferred(
        recording.id, item, species.id, 0, 1000, 0.8
    )
    with closing(ResultsPager()) as pager, closing(ReviewSequence()) as sequence:
        for term in (
            "quebec",
            "QUE\u0301BEC",
            "mesange",
            "species",
            "foret",
            "Forêt",
            "fórèt.wav",
        ):
            query = ResultQuery(run_id=run, search=term)
            page = pager.fetch(db.path, query, 1, 0, Event())
            assert page.total == 1, term
            assert page.detections[0].location_name == "Québec"
            assert page.detections[0].species_name == "Mésange"
            position = sequence.start(db.path, query, detection.id, Event())
            assert position.detection_id == detection.id
        for term in ("quebex", "\u0301"):
            query = ResultQuery(run_id=run, search=term)
            assert pager.fetch(db.path, query, 1, 0, Event()).total == 0


def _review_context():
    return ReviewSpectrogram(
        values=np.zeros((8, 8)),
        audio_samples=np.zeros(160_000),
        sample_rate=16_000,
        start_seconds=0.0,
        duration_seconds=10.0,
        min_frequency=0,
        max_frequency=12_000,
        recording_end_ms=3500,
    )


def test_manual_annotation_has_its_own_bounds_and_code_fallback(
    project, app, tmp_path, monkeypatch
):
    db = project
    window = MainWindow(class_catalog=[], application_paths=ApplicationPaths(tmp_path))
    monkeypatch.setattr(window, "_remember_project", lambda path: None)
    try:
        window._activate_project("World", database=db)
        window._review_position = ReviewPosition(1, 1, 1, None)
        window.review_page.spectrogram._data = _review_context()
        monkeypatch.setattr(
            window.review_page.spectrogram,
            "selection_bounds",
            lambda: (2.5, 3.5, 500, 1800),
        )

        def choose(dialog):
            dialog.findChild(QComboBox).setEditText("BN-7767")
            return QDialog.DialogCode.Accepted

        monkeypatch.setattr(QDialog, "exec", choose)
        window._add_manual_detection()
        original, manual = db.detections.list_results()
        assert original.birdnet_id == "BN-7001"
        assert manual.birdnet_id == manual.species_code == "BN-7767"
        assert (manual.start_ms, manual.end_ms, manual.score) == (2500, 3500, None)
        assert db.detections.get(manual.detection_id).current.low_frequency_hz == 500
        export(db, tmp_path / "manual", "code", "audacity", run=None)
        assert (
            "2.500\t3.500\tBN-7767\n"
            in (tmp_path / "manual/survey_scores.txt").read_text()
        )
    finally:
        window.close()
        app.processEvents()


def test_queue_strategies_follow_available_metadata(project, app):
    db = project
    metadata = queue_metadata(db.path, 1, Event())
    species = [s for s in db.species.list() if s.id in metadata]
    assert metadata == {species[0].id: set()}
    dialog = ReviewQueueDialog("Test", species, minimum_score=0.6, metadata=metadata)
    dialog.goal.setCurrentIndex(dialog.goal.findData("presence"))
    assert dialog.ordering.count() == 1
    assert dialog.ordering.currentData() == "duration_ranked"
    dialog.goal.setCurrentIndex(dialog.goal.findData("coverage"))
    assert dialog.ordering.findData("location_date") == -1
    assert dialog.ordering.findData("diel_bins") == -1
    dialog.close()


def test_canadian_alternate_code_export_and_global_options(app, tmp_path):
    db = ProjectDatabase.create(tmp_path / "regional.hawkears", "Regional")
    item = db.species.add(
        "Common Yellowthroat", species_code="COYE", ebird_code="comyel"
    )
    recording = db.recordings.add(tmp_path / "bird.wav")
    db.detections.create_manual(recording.id, item.id, 0, 2000)
    export(db, tmp_path / "labels", "alt_code", run=None)
    assert "bird,comyel," in (tmp_path / "labels/scores.csv").read_text()
    assert "birdnet_id" not in db.detections.validated_report("species").columns
    for scope, label in (("canada", "eBird code"), ("global", "BirdNET ID")):
        dialog = LabelExportDialog("Run", analysis_scope=scope)
        assert dialog.label_field.currentData() == "code"
        assert (
            dialog.label_field.itemText(dialog.label_field.findData("alt_code"))
            == label
        )
        dialog.close()


def test_global_raven_keeps_both_identifiers(project, tmp_path):
    export(project, tmp_path / "raven", "code", "raven")
    with (tmp_path / "raven/survey.HawkEars.selection.table.txt").open() as source:
        row = next(csv.DictReader(source, delimiter="\t"))
    assert row["Species"] == row["eBird Code"] == "comyel"
    assert row["Species Code"] == "BN-7001"


def test_strategies_change_by_species_and_batch(app, tmp_path):
    db = ProjectDatabase.create(tmp_path / "regional.hawkears", "Regional")
    a = db.species.add("A")
    b = db.species.add("B")
    first = db.recordings.add(tmp_path / "20261201_093000.wav")
    second = db.recordings.add(
        tmp_path / "b.wav", location_name="Marsh", recorded_at="2026-12-02T09:00:00"
    )
    run = db.analysis.create_run(
        "test", {}, species_ids=[a.id, b.id], recording_ids=[first.id, second.id]
    )
    for target, recording in [(a, first), (b, second)]:
        db.detections.create_inferred(
            recording.id,
            db.analysis.item_ids(run)[recording.id],
            target.id,
            0,
            3000,
            0.9,
        )
    metadata = queue_metadata(db.path, run, Event())
    for multiple in (True, False):
        dialog = ReviewQueueDialog(
            "Test", [a, b], minimum_score=0.6, metadata=metadata, multiple=multiple
        )
        dialog.goal.setCurrentIndex(dialog.goal.findData("coverage"))
        assert dialog.ordering.findData("diel_bins") >= 0
        assert dialog.ordering.findData("location_date") == -1
        dialog.species.setCurrentIndex(1)
        assert (dialog.ordering.findData("location_date") >= 0) == (not multiple)
        dialog.close()


@pytest.mark.parametrize("fmt", ["csv", "audacity"])
def test_duplicate_recordings_round_trip_with_relative_paths(tmp_path, world, fmt):
    db = ProjectDatabase.create(tmp_path / "world.hawkears", "World", scope="global")
    root = tmp_path / "audio"
    root.mkdir()
    db.project.set_recording_scope(root, recurse=True)
    item = db.species.ensure_catalog_species(
        next(d for d in world if d.species_code == "eurgol")
    )
    paths = [root / "north" / "dawn.wav", root / "south" / "dawn.wav"]
    for index, path in enumerate(paths):
        path.parent.mkdir()
        path.touch()
        recording = db.recordings.add(path)
        db.detections.create_manual(
            recording.id, item.id, index * 1000, index * 1000 + 500
        )
    folder = tmp_path / "export"
    export(db, folder, "alt_code", fmt, run=None)
    result = parse_hawkears_output(folder, paths, world, recording_root=root)
    assert {(hit.recording_path, hit.start_seconds) for hit in result.detections} == {
        (paths[0], 0),
        (paths[1], 1),
    }


def test_review_bounds_guard_and_draft_preservation(
    project, app, tmp_path, monkeypatch
):
    window = MainWindow(class_catalog=[], application_paths=ApplicationPaths(tmp_path))
    page = window.review_page
    view = page.spectrogram
    monkeypatch.setattr(window, "_remember_project", lambda path: None)
    monkeypatch.setattr(view, "_start_load", lambda request: None)
    try:
        window._activate_project("World", database=project)
        window._review_ready(ReviewPosition(1, 1, 1, None), True)
        view._data = _review_context()
        page.incorrect_button.click()
        page.correction.setEditText("BN-2922")
        page.notes.setPlainText("Draft — check species")

        # Bypass the drag handler to exercise both save guards.
        original = project.detections.get(1)
        monkeypatch.setattr(view, "selection_bounds", lambda: (3.6, 4.0, 300, 900))
        monkeypatch.setattr(
            QDialog, "exec", lambda self: pytest.fail("Invalid selection")
        )
        window._add_manual_detection()
        window._apply_detection_bounds(1, 2000, 3501, 300, 900)
        assert project.detections.get(1) == original
        assert len(project.detections.list_results()) == 1

        monkeypatch.setattr(view, "selection_bounds", lambda: (2.0, 3.5, 300, 900))
        page._apply_bounds()
        updated = project.detections.get(1)
        assert updated.original == original.original
        assert (updated.current.start_ms, updated.current.end_ms) == (2000, 3500)
        assert (view._detection_start, view._detection_end) == (2.0, 3.5)
        assert view._frequency_bounds == (300, 900)
        assert page.incorrect_button.isChecked()
        assert page.correction.currentText() == "BN-2922"
        assert page.notes.toPlainText() == "Draft — check species"
        assert page.save_stop_button.isEnabled()
        assert project.detections.get_result(1).review_verdict is None
        page.save_stop_button.click()
        saved = project.detections.get_result(1)
        assert saved.birdnet_id == "BN-2922"
        assert saved.review_notes == "Draft — check species"
        assert (saved.start_ms, saved.end_ms) == (2000, 3500)
    finally:
        window.close()
        app.processEvents()
