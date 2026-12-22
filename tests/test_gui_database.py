import json
import os
import sqlite3
from contextlib import closing
from pathlib import Path
from threading import Event

import pytest

from hawkears.gui.database import InvalidProjectError, ProjectDatabase
from hawkears.gui.database.connection import connect
from hawkears.gui.database.records import (
    ReviewVerdict,
    SpeciesDefinition,
    SpeciesSource,
)
from hawkears.gui.database.result_queries import ResultQuery, ResultsPager, ReviewSequence
from hawkears.gui.database.schema import schema_version


def create_project(tmp_path: Path) -> ProjectDatabase:
    return ProjectDatabase.create(tmp_path / "survey.hawkears", "Wetland Survey")


def test_results_paging_tracks_committed_changes(tmp_path: Path):
    database = create_project(tmp_path)
    species = database.species.add("Marsh Wren")
    recording = database.recordings.add(tmp_path / "dawn.wav")
    run_id = database.analysis.create_run(
        "test", {}, species_ids=[species.id], recording_ids=[recording.id]
    )
    item_id = database.analysis.item_ids(run_id)[recording.id]

    def add(index):
        return database.detections.create_inferred(
            recording.id, item_id, species.id, index * 1000, (index + 1) * 1000, 0.9
        ).id

    ids = [add(index) for index in range(3)]
    query = ResultQuery(run_id=run_id, review_state="unreviewed")
    with closing(ResultsPager()) as pager:
        def check_page(offset, expected_offset, total, expected_ids):
            page = pager.fetch(database.path, query, 2, offset, Event())
            assert (page.offset, page.total) == (expected_offset, total)
            assert [row.detection_id for row in page.detections] == expected_ids

        check_page(0, 0, 3, ids[:2])
        ids.extend([add(3), add(4)])
        check_page(2, 2, 5, ids[2:4])
        check_page(4, 4, 5, ids[4:])
        check_page(2, 2, 5, ids[2:4])
        for detection_id in ids[:4]:
            database.detections.set_review(detection_id, ReviewVerdict.CORRECT)
        check_page(4, 0, 1, ids[4:])


def test_create_and_open_project(tmp_path: Path):
    database = create_project(tmp_path)

    assert database.path.is_file()
    assert database.project.get().name == "Wetland Survey"
    assert schema_version(database.path) == 24
    assert ProjectDatabase.is_project(database.path)

    reopened = ProjectDatabase.open(database.path)
    assert reopened.project.get().name == "Wetland Survey"

    connection = connect(database.path, readonly=True)
    try:
        analysis_run_columns = {
            row["name"] for row in connection.execute("PRAGMA table_info(analysis_run)")
        }
        detection_indexes = {
            row["name"] for row in connection.execute("PRAGMA index_list(detection)")
        }
    finally:
        connection.close()
    assert {"process_id", "process_started_at"} <= analysis_run_columns
    assert "detection_current_revision_idx" in detection_indexes


@pytest.mark.parametrize(
    "filename",
    (
        "survey #1.hawkears",
        "survey %23.hawkears",
        pytest.param(
            "survey ?1.hawkears",
            marks=pytest.mark.skipif(
                os.name == "nt",
                reason="Question marks are not valid in Windows filenames.",
            ),
        ),
    ),
)
def test_readonly_connection_encodes_special_characters_in_path(
    tmp_path: Path, filename: str
):
    database = ProjectDatabase.create(tmp_path / filename, "Special path")

    connection = connect(database.path, readonly=True)
    try:
        assert connection.execute("SELECT name FROM project").fetchone()["name"] == (
            "Special path"
        )
        with pytest.raises(sqlite3.OperationalError):
            connection.execute("UPDATE project SET name = 'Changed'")
    finally:
        connection.close()

    assert database.project.get().name == "Special path"


def test_existing_project_adds_current_revision_index_on_upgrade(tmp_path: Path):
    database = create_project(tmp_path)
    connection = connect(database.path)
    try:
        connection.execute("DROP INDEX detection_current_revision_idx")
        connection.execute("DELETE FROM schema_migration WHERE version = 22")
        connection.commit()
    finally:
        connection.close()

    ProjectDatabase.open(database.path)

    assert schema_version(database.path) == 24
    connection = connect(database.path, readonly=True)
    try:
        indexes = {
            row["name"] for row in connection.execute("PRAGMA index_list(detection)")
        }
    finally:
        connection.close()
    assert "detection_current_revision_idx" in indexes


@pytest.mark.parametrize("missing_current", (False, True))
def test_upgrade_ignores_obsolete_migration_resource(
    tmp_path, monkeypatch, missing_current
):
    from hawkears.gui.database import schema
    from hawkears.gui.database.errors import MigrationError

    with monkeypatch.context() as old_schema:
        old_schema.setattr(schema, "LATEST_SCHEMA_VERSION", 21)
        database = create_project(tmp_path)

    resources = tmp_path / "migrations"
    resources.mkdir()
    # The old installer left this file alongside the current migration 022.
    (resources / "022_analysis_run_process.sql").write_text(
        "ALTER TABLE analysis_run ADD COLUMN process_id INTEGER;",
        encoding="utf-8",
    )
    for resource in schema.files("hawkears.gui.database.migrations").iterdir():
        if resource.name.endswith(".sql") and not (
            missing_current and resource.name == schema.MIGRATION_NAMES[21]
        ):
            (resources / resource.name).write_text(
                resource.read_text(encoding="utf-8"), encoding="utf-8"
            )
    monkeypatch.setattr(schema, "files", lambda package: resources)

    if missing_current:
        with pytest.raises(MigrationError, match="Missing database migration 22"):
            ProjectDatabase.open(database.path)
        assert schema_version(database.path) == 21
        return

    ProjectDatabase.open(database.path)
    ProjectDatabase.open(database.path)
    assert database.project.get().name == "Wetland Survey"
    assert schema_version(database.path) == schema.LATEST_SCHEMA_VERSION
    connection = connect(database.path, readonly=True)
    try:
        assert connection.execute(
            "SELECT name FROM schema_migration WHERE version = 22"
        ).fetchone()["name"] == "022_detection_current_revision_index.sql"
        assert "detection_current_revision_idx" in {
            row["name"] for row in connection.execute("PRAGMA index_list(detection)")
        }
    finally:
        connection.close()


def test_nullable_score_migration_preserves_detection_relationships(
    tmp_path, monkeypatch
):
    from hawkears.gui.database import schema

    with monkeypatch.context() as old_schema:
        old_schema.setattr(schema, "LATEST_SCHEMA_VERSION", 22)
        database = create_project(tmp_path)
    species = database.species.add("Marsh Wren")
    recording = database.recordings.add(tmp_path / "bird.wav")
    run = database.analysis.create_run(
        "test", {}, species_ids=[species.id], recording_ids=[recording.id]
    )
    item = database.analysis.item_ids(run)[recording.id]
    detection = database.detections.create_inferred(
        recording.id, item, species.id, 0, 3000, 0.9
    )
    database.detections.revise(detection.id, start_ms=100, notes="Adjusted")
    database.detections.set_review(
        detection.id, ReviewVerdict.CORRECT, notes="Confirmed"
    )
    queue = database.review_queues.create(
        "Review",
        run,
        species.id,
        min_score=0,
        max_per_recording=10,
        min_spacing_ms=0,
        ordering="score",
    )
    batch = database.imports.create_batch("hawkears-cli")
    database.detections.create_cli_imported_many(
        batch,
        [
            (
                recording.id,
                item,
                species.id,
                4000,
                7000,
                0.8,
                "scores.csv",
                2,
                "bird",
                "MAWR",
                "4",
                "7",
                "0.8",
            )
        ],
    )
    before = database.detections.get(detection.id)
    history = database.detections.revisions(detection.id)
    result = database.detections.get_result(detection.id)
    ProjectDatabase.open(database.path)
    assert schema_version(database.path) == 24
    assert database.detections.get(detection.id) == before
    assert database.detections.revisions(detection.id) == history
    assert database.detections.get_result(detection.id) == result
    assert database.review_queues.detection_ids(queue) == [detection.id]
    connection = connect(database.path)
    try:
        assert list(connection.execute("PRAGMA foreign_key_check")) == []
        assert (
            connection.execute(
                "SELECT count(*) FROM imported_analysis_detection"
            ).fetchone()[0]
            == 1
        )
        assert connection.execute("PRAGMA foreign_keys").fetchone()[0] == 1
        with pytest.raises(sqlite3.IntegrityError, match="analysis item belongs"):
            connection.execute(
                "INSERT INTO detection(recording_id, analysis_item_id, source) VALUES (?, 9999, 'inference')",
                (recording.id,),
            )
    finally:
        connection.close()
    database.detections.create_cli_imported_many(
        batch,
        [
            (
                recording.id,
                item,
                species.id,
                8000,
                10000,
                None,
                "scores.csv",
                3,
                "bird",
                "MAWR",
                "8",
                "10",
                "",
            )
        ],
    )
    assert any(row.score is None for row in database.detections.list_results(run))


def test_rejects_non_project_database(tmp_path: Path):
    path = tmp_path / "unrelated.sqlite"
    connection = sqlite3.connect(path)
    connection.execute("CREATE TABLE something_else(id INTEGER PRIMARY KEY)")
    connection.close()

    assert not ProjectDatabase.is_project(path)
    with pytest.raises(InvalidProjectError):
        ProjectDatabase.open(path)


def test_detection_rebuild_rolls_back_when_relationship_check_fails(
    tmp_path, monkeypatch
):
    from hawkears.gui.database import schema
    from hawkears.gui.database.errors import MigrationError

    with monkeypatch.context() as old_schema:
        old_schema.setattr(schema, "LATEST_SCHEMA_VERSION", 22)
        database = create_project(tmp_path)
    connection = connect(database.path)
    try:
        connection.execute("PRAGMA foreign_keys = OFF")
        connection.execute(
            "INSERT INTO review(detection_id, verdict) VALUES (9999, 'correct')"
        )
        connection.commit()
    finally:
        connection.close()
    with pytest.raises(MigrationError, match="Invalid relationships"):
        schema.migrate(database.path)
    connection = connect(database.path, readonly=True)
    try:
        assert (
            connection.execute("SELECT max(version) FROM schema_migration").fetchone()[
                0
            ]
            == 22
        )
        definition = connection.execute(
            "SELECT sql FROM sqlite_master WHERE name = 'detection'"
        ).fetchone()[0]
        assert "score IS NOT NULL" in definition
        assert (
            connection.execute("SELECT detection_id FROM review").fetchone()[0] == 9999
        )
        assert (
            connection.execute(
                "SELECT count(*) FROM sqlite_master WHERE name = 'detection_new'"
            ).fetchone()[0]
            == 0
        )
    finally:
        connection.close()


def test_species_recordings_and_project_scope(tmp_path: Path):
    database = create_project(tmp_path)
    yellowthroat = database.species.add(
        "Common Yellowthroat",
        source=SpeciesSource.HAWKEARS,
        canonical_key="hawkears:COYE",
        scientific_name="Geothlypis trichas",
        species_code="COYE",
    )
    marsh_wren = database.species.add("Marsh Wren")
    database.species.set_project_species([yellowthroat.id, marsh_wren.id])

    audio_path = tmp_path / "audio" / "marsh.wav"
    audio_path.parent.mkdir()
    audio_path.write_bytes(b"test fixture")
    recording = database.recordings.add(
        audio_path,
        duration_ms=60_000,
        sample_rate=48_000,
        channels=1,
        region_code="CA-ON",
    )

    assert [item.common_name for item in database.species.list_project_species()] == [
        "Common Yellowthroat",
        "Marsh Wren",
    ]
    assert recording.path_type.value == "project_relative"
    assert recording.resolved_path(database.path) == audio_path


def test_project_recording_directory_and_recurse_setting(tmp_path: Path):
    database = create_project(tmp_path)
    recording_directory = tmp_path / "audio"
    recording_directory.mkdir()

    project = database.project.set_recording_scope(recording_directory, recurse=True)

    assert project.recording_directory == "audio"
    assert project.recording_path_type is not None
    assert project.recording_path_type.value == "project_relative"
    assert project.resolved_recording_directory(database.path) == recording_directory
    assert project.recurse

    cleared = database.project.set_recording_scope(None, recurse=False)
    assert cleared.recording_directory is None
    assert cleared.recording_path_type is None
    assert not cleared.recurse


def test_project_analysis_settings_are_persisted(tmp_path: Path):
    database = create_project(tmp_path)
    settings = {
        "scope": "canada",
        "min_score": 0.65,
        "max_models": 8,
        "num_threads": 3,
        "segment_len": 3.0,
        "location": {
            "mode": "region",
            "region_code": "CA-ON-OT",
        },
    }

    project = database.project.set_analysis_settings(settings)

    assert json.loads(project.analysis_settings_json) == settings
    assert (
        json.loads(
            ProjectDatabase.open(database.path).project.get().analysis_settings_json
        )
        == settings
    )


def test_analysis_run_settings_are_retrieved_from_run_snapshot(tmp_path: Path):
    database = create_project(tmp_path)
    species = database.species.add("Common Nighthawk")
    recording = database.recordings.add(tmp_path / "night.wav")
    run_id = database.analysis.create_run(
        "2.3.0",
        {"min_score": 0.72},
        species_ids=[species.id],
        recording_ids=[recording.id],
    )

    assert database.analysis.settings(run_id) == {"scope": "canada", "min_score": 0.72}


def test_analysis_run_can_be_renamed_and_restored_to_default(tmp_path: Path):
    database = create_project(tmp_path)
    run_id = database.analysis.create_run("2.3.0", {}, species_ids=[], recording_ids=[])

    database.analysis.rename_run(run_id, "  Spring migration  ")
    assert database.analysis.list_runs()[0].name == "Spring migration"

    database.analysis.rename_run(run_id, "  ")
    assert database.analysis.list_runs()[0].name is None

    with pytest.raises(ValueError, match="does not exist"):
        database.analysis.rename_run(run_id + 1, "Missing")


def test_run_summary_preserves_failure_and_import_resume_eligibility(tmp_path: Path):
    database = create_project(tmp_path)
    recordings = [database.recordings.add(tmp_path / f"{i}.wav") for i in range(2)]
    run_id = database.analysis.create_run(
        "test",
        {"min_score": 0.7},
        species_ids=[],
        recording_ids=[recording.id for recording in recordings],
    )
    item_id = database.analysis.item_ids(run_id)[recordings[0].id]
    database.analysis.set_item_status(item_id, "completed")
    database.analysis.set_run_status(
        run_id, "failed", error_message="Cannot load 1.wav"
    )
    run = database.analysis.list_runs()[0]
    assert (run.completed_recordings, run.total_recordings) == (1, 2)
    assert run.resumable
    assert run.error_message == "Cannot load 1.wav"
    assert json.loads(run.settings_json) == {"scope": "canada", "min_score": 0.7}
    batch_id = database.imports.create_batch("hawkears")
    database.analysis.link_import(run_id, batch_id)
    assert database.analysis.list_runs()[0].imported
    assert not database.analysis.list_runs()[0].resumable


def test_analysis_run_can_be_deleted_but_not_while_running(tmp_path: Path):
    database = create_project(tmp_path)
    recording = database.recordings.add(tmp_path / "night.wav")
    run_id = database.analysis.create_run(
        "2.3.0", {}, species_ids=[], recording_ids=[recording.id]
    )

    database.analysis.delete_run(run_id)
    assert database.analysis.list_runs() == []
    connection = connect(database.path, readonly=True)
    try:
        assert (
            connection.execute("SELECT count(*) FROM analysis_item").fetchone()[0] == 0
        )
    finally:
        connection.close()

    with pytest.raises(LookupError, match="does not exist"):
        database.analysis.delete_run(run_id)

    running_id = database.analysis.create_run(
        "2.3.0", {}, species_ids=[], recording_ids=[]
    )
    database.analysis.set_run_status(running_id, "running")
    with pytest.raises(ValueError, match="running analysis run"):
        database.analysis.delete_run(running_id)


def test_project_species_can_be_replaced_from_supported_catalog(tmp_path: Path):
    database = create_project(tmp_path)
    definitions = [
        SpeciesDefinition(
            canonical_key="hawkears:MAWR",
            class_name="Marsh Wren",
            common_name="Marsh Wren",
            scientific_name="Cistothorus palustris",
            species_code="MAWR",
            ebird_code="marwre",
            model_class_index=10,
        ),
        SpeciesDefinition(
            canonical_key="hawkears:SWSP",
            class_name="Swamp Sparrow",
            common_name="Swamp Sparrow",
            scientific_name="Melospiza georgiana",
            species_code="SWSP",
            ebird_code="swaspa",
            model_class_index=20,
        ),
    ]

    database.species.set_project_species_from_catalog(definitions)
    assert [
        species.common_name for species in database.species.list_project_species()
    ] == [
        "Marsh Wren",
        "Swamp Sparrow",
    ]

    database.species.set_project_species_from_catalog(definitions[1:])
    selected = database.species.list_project_species()
    assert [species.common_name for species in selected] == ["Swamp Sparrow"]
    assert selected[0].model_class_index == 20


def test_manual_detection_preserves_revision_history(tmp_path: Path):
    database = create_project(tmp_path)
    first_species = database.species.add("Common Yellowthroat")
    corrected_species = database.species.add("Marsh Wren")
    recording = database.recordings.add(
        tmp_path / "marsh.wav",
        duration_ms=60_000,
        sample_rate=48_000,
    )

    detection = database.detections.create_manual(
        recording.id,
        first_species.id,
        10_000,
        13_000,
        frequency_bounds=(1_500, 5_000),
        created_by="tester",
    )
    revised = database.detections.revise(
        detection.id,
        species_id=corrected_species.id,
        start_ms=9_800,
        end_ms=13_200,
        frequency_bounds=(1_200, 5_500),
        notes="Adjusted to the visible call.",
        created_by="reviewer",
    )
    cleared = database.detections.revise(
        detection.id,
        frequency_bounds=None,
        notes="Use a time-only selection.",
    )

    assert revised.original.species_id == first_species.id
    assert revised.current.species_id == corrected_species.id
    assert revised.original.start_ms == 10_000
    assert revised.current.start_ms == 9_800
    assert revised.current.low_frequency_hz == 1_200
    assert cleared.original.low_frequency_hz == 1_500
    assert cleared.current.low_frequency_hz is None
    assert [
        revision.revision_number
        for revision in database.detections.revisions(detection.id)
    ] == [
        1,
        2,
        3,
    ]
    report = database.detections.report_summary()
    assert report.detection_count == 1
    assert report.correction_count == 1
    assert report.species[0].species_name == "Marsh Wren"
    assert report.species[0].needs_review_count == 1


def test_detection_validation_is_transactional(tmp_path: Path):
    database = create_project(tmp_path)
    species = database.species.add("Marsh Wren")
    recording = database.recordings.add(
        tmp_path / "marsh.wav",
        duration_ms=20_000,
        sample_rate=16_000,
    )
    detection = database.detections.create_manual(
        recording.id, species.id, 1_000, 2_000
    )

    with pytest.raises(ValueError, match="Nyquist"):
        database.detections.revise(detection.id, frequency_bounds=(1_000, 9_000))

    assert len(database.detections.revisions(detection.id)) == 1
    assert database.detections.get(detection.id).current.revision_number == 1


def test_analysis_import_and_review_provenance(tmp_path: Path):
    database = create_project(tmp_path)
    species = database.species.add("Marsh Wren")
    extra_species = database.species.add("Swamp Sparrow")
    recording = database.recordings.add(
        tmp_path / "marsh.wav", duration_ms=60_000, sample_rate=48_000
    )
    run_id = database.analysis.create_run(
        "1.0.0",
        {"min_score": 0.5},
        species_ids=[species.id],
        recording_ids=[recording.id],
        model_version="canada-v1",
    )

    connection = connect(database.path, readonly=True)
    try:
        item_id = connection.execute(
            "SELECT id FROM analysis_item WHERE analysis_run_id = ?", (run_id,)
        ).fetchone()[0]
    finally:
        connection.close()
    inferred = database.detections.create_inferred(
        recording.id, item_id, species.id, 2_000, 5_000, 0.87
    )
    database.detections.set_review(
        inferred.id,
        ReviewVerdict.CORRECT,
        notes="Clear call and matching song pattern.",
        reviewer="tester",
    )
    database.detections.add_additional_species(inferred.id, extra_species.id)

    batch_id = database.imports.create_batch(
        "birdnet",
        source_path=tmp_path / "birdnet.csv",
        model_version="example",
    )
    imported = database.detections.create_imported(
        recording.id,
        batch_id,
        species.id,
        10_000,
        13_000,
        score=0.72,
        raw_species="Marsh Wren",
        raw_start="10.0",
        raw_end="13.0",
        raw_score="0.72",
        raw_data_json=json.dumps({"source": "fixture"}),
        source_row=2,
    )

    connection = connect(database.path, readonly=True)
    try:
        review = connection.execute(
            "SELECT verdict FROM review WHERE detection_id = ?", (inferred.id,)
        ).fetchone()
        additional = connection.execute(
            "SELECT species_id FROM detection_additional_species WHERE detection_id = ?",
            (inferred.id,),
        ).fetchone()
        raw = connection.execute(
            "SELECT * FROM import_detection WHERE detection_id = ?", (imported.id,)
        ).fetchone()
    finally:
        connection.close()

    assert review["verdict"] == "correct"
    assert additional["species_id"] == extra_species.id
    result = next(
        item
        for item in database.detections.list_results()
        if item.detection_id == inferred.id
    )
    assert result.review_verdict is ReviewVerdict.CORRECT
    assert result.review_notes == "Clear call and matching song pattern."
    assert raw["raw_species"] == "Marsh Wren"
    assert json.loads(raw["raw_data_json"]) == {"source": "fixture"}

    report = database.detections.report_summary()
    assert report.detection_count == 2
    assert report.species[0].detection_seconds == 6.0
    assert report.reviewed_count == 1
    assert report.correct_count == 1
    assert report.additional_annotation_count == 1
    assert report.species[0].needs_review_count == 1

    run_report = database.detections.report_summary(run_id)
    assert run_report.detection_count == 1
    assert run_report.species[0].detection_seconds == 3.0
    assert run_report.reviewed_count == 1
    assert run_report.additional_annotation_count == 1


def test_bulk_inference_detection_creation(tmp_path: Path):
    database = create_project(tmp_path)
    species = database.species.add("Marsh Wren")
    undetected_species = database.species.add("Swamp Sparrow")
    recording = database.recordings.add(tmp_path / "marsh.wav")
    run_id = database.analysis.create_run(
        "2.3.0",
        {
            "location": {
                "mode": "coordinates",
                "latitude": 45.4215,
                "longitude": -75.6972,
                "region_code": "CA-ON-OT",
                "date_mode": "specific",
                "date": "2026-05-18",
            }
        },
        species_ids=[species.id, undetected_species.id],
        recording_ids=[recording.id],
        recording_metadata={
            recording.id: {
                "recorded_at": "2015-07-12",
                "latitude": 49.5,
                "longitude": -119.5,
            }
        },
    )
    item_id = database.analysis.item_ids(run_id)[recording.id]

    count = database.detections.create_inferred_many(
        [
            (recording.id, item_id, species.id, 2_000, 5_000, 0.87),
            (recording.id, item_id, species.id, 8_000, 11_000, 0.72),
        ]
    )
    database.analysis.set_item_status(item_id, "completed")

    assert count == 2
    runs = database.analysis.list_runs()
    assert [(run.id, run.detection_count) for run in runs] == [(run_id, 2)]
    assert runs[0].completed_recordings == 1
    assert runs[0].total_recordings == 1
    results = database.detections.list_results(run_id)
    assert [result.species_name for result in results] == ["Marsh Wren"] * 2
    assert database.detections.get_result(results[0].detection_id) == results[0]
    assert results[0].recording_name == "marsh.wav"
    assert results[0].recorded_at == "2015-07-12"
    assert results[0].region_code == "CA-ON-OT"
    assert results[0].latitude == 49.5
    assert results[0].review_verdict is None
    processing = database.analysis.species_processing_summary(run_id)
    assert [item.species_name for item in processing] == [
        "Marsh Wren",
        "Swamp Sparrow",
    ]
    assert processing[0].recordings_analyzed == 1
    assert processing[0].recordings_detected == 1
    assert processing[0].detection_count == 2
    assert processing[0].detection_seconds == 6.0
    assert processing[1].recordings_analyzed == 1
    assert processing[1].recordings_detected == 0
    assert processing[1].detection_seconds == 0.0
    assert processing[1].recordings_not_detected == 1
    connection = connect(database.path, readonly=True)
    try:
        assert connection.execute("SELECT count(*) FROM detection").fetchone()[0] == 2
        assert (
            connection.execute("SELECT count(*) FROM detection_revision").fetchone()[0]
            == 2
        )
    finally:
        connection.close()


def test_validated_reports_include_confirmed_corrections(tmp_path: Path):
    database = create_project(tmp_path)
    predicted = database.species.add(
        "Alder Flycatcher",
        species_code="ALFL",
        scientific_name="Empidonax alnorum",
    )
    corrected = database.species.add(
        "Common Nighthawk",
        species_code="CONI",
        scientific_name="Chordeiles minor",
    )
    first_recording = database.recordings.add(tmp_path / "first.mp3")
    second_recording = database.recordings.add(tmp_path / "second.mp3")
    run_id = database.analysis.create_run(
        "2.3.0",
        {"min_score": 0.6},
        species_ids=[predicted.id, corrected.id],
        recording_ids=[first_recording.id, second_recording.id],
        recording_metadata={
            first_recording.id: {
                "recorded_at": "2025-06-01T04:00:00",
                "region_code": "CA-BC-CO",
                "location_name": "Central Okanagan",
            },
            second_recording.id: {
                "recorded_at": "2025-06-01T05:00:00",
                "region_code": "CA-BC-CO",
                "location_name": "Central Okanagan",
            },
        },
    )
    item_ids = database.analysis.item_ids(run_id)
    accepted = database.detections.create_inferred(
        first_recording.id,
        item_ids[first_recording.id],
        corrected.id,
        2_000,
        5_000,
        0.91,
    )
    correction = database.detections.create_inferred(
        second_recording.id,
        item_ids[second_recording.id],
        predicted.id,
        8_000,
        12_000,
        0.74,
    )
    rejected = database.detections.create_inferred(
        second_recording.id,
        item_ids[second_recording.id],
        predicted.id,
        20_000,
        22_000,
        0.72,
    )
    database.detections.set_review(accepted.id, ReviewVerdict.CORRECT)
    database.detections.revise(correction.id, species_id=corrected.id)
    database.detections.set_review(correction.id, ReviewVerdict.INCORRECT)
    database.detections.set_review(rejected.id, ReviewVerdict.INCORRECT)

    species_report = database.detections.validated_report("species", run_id)
    nighthawk = next(row for row in species_report.rows if row[0] == "Common Nighthawk")
    assert nighthawk == (
        "Common Nighthawk",
        "CONI",
        "Chordeiles minor",
        2,
        2,
        0,
        0,
        7.0,
    )

    presence = database.detections.validated_report("recording", run_id)
    assert len(presence.rows) == 2
    assert {row[0] for row in presence.rows} == {"first.mp3", "second.mp3"}
    assert {row[5] for row in presence.rows} == {"Central Okanagan"}
    assert {row[1:4] for row in presence.rows} == {
        ("Common Nighthawk", "CONI", "Chordeiles minor")
    }

    date_location = database.detections.validated_report("date_location", run_id)
    assert date_location.rows == (
        (
            "2025-06-01",
            "Central Okanagan",
            "Common Nighthawk",
            "CONI",
            "Chordeiles minor",
            2,
            2,
            7.0,
        ),
    )

    accuracy = database.detections.validated_report("score_accuracy", run_id)
    assert sum(row[4] for row in accuracy.rows) == 3
    assert {row[0] for row in accuracy.rows} == {"Alder Flycatcher", "Common Nighthawk"}

    first = database.detections.validated_report("first_detection", run_id)
    assert first.rows == (
        (
            "Common Nighthawk",
            "CONI",
            "Chordeiles minor",
            "2025-06-01",
            "Central Okanagan",
            "first.mp3",
            2.0,
            0.91,
        ),
    )

    all_reviews = database.detections.reviewed_detection_export(run_id=run_id)
    assert len(all_reviews.rows) == 3
    columns = {name: index for index, name in enumerate(all_reviews.columns)}
    correction_row = next(
        row for row in all_reviews.rows if row[columns["detection_id"]] == correction.id
    )
    assert correction_row[columns["review_outcome"]] == "accepted"
    assert correction_row[columns["review_verdict"]] == "incorrect"
    assert correction_row[columns["original_species"]] == "Alder Flycatcher"
    assert correction_row[columns["original_species_code"]] == "ALFL"
    assert correction_row[columns["original_scientific_name"]] == "Empidonax alnorum"
    assert correction_row[columns["current_species"]] == "Common Nighthawk"
    assert correction_row[columns["current_species_code"]] == "CONI"
    assert correction_row[columns["current_scientific_name"]] == "Chordeiles minor"
    assert correction_row[columns["species_corrected"]] == 1
    assert correction_row[columns["original_start_seconds"]] == 8.0

    accepted_reviews = database.detections.reviewed_detection_export(
        run_id=run_id, outcome="accepted", species_id=corrected.id
    )
    assert len(accepted_reviews.rows) == 2
    rejected_reviews = database.detections.reviewed_detection_export(
        run_id=run_id, outcome="rejected"
    )
    assert [row[0] for row in rejected_reviews.rows] == [rejected.id]

    queue_id = database.review_queues.create(
        "Nighthawk export",
        run_id,
        corrected.id,
        min_score=0.6,
        max_per_recording=10,
        min_spacing_ms=0,
        ordering="chronological",
    )
    queue_reviews = database.detections.reviewed_detection_export(queue_id=queue_id)
    assert {row[0] for row in queue_reviews.rows} == {accepted.id, correction.id}
    for species_id in (None, corrected.id, predicted.id):
        filters = {
            "run_id": run_id,
            "queue_id": queue_id,
            "species_id": species_id,
            "outcome": "not_rejected",
        }
        rows = database.detections.detection_export(**filters).rows
        assert database.detections.export_counts(**filters) == (len(rows), None)


def test_label_export_applies_current_reviews_and_preserves_originals(tmp_path: Path):
    database = create_project(tmp_path)
    predicted = database.species.add("Alder Flycatcher", species_code="ALFL")
    corrected = database.species.add(
        "Common Nighthawk",
        scientific_name="Chordeiles minor",
        species_code="CONI",
        ebird_code="comnig",
    )
    additional = database.species.add("Common Yellowthroat", species_code="COYE")
    recording = database.recordings.add(tmp_path / "night.wav", sample_rate=16_000)
    run_id = database.analysis.create_run(
        "2.3.0",
        {"min_score": 0.6},
        species_ids=[predicted.id, corrected.id],
        recording_ids=[recording.id],
    )
    item_id = database.analysis.item_ids(run_id)[recording.id]

    accepted = database.detections.create_inferred(
        recording.id, item_id, corrected.id, 1_000, 4_000, 0.91
    )
    correction = database.detections.create_inferred(
        recording.id, item_id, predicted.id, 5_000, 8_000, 0.74
    )
    rejected = database.detections.create_inferred(
        recording.id, item_id, predicted.id, 9_000, 12_000, 0.72
    )
    uncertain = database.detections.create_inferred(
        recording.id, item_id, predicted.id, 13_000, 16_000, 0.68
    )
    unreviewed = database.detections.create_inferred(
        recording.id, item_id, predicted.id, 17_000, 20_000, 0.66
    )
    database.detections.set_review(accepted.id, ReviewVerdict.CORRECT)
    database.detections.revise(
        correction.id,
        species_id=corrected.id,
        start_ms=4_900,
        frequency_bounds=(1_000, 7_000),
    )
    database.detections.set_review(correction.id, ReviewVerdict.INCORRECT)
    database.detections.set_review(rejected.id, ReviewVerdict.INCORRECT)
    database.detections.add_additional_species(rejected.id, additional.id)
    database.detections.set_review(uncertain.id, ReviewVerdict.UNCERTAIN)

    all_detections = database.detections.detection_export(run_id=run_id, outcome="all")
    all_columns = {name: index for index, name in enumerate(all_detections.columns)}
    assert {row[0] for row in all_detections.rows} == {
        accepted.id,
        correction.id,
        rejected.id,
        uncertain.id,
        unreviewed.id,
    }
    unreviewed_row = next(row for row in all_detections.rows if row[0] == unreviewed.id)
    assert unreviewed_row[all_columns["review_outcome"]] == "unreviewed"
    assert unreviewed_row[all_columns["review_verdict"]] is None
    reviewed_only = database.detections.detection_export(
        run_id=run_id, outcome="reviewed"
    )
    assert unreviewed.id not in {row[0] for row in reviewed_only.rows}
    uncertain_only = database.detections.detection_export(
        run_id=run_id, outcome="uncertain"
    )
    assert [row[0] for row in uncertain_only.rows] == [uncertain.id]

    current = database.detections.label_export(run_id=run_id)
    assert {(row.detection_id, row.species_name) for row in current} == {
        (accepted.id, "Common Nighthawk"),
        (correction.id, "Common Nighthawk"),
        (rejected.id, "Common Yellowthroat"),
        (uncertain.id, "Alder Flycatcher"),
        (unreviewed.id, "Alder Flycatcher"),
    }
    corrected_row = next(row for row in current if row.detection_id == correction.id)
    assert corrected_row.start_ms == 4_900
    assert corrected_row.score is None
    assert corrected_row.high_frequency_hz == 7_000
    additional_row = next(row for row in current if row.additional_species)
    assert additional_row.score is None

    # Both formats select the same primary detections for every shared preset.
    expected = {
        "not_rejected": {accepted.id, correction.id, uncertain.id, unreviewed.id},
        "accepted": {accepted.id, correction.id},
        "reviewed": {accepted.id, correction.id, rejected.id, uncertain.id},
        "unreviewed": {unreviewed.id},
        "uncertain": {uncertain.id},
        "rejected": {rejected.id},
        "all": {accepted.id, correction.id, rejected.id, uncertain.id, unreviewed.id},
    }
    for outcome, expected_ids in expected.items():
        csv_export = database.detections.detection_export(run_id=run_id, outcome=outcome)
        labels = database.detections.label_export(run_id=run_id, outcome=outcome)
        assert {row[0] for row in csv_export.rows} == expected_ids
        assert {
            row.detection_id for row in labels if not row.additional_species
        } == expected_ids
        extras = [row for row in labels if row.additional_species]
        assert len(extras) == (
            1 if outcome in {"not_rejected", "accepted", "reviewed", "all"} else 0
        )
        assert database.detections.export_counts(run_id=run_id, outcome=outcome) == (
            len(csv_export.rows), None
        )
        assert database.detections.export_counts(
            run_id=run_id, outcome=outcome, revision_mode="current"
        ) == (len({row.detection_id for row in labels}), len(labels))

    original = database.detections.label_export(
        run_id=run_id,
        revision_mode="original",
        include_unreviewed=False,
        include_uncertain=False,
        include_rejected=False,
        outcome="accepted",
    )
    assert {row.detection_id for row in original} == {
        accepted.id,
        correction.id,
        rejected.id,
        uncertain.id,
        unreviewed.id,
    }
    original_correction = next(
        row for row in original if row.detection_id == correction.id
    )
    assert original_correction.species_name == "Alder Flycatcher"
    assert original_correction.start_ms == 5_000
    assert original_correction.score == 0.74
    assert database.detections.export_counts(
        run_id=run_id, outcome="accepted", revision_mode="original"
    ) == (5, 5)


def test_review_queue_applies_score_spacing_and_recording_limit(tmp_path: Path):
    database = create_project(tmp_path)
    species = database.species.add("Common Nighthawk")
    recording = database.recordings.add(tmp_path / "night.mp3")
    run_id = database.analysis.create_run(
        "2.3.0",
        {"min_score": 0.5},
        species_ids=[species.id],
        recording_ids=[recording.id],
    )
    item_id = database.analysis.item_ids(run_id)[recording.id]
    database.detections.create_inferred_many(
        [
            (recording.id, item_id, species.id, 1_000, 4_000, 0.80),
            (recording.id, item_id, species.id, 12_000, 15_000, 0.90),
            (recording.id, item_id, species.id, 10_000, 13_000, 0.95),
            (recording.id, item_id, species.id, 20_000, 23_000, 0.40),
        ]
    )
    queue_id = database.review_queues.create(
        "Nighthawk priority",
        run_id,
        species.id,
        min_score=0.6,
        max_per_recording=2,
        min_spacing_ms=5_000,
        ordering="score",
    )

    detection_ids = database.review_queues.detection_ids(queue_id)
    assert len(detection_ids) == 2
    selected = [database.detections.get(item) for item in detection_ids]
    assert [item.score for item in selected] == [0.95, 0.80]
    queue_results, queue_states = database.detections.list_queue_results(queue_id)
    assert [item.score for item in queue_results] == [0.95, 0.80]
    assert queue_states == {item: "pending" for item in detection_ids}

    database.review_queues.set_review_order(queue_id, "chronological")
    chronological = [
        database.detections.get(item)
        for item in database.review_queues.detection_ids(queue_id)
    ]
    assert [item.score for item in chronological] == [0.80, 0.95]
    queue_results, _ = database.detections.list_queue_results(queue_id)
    assert [item.score for item in queue_results] == [0.80, 0.95]
    assert {item.id for item in chronological} == set(detection_ids)

    database.review_queues.set_review_order(queue_id, "queue")
    assert database.review_queues.detection_ids(queue_id) == detection_ids

    database.detections.set_review(detection_ids[0], ReviewVerdict.CORRECT)
    queue = database.review_queues.list_queues()[0]
    assert queue.name == "Nighthawk priority"
    assert queue.detection_count == 2
    assert queue.reviewed_count == 1
    assert queue.review_order == "queue"

    database.review_queues.delete(queue_id)
    assert database.review_queues.list_queues() == []
    assert (
        database.detections.get_result(detection_ids[0]).review_verdict
        is ReviewVerdict.CORRECT
    )
    assert database.detections.get(detection_ids[0]).id == detection_ids[0]
    with pytest.raises(LookupError):
        database.review_queues.delete(queue_id)


def test_stratified_review_queue_balances_score_bands_and_recordings(tmp_path: Path):
    database = create_project(tmp_path)
    species = database.species.add("Common Nighthawk")
    recordings = [
        database.recordings.add(tmp_path / f"night-{index}.mp3") for index in range(4)
    ]
    run_id = database.analysis.create_run(
        "2.3.0",
        {"min_score": 0.6},
        species_ids=[species.id],
        recording_ids=[recording.id for recording in recordings],
    )
    item_ids = database.analysis.item_ids(run_id)
    scores = (0.62, 0.72, 0.82, 0.92)
    database.detections.create_inferred_many(
        [
            (
                recording.id,
                item_ids[recording.id],
                species.id,
                score_index * 10_000,
                score_index * 10_000 + 3_000,
                score,
            )
            for recording in recordings
            for score_index, score in enumerate(scores)
        ]
    )

    queue_id = database.review_queues.create(
        "Score calibration",
        run_id,
        species.id,
        min_score=0.6,
        max_per_recording=2,
        min_spacing_ms=0,
        ordering="score_stratified",
        score_band_width=0.1,
        max_per_score_band=2,
    )

    selected = [
        database.detections.get(detection_id)
        for detection_id in database.review_queues.detection_ids(queue_id)
    ]
    assert len(selected) == 8
    assert sorted(int((detection.score - 0.6) / 0.1) for detection in selected) == [
        0,
        0,
        1,
        1,
        2,
        2,
        3,
        3,
    ]
    recording_counts = {
        recording.id: sum(
            detection.recording_id == recording.id for detection in selected
        )
        for recording in recordings
    }
    assert set(recording_counts.values()) == {2}
    summary = database.review_queues.list_queues()[0]
    assert summary.ordering == "score_stratified"
    assert summary.score_band_width == 0.1
    assert summary.max_per_score_band == 2


def test_location_date_review_queue_balances_metadata_groups(tmp_path: Path):
    database = create_project(tmp_path)
    species = database.species.add("Common Nighthawk")
    recordings = [
        database.recordings.add(tmp_path / f"site-{index}.mp3") for index in range(4)
    ]
    metadata = {
        recordings[0].id: {
            "recorded_at": "2025-06-01T04:00:00",
            "location_name": "Site A",
        },
        recordings[1].id: {
            "recorded_at": "2025-06-01T05:00:00",
            "location_name": "Site A",
        },
        recordings[2].id: {
            "recorded_at": "2025-06-02T04:00:00",
            "location_name": "Site A",
        },
        recordings[3].id: {
            "recorded_at": "2025-06-01T04:00:00",
            "location_name": "Site B",
        },
    }
    run_id = database.analysis.create_run(
        "2.3.0",
        {"min_score": 0.6},
        species_ids=[species.id],
        recording_ids=[recording.id for recording in recordings],
        recording_metadata=metadata,
    )
    item_ids = database.analysis.item_ids(run_id)
    database.detections.create_inferred_many(
        [
            (
                recording.id,
                item_ids[recording.id],
                species.id,
                score_index * 10_000,
                score_index * 10_000 + 3_000,
                score,
            )
            for recording in recordings
            for score_index, score in enumerate((0.95, 0.85, 0.75))
        ]
    )

    queue_id = database.review_queues.create(
        "Site-date coverage",
        run_id,
        species.id,
        min_score=0.6,
        max_per_recording=2,
        min_spacing_ms=0,
        ordering="location_date",
        max_per_location_date=2,
    )

    selected = [
        database.detections.get(detection_id)
        for detection_id in database.review_queues.detection_ids(queue_id)
    ]
    assert len(selected) == 6
    group_counts: dict[tuple[str, str], int] = {}
    for detection in selected:
        recording_metadata = metadata[detection.recording_id]
        group = (
            str(recording_metadata["location_name"]),
            str(recording_metadata["recorded_at"])[:10],
        )
        group_counts[group] = group_counts.get(group, 0) + 1
    assert group_counts == {
        ("Site A", "2025-06-01"): 2,
        ("Site A", "2025-06-02"): 2,
        ("Site B", "2025-06-01"): 2,
    }
    summary = database.review_queues.list_queues()[0]
    assert summary.ordering == "location_date"
    assert summary.max_per_location_date == 2


def test_random_review_queue_is_reproducible_and_respects_limits(tmp_path: Path):
    database = create_project(tmp_path)
    species = database.species.add("Common Nighthawk")
    recordings = [
        database.recordings.add(tmp_path / f"night-{index}.mp3") for index in range(3)
    ]
    run_id = database.analysis.create_run(
        "2.3.0",
        {"min_score": 0.6},
        species_ids=[species.id],
        recording_ids=[recording.id for recording in recordings],
    )
    item_ids = database.analysis.item_ids(run_id)
    database.detections.create_inferred_many(
        [
            (
                recording.id,
                item_ids[recording.id],
                species.id,
                start_ms,
                start_ms + 2_000,
                0.7 + index / 100,
            )
            for recording in recordings
            for index, start_ms in enumerate((0, 2_000, 10_000, 20_000))
        ]
    )

    def create_random_queue(name: str, seed: int) -> int:
        return database.review_queues.create(
            name,
            run_id,
            species.id,
            min_score=0.6,
            max_per_recording=2,
            min_spacing_ms=5_000,
            ordering="random",
            random_sample_size=5,
            random_seed=seed,
        )

    first = database.review_queues.detection_ids(create_random_queue("Random one", 42))
    repeated = database.review_queues.detection_ids(
        create_random_queue("Random two", 42)
    )
    different = database.review_queues.detection_ids(
        create_random_queue("Random three", 7)
    )

    assert first == repeated
    assert first != different
    assert len(first) == 5
    selected = [database.detections.get(detection_id) for detection_id in first]
    assert all(
        sum(item.recording_id == recording.id for item in selected) <= 2
        for recording in recordings
    )
    summary = database.review_queues.list_queues()[0]
    assert summary.ordering == "random"
    assert summary.random_sample_size == 5
    assert summary.random_seed == 7


def test_duration_ranked_queue_uses_unioned_time_and_chronological_order(
    tmp_path: Path,
):
    database = create_project(tmp_path)
    species = database.species.add("Common Nighthawk")
    recordings = [
        database.recordings.add(tmp_path / name)
        for name in ("short.mp3", "long.mp3", "overlap.mp3")
    ]
    run_id = database.analysis.create_run(
        "2.3.0",
        {"min_score": 0.6},
        species_ids=[species.id],
        recording_ids=[recording.id for recording in recordings],
    )
    item_ids = database.analysis.item_ids(run_id)
    intervals = {
        recordings[0].id: ((1_000, 5_000),),
        recordings[1].id: ((20_000, 26_000), (2_000, 7_000)),
        recordings[2].id: ((0, 8_000), (2_000, 9_000)),
    }
    database.detections.create_inferred_many(
        [
            (
                recording.id,
                item_ids[recording.id],
                species.id,
                start_ms,
                end_ms,
                0.8,
            )
            for recording in recordings
            for start_ms, end_ms in intervals[recording.id]
        ]
    )

    queue_id = database.review_queues.create(
        "Most detected time",
        run_id,
        species.id,
        min_score=0.6,
        max_per_recording=10,
        min_spacing_ms=0,
        ordering="duration_ranked",
    )

    selected = [
        database.detections.get(detection_id)
        for detection_id in database.review_queues.detection_ids(queue_id)
    ]
    assert [item.recording_id for item in selected] == [
        recordings[1].id,
        recordings[1].id,
        recordings[2].id,
        recordings[2].id,
        recordings[0].id,
    ]
    assert [item.current.start_ms for item in selected[:2]] == [2_000, 20_000]
    summary = database.review_queues.list_queues()[0]
    assert summary.ordering == "duration_ranked"


def test_recording_percentile_queue_samples_score_range_per_recording(
    tmp_path: Path,
):
    database = create_project(tmp_path)
    species = database.species.add("Common Nighthawk")
    recordings = [
        database.recordings.add(tmp_path / f"night-{index}.mp3") for index in range(2)
    ]
    run_id = database.analysis.create_run(
        "2.3.0",
        {"min_score": 0.6},
        species_ids=[species.id],
        recording_ids=[recording.id for recording in recordings],
    )
    item_ids = database.analysis.item_ids(run_id)
    scores = tuple(0.6 + index * 0.05 for index in range(9))
    database.detections.create_inferred_many(
        [
            (
                recording.id,
                item_ids[recording.id],
                species.id,
                index * 10_000,
                index * 10_000 + 2_000,
                score,
            )
            for recording in recordings
            for index, score in enumerate(scores)
        ]
    )

    queue_id = database.review_queues.create(
        "Within-recording calibration",
        run_id,
        species.id,
        min_score=0.6,
        max_per_recording=10,
        min_spacing_ms=0,
        ordering="recording_percentiles",
        percentile_points=5,
    )

    selected = [
        database.detections.get(detection_id)
        for detection_id in database.review_queues.detection_ids(queue_id)
    ]
    assert len(selected) == 10
    for recording in recordings:
        recording_scores = [
            round(float(item.score), 2)
            for item in selected
            if item.recording_id == recording.id
        ]
        assert recording_scores == [0.6, 0.7, 0.8, 0.9, 1.0]
    summary = database.review_queues.list_queues()[0]
    assert summary.ordering == "recording_percentiles"
    assert summary.percentile_points == 5


def test_diel_queue_samples_time_bins_and_uses_detection_offset(tmp_path: Path):
    database = create_project(tmp_path)
    species = database.species.add("Common Nighthawk")
    recordings = [
        database.recordings.add(tmp_path / name)
        for name in (
            "night.mp3",
            "dawn.mp3",
            "day.mp3",
            "site_20250601_190000.mp3",
            "unknown.mp3",
        )
    ]
    metadata = {
        recordings[0].id: {"recorded_at": "2025-06-01T01:00:00"},
        recordings[1].id: {"recorded_at": "2025-06-01T05:59:00"},
        recordings[2].id: {"recorded_at": "2025-06-01T13:00:00"},
    }
    run_id = database.analysis.create_run(
        "2.3.0",
        {"min_score": 0.6},
        species_ids=[species.id],
        recording_ids=[recording.id for recording in recordings],
        recording_metadata=metadata,
    )
    item_ids = database.analysis.item_ids(run_id)
    database.detections.create_inferred_many(
        [
            (
                recording.id,
                item_ids[recording.id],
                species.id,
                120_000 if recording is recordings[1] else 0,
                123_000 if recording is recordings[1] else 3_000,
                0.8,
            )
            for recording in recordings
        ]
    )

    queue_id = database.review_queues.create(
        "Time-of-day coverage",
        run_id,
        species.id,
        min_score=0.6,
        max_per_recording=10,
        min_spacing_ms=0,
        ordering="diel_bins",
        diel_bin_count=4,
        max_per_diel_bin=1,
    )

    selected = [
        database.detections.get(detection_id)
        for detection_id in database.review_queues.detection_ids(queue_id)
    ]
    assert [item.recording_id for item in selected] == [
        recordings[0].id,
        recordings[1].id,
        recordings[2].id,
        recordings[3].id,
    ]
    summary = database.review_queues.list_queues()[0]
    assert summary.ordering == "diel_bins"
    assert summary.diel_bin_count == 4
    assert summary.max_per_diel_bin == 1


def test_location_max_count_queue_chooses_one_recording_per_location(
    tmp_path: Path,
):
    database = create_project(tmp_path)
    species = database.species.add("Common Nighthawk")
    recordings = [
        database.recordings.add(tmp_path / f"site-{index}.mp3") for index in range(4)
    ]
    metadata = {
        recordings[0].id: {"location_name": "Site A"},
        recordings[1].id: {"location_name": "Site A"},
        recordings[2].id: {"location_name": "Site B"},
        recordings[3].id: {"location_name": "Site B"},
    }
    run_id = database.analysis.create_run(
        "2.3.0",
        {"min_score": 0.6},
        species_ids=[species.id],
        recording_ids=[recording.id for recording in recordings],
        recording_metadata=metadata,
    )
    item_ids = database.analysis.item_ids(run_id)
    counts = (2, 4, 3, 1)
    database.detections.create_inferred_many(
        [
            (
                recording.id,
                item_ids[recording.id],
                species.id,
                index * 10_000,
                index * 10_000 + 2_000,
                0.7 + index / 100,
            )
            for recording, count in zip(recordings, counts)
            for index in range(count)
        ]
    )

    queue_id = database.review_queues.create(
        "Most detections by location",
        run_id,
        species.id,
        min_score=0.6,
        max_per_recording=3,
        min_spacing_ms=0,
        ordering="location_max_count",
    )

    selected = [
        database.detections.get(detection_id)
        for detection_id in database.review_queues.detection_ids(queue_id)
    ]
    assert [item.recording_id for item in selected] == [
        recordings[1].id,
        recordings[1].id,
        recordings[1].id,
        recordings[2].id,
        recordings[2].id,
        recordings[2].id,
    ]
    assert [item.score for item in selected[:3]] == [0.73, 0.72, 0.71]
    assert database.review_queues.list_queues()[0].ordering == "location_max_count"


def test_location_max_score_sum_queue_uses_aggregate_confidence(tmp_path: Path):
    database = create_project(tmp_path)
    species = database.species.add("Common Nighthawk")
    recordings = [
        database.recordings.add(tmp_path / f"site-{index}.mp3") for index in range(4)
    ]
    metadata = {
        recordings[0].id: {"location_name": "Site A"},
        recordings[1].id: {"location_name": "Site A"},
        recordings[2].id: {"location_name": "Site B"},
        recordings[3].id: {"location_name": "Site B"},
    }
    run_id = database.analysis.create_run(
        "2.3.0",
        {"min_score": 0.6},
        species_ids=[species.id],
        recording_ids=[recording.id for recording in recordings],
        recording_metadata=metadata,
    )
    item_ids = database.analysis.item_ids(run_id)
    recording_scores = (
        (0.61, 0.61, 0.61, 0.61),
        (0.90, 0.90, 0.90),
        (0.70, 0.70),
        (0.95, 0.80),
    )
    database.detections.create_inferred_many(
        [
            (
                recording.id,
                item_ids[recording.id],
                species.id,
                index * 10_000,
                index * 10_000 + 2_000,
                score,
            )
            for recording, scores in zip(recordings, recording_scores)
            for index, score in enumerate(scores)
        ]
    )

    queue_id = database.review_queues.create(
        "Strongest aggregate confidence",
        run_id,
        species.id,
        min_score=0.6,
        max_per_recording=10,
        min_spacing_ms=0,
        ordering="location_max_score_sum",
    )

    selected = [
        database.detections.get(detection_id)
        for detection_id in database.review_queues.detection_ids(queue_id)
    ]
    assert [item.recording_id for item in selected] == [
        recordings[1].id,
        recordings[1].id,
        recordings[1].id,
        recordings[3].id,
        recordings[3].id,
    ]
    assert database.review_queues.list_queues()[0].ordering == "location_max_score_sum"


def test_location_max_score_queue_uses_strongest_single_detection(tmp_path: Path):
    database = create_project(tmp_path)
    species = database.species.add("Common Nighthawk")
    recordings = [
        database.recordings.add(tmp_path / f"site-{index}.mp3") for index in range(4)
    ]
    metadata = {
        recordings[0].id: {"location_name": "Site A"},
        recordings[1].id: {"location_name": "Site A"},
        recordings[2].id: {"location_name": "Site B"},
        recordings[3].id: {"location_name": "Site B"},
    }
    run_id = database.analysis.create_run(
        "2.3.0",
        {"min_score": 0.6},
        species_ids=[species.id],
        recording_ids=[recording.id for recording in recordings],
        recording_metadata=metadata,
    )
    item_ids = database.analysis.item_ids(run_id)
    recording_scores = (
        (0.80, 0.80, 0.80),
        (0.95, 0.60),
        (0.70, 0.70, 0.70),
        (0.90,),
    )
    database.detections.create_inferred_many(
        [
            (
                recording.id,
                item_ids[recording.id],
                species.id,
                index * 10_000,
                index * 10_000 + 2_000,
                score,
            )
            for recording, scores in zip(recordings, recording_scores)
            for index, score in enumerate(scores)
        ]
    )

    queue_id = database.review_queues.create(
        "Strongest detection by location",
        run_id,
        species.id,
        min_score=0.6,
        max_per_recording=10,
        min_spacing_ms=0,
        ordering="location_max_score",
    )

    selected = [
        database.detections.get(detection_id)
        for detection_id in database.review_queues.detection_ids(queue_id)
    ]
    assert [item.recording_id for item in selected] == [
        recordings[1].id,
        recordings[1].id,
        recordings[3].id,
    ]
    assert database.review_queues.list_queues()[0].ordering == "location_max_score"


def test_location_first_date_queue_orders_dates_within_location(tmp_path: Path):
    database = create_project(tmp_path)
    species = database.species.add("Common Nighthawk")
    recordings = [
        database.recordings.add(tmp_path / f"site-{index}.mp3") for index in range(5)
    ]
    metadata = {
        recordings[0].id: {
            "location_name": "Site A",
            "recorded_at": "2025-06-03T04:00:00",
        },
        recordings[1].id: {
            "location_name": "Site A",
            "recorded_at": "2025-06-01T04:00:00",
        },
        recordings[2].id: {
            "location_name": "Site B",
            "recorded_at": "2025-05-30T04:00:00",
        },
        recordings[3].id: {
            "location_name": "Site B",
            "recorded_at": "2025-06-02T04:00:00",
        },
        recordings[4].id: {"location_name": "Site A"},
    }
    run_id = database.analysis.create_run(
        "2.3.0",
        {"min_score": 0.6},
        species_ids=[species.id],
        recording_ids=[recording.id for recording in recordings],
        recording_metadata=metadata,
    )
    item_ids = database.analysis.item_ids(run_id)
    database.detections.create_inferred_many(
        [
            (
                recording.id,
                item_ids[recording.id],
                species.id,
                0,
                2_000,
                0.8,
            )
            for recording in recordings
        ]
    )

    queue_id = database.review_queues.create(
        "First arrival",
        run_id,
        species.id,
        min_score=0.6,
        max_per_recording=10,
        min_spacing_ms=0,
        ordering="location_first_date",
    )

    selected = [
        database.detections.get(detection_id)
        for detection_id in database.review_queues.detection_ids(queue_id)
    ]
    assert [item.recording_id for item in selected] == [
        recordings[1].id,
        recordings[0].id,
        recordings[2].id,
        recordings[3].id,
    ]
    assert database.review_queues.list_queues()[0].ordering == "location_first_date"


def test_location_date_high_score_queue_selects_strongest_per_group(
    tmp_path: Path,
):
    database = create_project(tmp_path)
    species = database.species.add("Common Nighthawk")
    recordings = [
        database.recordings.add(tmp_path / f"site-{index}.mp3") for index in range(4)
    ]
    metadata = {
        recordings[0].id: {
            "location_name": "Site A",
            "recorded_at": "2025-06-01T04:00:00",
        },
        recordings[1].id: {
            "location_name": "Site A",
            "recorded_at": "2025-06-02T04:00:00",
        },
        recordings[2].id: {
            "location_name": "Site B",
            "recorded_at": "2025-06-01T04:00:00",
        },
        recordings[3].id: {"location_name": "Site B"},
    }
    run_id = database.analysis.create_run(
        "2.3.0",
        {"min_score": 0.6},
        species_ids=[species.id],
        recording_ids=[recording.id for recording in recordings],
        recording_metadata=metadata,
    )
    item_ids = database.analysis.item_ids(run_id)
    recording_scores = (
        (0.70, 0.90, 0.80),
        (0.95,),
        (0.65, 0.85, 0.75),
        (0.99,),
    )
    database.detections.create_inferred_many(
        [
            (
                recording.id,
                item_ids[recording.id],
                species.id,
                index * 10_000,
                index * 10_000 + 2_000,
                score,
            )
            for recording, scores in zip(recordings, recording_scores)
            for index, score in enumerate(scores)
        ]
    )

    queue_id = database.review_queues.create(
        "Daily presence",
        run_id,
        species.id,
        min_score=0.6,
        max_per_recording=10,
        min_spacing_ms=0,
        ordering="location_date_high_score",
        max_per_location_date=2,
    )

    selected = [
        database.detections.get(detection_id)
        for detection_id in database.review_queues.detection_ids(queue_id)
    ]
    assert [item.score for item in selected] == [0.90, 0.80, 0.95, 0.85, 0.75]
    summary = database.review_queues.list_queues()[0]
    assert summary.ordering == "location_date_high_score"
    assert summary.max_per_location_date == 2


def test_location_date_first_detection_queue_uses_recording_time_and_offset(
    tmp_path: Path,
):
    database = create_project(tmp_path)
    species = database.species.add("Common Nighthawk")
    recordings = [
        database.recordings.add(tmp_path / name)
        for name in (
            "site-a-late.mp3",
            "site-a-early.mp3",
            "site_20250601_030000.mp3",
            "unknown.mp3",
        )
    ]
    metadata = {
        recordings[0].id: {
            "location_name": "Site A",
            "recorded_at": "2025-06-01T05:00:00",
        },
        recordings[1].id: {
            "location_name": "Site A",
            "recorded_at": "2025-06-01T04:00:00",
        },
        recordings[2].id: {"location_name": "Site B"},
        recordings[3].id: {"location_name": "Site B"},
    }
    run_id = database.analysis.create_run(
        "2.3.0",
        {"min_score": 0.6},
        species_ids=[species.id],
        recording_ids=[recording.id for recording in recordings],
        recording_metadata=metadata,
    )
    item_ids = database.analysis.item_ids(run_id)
    rows = (
        (recordings[0], 0, 0.99),
        (recordings[1], 600_000, 0.70),
        (recordings[1], 1_200_000, 0.60),
        (recordings[2], 300_000, 0.80),
        (recordings[3], 0, 0.95),
    )
    database.detections.create_inferred_many(
        [
            (
                recording.id,
                item_ids[recording.id],
                species.id,
                start_ms,
                start_ms + 2_000,
                score,
            )
            for recording, start_ms, score in rows
        ]
    )

    queue_id = database.review_queues.create(
        "First detection each day",
        run_id,
        species.id,
        min_score=0.6,
        max_per_recording=10,
        min_spacing_ms=0,
        ordering="location_date_first_detection",
        max_per_location_date=2,
    )

    selected = [
        database.detections.get(detection_id)
        for detection_id in database.review_queues.detection_ids(queue_id)
    ]
    assert [(item.recording_id, item.current.start_ms) for item in selected] == [
        (recordings[1].id, 600_000),
        (recordings[1].id, 1_200_000),
        (recordings[2].id, 300_000),
    ]
    summary = database.review_queues.list_queues()[0]
    assert summary.ordering == "location_date_first_detection"
    assert summary.max_per_location_date == 2


def test_confirmation_aware_queue_skips_and_restores_group_items(tmp_path: Path):
    database = create_project(tmp_path)
    species = database.species.add("Common Nighthawk")
    recordings = [
        database.recordings.add(tmp_path / f"site-{index}.mp3") for index in range(2)
    ]
    metadata = {
        recordings[0].id: {"location_name": "Site A"},
        recordings[1].id: {"location_name": "Site B"},
    }
    run_id = database.analysis.create_run(
        "2.3.0",
        {"min_score": 0.6},
        species_ids=[species.id],
        recording_ids=[recording.id for recording in recordings],
        recording_metadata=metadata,
    )
    item_ids = database.analysis.item_ids(run_id)
    database.detections.create_inferred_many(
        [
            (
                recording.id,
                item_ids[recording.id],
                species.id,
                index * 10_000,
                index * 10_000 + 2_000,
                0.9 - index / 10,
            )
            for recording in recordings
            for index in range(3)
        ]
    )
    queue_id = database.review_queues.create(
        "Presence by location",
        run_id,
        species.id,
        min_score=0.6,
        max_per_recording=10,
        min_spacing_ms=0,
        ordering="location_max_score",
    )
    detection_ids = database.review_queues.detection_ids(queue_id)

    with closing(ReviewSequence()) as sequence:
        cancel = Event()
        before = sequence.start(
            database.path,
            ResultQuery(queue_id=queue_id, review_state="unreviewed"),
            detection_ids[0],
            cancel,
        )
        assert before is not None and before.next_id == detection_ids[1]
        database.detections.set_review(detection_ids[0], ReviewVerdict.CORRECT)
        database.review_queues.recalculate_for_detection(detection_ids[0])
        after = sequence.advance(detection_ids[0], cancel)
        assert after is not None and after.detection_id == detection_ids[3]
        assert (after.ordinal, after.total) == (4, 6)

    states = database.review_queues.item_states(queue_id)
    assert states[detection_ids[0]] == "reviewed"
    assert [states[item] for item in detection_ids[1:3]] == ["skipped", "skipped"]
    assert [states[item] for item in detection_ids[3:]] == [
        "pending",
        "pending",
        "pending",
    ]
    summary = database.review_queues.list_queues()[0]
    assert summary.confirmation_scope == "location"
    assert summary.reviewed_count == 1
    assert summary.skipped_count == 2
    assert summary.pending_count == 3
    assert summary.confirmation_enabled

    database.review_queues.set_confirmation_enabled(queue_id, False)
    disabled = database.review_queues.item_states(queue_id)
    assert all(disabled[item] == "pending" for item in detection_ids[1:])
    assert not database.review_queues.list_queues()[0].confirmation_enabled

    database.review_queues.set_confirmation_enabled(queue_id, True)
    reenabled = database.review_queues.item_states(queue_id)
    assert [reenabled[item] for item in detection_ids[1:3]] == [
        "skipped",
        "skipped",
    ]

    database.detections.set_review(detection_ids[0], ReviewVerdict.INCORRECT)
    database.review_queues.recalculate_for_detection(detection_ids[0])

    restored = database.review_queues.item_states(queue_id)
    assert restored[detection_ids[0]] == "reviewed"
    assert all(restored[item] == "pending" for item in detection_ids[1:])
    summary = database.review_queues.list_queues()[0]
    assert summary.skipped_count == 0
    assert summary.pending_count == 5

    other_species = database.species.add("Marsh Wren")
    database.detections.revise(
        detection_ids[0],
        species_id=other_species.id,
        notes="Corrected to another species.",
    )
    database.detections.set_review(detection_ids[0], ReviewVerdict.CORRECT)
    database.review_queues.recalculate_for_detection(detection_ids[0])

    corrected_states = database.review_queues.item_states(queue_id)
    assert all(corrected_states[item] == "pending" for item in detection_ids[1:])


def test_general_queue_does_not_auto_skip_after_correct_review(tmp_path: Path):
    database = create_project(tmp_path)
    species = database.species.add("Common Nighthawk")
    recording = database.recordings.add(tmp_path / "night.mp3")
    run_id = database.analysis.create_run(
        "2.3.0",
        {"min_score": 0.6},
        species_ids=[species.id],
        recording_ids=[recording.id],
    )
    item_id = database.analysis.item_ids(run_id)[recording.id]
    database.detections.create_inferred_many(
        [
            (recording.id, item_id, species.id, 0, 2_000, 0.9),
            (recording.id, item_id, species.id, 10_000, 12_000, 0.8),
        ]
    )
    queue_id = database.review_queues.create(
        "General review",
        run_id,
        species.id,
        min_score=0.6,
        max_per_recording=10,
        min_spacing_ms=0,
        ordering="score",
    )
    detection_ids = database.review_queues.detection_ids(queue_id)
    database.detections.set_review(detection_ids[0], ReviewVerdict.CORRECT)
    database.review_queues.recalculate_for_detection(detection_ids[0])

    assert database.review_queues.item_states(queue_id) == {
        detection_ids[0]: "reviewed",
        detection_ids[1]: "pending",
    }


def test_clear_run_reviews_resets_queue_states_and_preserves_other_runs(tmp_path: Path):
    database = create_project(tmp_path)
    species = database.species.add("Common Nighthawk")
    recording = database.recordings.add(tmp_path / "site.mp3")

    def create_reviewed_queue() -> tuple[int, int]:
        run_id = database.analysis.create_run(
            "2.3.0",
            {"min_score": 0.6},
            species_ids=[species.id],
            recording_ids=[recording.id],
            recording_metadata={recording.id: {"location_name": "Site A"}},
        )
        item_id = database.analysis.item_ids(run_id)[recording.id]
        database.detections.create_inferred_many(
            [
                (recording.id, item_id, species.id, 0, 2_000, 0.9),
                (recording.id, item_id, species.id, 10_000, 12_000, 0.8),
            ]
        )
        queue_id = database.review_queues.create(
            "Presence by location",
            run_id,
            species.id,
            min_score=0.6,
            max_per_recording=10,
            min_spacing_ms=0,
            ordering="location_max_score",
        )
        first, second = database.review_queues.detection_ids(queue_id)
        database.detections.set_review(first, ReviewVerdict.CORRECT, notes="Confirmed")
        database.review_queues.recalculate_for_detection(first)
        assert database.review_queues.item_states(queue_id) == {
            first: "reviewed",
            second: "skipped",
        }
        return run_id, queue_id

    run_id, queue_id = create_reviewed_queue()
    _, other_queue_id = create_reviewed_queue()
    detection_ids = database.review_queues.detection_ids(queue_id)
    other_states = database.review_queues.item_states(other_queue_id)

    database.detections.clear_run_reviews(run_id)
    database.detections.clear_run_reviews(run_id)

    assert database.review_queues.detection_ids(queue_id) == detection_ids
    assert database.review_queues.item_states(queue_id) == dict.fromkeys(
        detection_ids, "pending"
    )
    assert database.review_queues.item_states(other_queue_id) == other_states
    with closing(connect(database.path, readonly=True)) as connection:
        reviews = connection.execute("SELECT detection_id, notes FROM review").fetchall()
        assert [tuple(row) for row in reviews] == [
            (database.review_queues.detection_ids(other_queue_id)[0], "Confirmed")
        ]


def test_changed_catalog_key_preserves_project_and_run_species(tmp_path: Path):
    db = create_project(tmp_path)
    old = db.species.add(
        "American Barn Owl",
        source=SpeciesSource.HAWKEARS,
        canonical_key="hawkears:BANO",
        class_name="American Barn Owl",
        species_code="ABOW",
        ebird_code="brnowl",
    )
    db.species.set_project_species([old.id])
    recording = db.recordings.add(tmp_path / "dawn.wav")
    run = db.analysis.create_run(
        "test", {}, species_ids=[old.id], recording_ids=[recording.id]
    )
    current = SpeciesDefinition(
        "hawkears:ABOW", "Barn Owl", "Barn Owl", "Tyto furcata", "ABOW", "brnowl", 32
    )
    db.species.reconcile_catalog_keys([current])
    db.species.reconcile_catalog_keys([current])
    (updated,) = db.species.list_project_species()
    assert updated.id == old.id
    assert updated.class_name == "Barn Owl"
    assert updated.canonical_key == current.canonical_key
    db.species.set_project_species_from_catalog([current])
    assert db.species.list_for_analysis_run(run) == [updated]


def test_timing_upgrade_keeps_legacy_run_without_inventing_measurements(
    tmp_path, monkeypatch
):
    from hawkears.gui.database import schema
    from hawkears.gui.ui.analysis_run_display import run_configuration, run_summary

    with monkeypatch.context() as old:
        old.setattr(schema, "LATEST_SCHEMA_VERSION", 23)
        db = create_project(tmp_path)
        db.analysis.create_run("test", {}, species_ids=[], recording_ids=[])
    (run,) = ProjectDatabase.open(db.path).analysis.list_runs()
    assert run.timing is None and run.timed_recordings == 0
    assert run_configuration(run) == "Canada / Northern USA · HawkEars"
    assert "Inference time" not in run_summary(run)
