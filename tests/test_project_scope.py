"""Project scope, catalog identity and legacy desktop compatibility."""

import json
import sqlite3

import pytest

from hawkears.gui.database import ProjectDatabase
from hawkears.gui.database.records import SpeciesDefinition
from hawkears.gui.services.class_catalog import ProjectCatalogs, load_global_catalog


@pytest.fixture(scope="module")
def worldwide():
    return load_global_catalog()


def test_global_catalog_matches_cli_without_loading_models(worldwide):
    assert len(worldwide) == 11560
    assert len({item.common_name for item in worldwide}) == len(worldwide)
    assert len({item.canonical_key for item in worldwide}) == len(worldwide)
    assert [item.model_class_index for item in worldwide] == list(range(len(worldwide)))
    by_key = {item.canonical_key: item for item in worldwide}
    goldfinch = by_key["birdnet:BN-2922"]
    assert goldfinch.common_name == "European Goldfinch"
    assert goldfinch.scientific_name == "Carduelis carduelis"
    assert goldfinch.species_code == goldfinch.ebird_code == "eurgol"
    assert by_key["birdnet:BN-15"].species_code == "BN-15"
    assert by_key["birdnet:BN-15"].ebird_code is None
    for code in ("BN-1144", "BN-7862"):
        assert by_key[f"birdnet:{code}"].common_name == f"Spot-tailed Nightjar [{code}]"


def test_legacy_scope_is_read_without_rewriting_history(tmp_path):
    db = ProjectDatabase.create(tmp_path / "legacy.hawkears", "Legacy")
    assert json.loads(db.project.get().analysis_settings_json)["scope"] == "canada"
    run = db.analysis.create_run("old", {}, species_ids=[], recording_ids=[])
    with sqlite3.connect(db.path) as connection:
        connection.execute("UPDATE project SET analysis_settings_json = '{}'")
        connection.execute("UPDATE analysis_run SET settings_json = '{}'")
    reopened = ProjectDatabase.open(db.path)
    assert reopened.project.get().scope == "canada"
    assert reopened.analysis.settings(run) == {"scope": "canada"}
    (summary,) = reopened.analysis.list_runs()
    assert summary.scope == "canada"
    assert summary.settings_json == "{}"
    assert reopened.project.get().analysis_settings_json == "{}"


def test_global_selection_and_run_survive_project_edits(tmp_path, worldwide):
    db = ProjectDatabase.create(tmp_path / "world.hawkears", "World", scope="global")
    wanted = {"birdnet:BN-1144", "birdnet:BN-7862", "birdnet:BN-2922", "birdnet:BN-15"}
    selected = [item for item in worldwide if item.canonical_key in wanted]
    db.species.set_project_species_from_catalog(selected)
    stored = db.species.list_project_species()
    assert {item.canonical_key for item in stored} == wanted
    run = db.analysis.create_run(
        "test",
        {"model_mode": "birdnet"},
        species_ids=[item.id for item in stored],
        recording_ids=[],
    )
    db.project.set_analysis_settings({"model_mode": "hawkears"})
    db.project.update(name="Renamed", description="", analysis_settings_json="{}")
    db.species.set_project_species([])
    reopened = ProjectDatabase.open(db.path)
    assert reopened.project.get().scope == "global"
    assert reopened.analysis.settings(run) == {
        "model_mode": "birdnet",
        "scope": "global",
    }
    assert {
        s.canonical_key for s in reopened.species.list_for_analysis_run(run)
    } == wanted
    with pytest.raises(ValueError):
        reopened.project.set_scope("canada")
    with pytest.raises(ValueError):
        reopened.project.set_analysis_settings({"scope": "canada"})
    with pytest.raises(ValueError):
        reopened.analysis.create_run(
            "test", {"scope": "canada"}, species_ids=[], recording_ids=[]
        )
    assert len(reopened.analysis.list_runs()) == 1


def test_switching_an_unused_project_clears_incompatible_selection(tmp_path, worldwide):
    db = ProjectDatabase.create(tmp_path / "empty.hawkears", "Survey")
    db.project.set_recording_scope(tmp_path, recurse=True)
    db.project.set_analysis_settings({"min_score": 0.8, "location": {"mode": "region"}})
    local = SpeciesDefinition(
        "hawkears:COYE",
        "Common Yellowthroat",
        "Common Yellowthroat",
        "Geothlypis trichas",
        "COYE",
        "comyel",
        1,
    )
    db.species.set_project_species_from_catalog([local])
    db.project.set_scope("canada")
    assert len(db.species.list_project_species()) == 1
    project = db.project.set_scope("global")
    assert project.resolved_recording_directory(db.path) == tmp_path
    assert json.loads(project.analysis_settings_json) == {
        "scope": "global",
        "min_score": 0.8,
    }
    assert not db.species.list_project_species()
    global_item = next(item for item in worldwide if item.ebird_code == "comyel")
    db.species.set_project_species_from_catalog([global_item])
    assert db.species.list_project_species()[0].canonical_key == "birdnet:BN-7001"


def test_invalid_scope_is_rejected(tmp_path):
    path = tmp_path / "bad.hawkears"
    with pytest.raises(ValueError):
        ProjectDatabase.create(path, "Unknown", scope="unknown")
    assert not path.exists()
    with pytest.raises(ValueError):
        ProjectCatalogs([]).for_scope("unknown")


def test_rejects_catalog_from_another_scope(tmp_path, worldwide):
    db = ProjectDatabase.create(tmp_path / "local.hawkears", "Local")
    with pytest.raises(ValueError, match="catalog"):
        db.species.set_project_species_from_catalog(worldwide[:1])
    with pytest.raises(ValueError, match="catalog"):
        db.species.ensure_catalog_species(worldwide[0])
    assert db.species.list() == []


def test_global_resume_uses_snapshot_and_birdnet_ids(tmp_path, worldwide, monkeypatch):
    from hawkears.core.analysis_result import (
        AnalysisRecordingResult,
        InferenceDetection,
    )
    from hawkears.gui.services import analysis_runner

    db = ProjectDatabase.create(tmp_path / "global.hawkears", "Global", scope="global")
    definition = next(d for d in worldwide if d.species_code == "eurgol")
    species = db.species.ensure_catalog_species(definition)
    path = tmp_path / "test.wav"
    path.touch()
    recording = db.recordings.add(path)
    run = db.analysis.create_run(
        "test",
        {"model_mode": "birdnet"},
        species_ids=[species.id],
        recording_ids=[recording.id],
    )
    db.analysis.set_run_status(run, "cancelled")
    arguments = {}

    def analyze(**kwargs):
        arguments.update(kwargs)
        hit = InferenceDetection(path, "BN-2922", 1.0, 4.0, 0.9)
        kwargs["recording_callback"](AnalysisRecordingResult(path, (hit,)))

    monkeypatch.setattr(analysis_runner, "analyze", analyze)
    runner = analysis_runner.AnalysisRunner(
        db.path,
        tmp_path,
        False,
        [species],
        {"scope": "canada", "location": {"mode": "region", "region_code": "CA-ON"}},
        resume_run_id=run,
    )
    errors = []
    runner.failed.connect(lambda message, details: errors.append(details))
    runner.run()
    assert not errors
    assert arguments["scope"] == "global"
    assert arguments["include_names"] == ["BN-2922"]
    assert arguments["label_field"] == "alt_codes"
    assert arguments["region"] is arguments["occurrence_metadata"] is None
    (hit,) = db.detections.list_results(run)
    assert hit.species_name == "European Goldfinch"
