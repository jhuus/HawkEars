"""Desktop release regressions that run without external checkpoints."""

import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tomllib
from types import SimpleNamespace
import xml.etree.ElementTree as ET

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtWidgets import QApplication

from hawkears.core.analysis_result import AnalysisRecordingResult
from hawkears.core.app_paths import ApplicationPaths
from hawkears.gui import i18n
from hawkears.gui.database import ProjectDatabase, schema
from hawkears.gui.database.connection import transaction
from hawkears.gui.services import analysis_runner, model_coverage
from hawkears.gui.services.class_catalog import load_global_catalog
from hawkears.gui.ui import main_window


@pytest.fixture
def app():
    return QApplication.instance() or QApplication([])


@pytest.mark.parametrize("device", ["cpu", "cuda", "mps"])
def test_scope_controls_follow_project_on_each_device(
    app, tmp_path, monkeypatch, device
):
    monkeypatch.setattr(main_window.util, "get_device", lambda: device)
    page = main_window.AnalysisPage(ApplicationPaths(tmp_path))
    for scope in ("global", "canada"):
        page.configure(
            {"scope": scope},
            recording_directory=tmp_path,
            recurse=False,
            target_species=[],
            editable=True,
        )
        assert page.location_button.isHidden() == (scope == "global")
        assert page.global_notice.isHidden() == (scope == "canada")
    page.close()


def test_missing_birdcode_dependency(monkeypatch):
    monkeypatch.setitem(sys.modules, "sound_event_detection.models", None)
    for scope in ("global", "canada"):
        assert "sound_event_detection" in model_coverage.birdcode_runtime_error(scope)


def test_unpatched_birdcode_loaders_are_detected(monkeypatch):
    def legacy_loader(checkpoint):
        pytest.fail("Preflight must not load a detector")

    detector = SimpleNamespace(from_checkpoint_dir=legacy_loader)
    monkeypatch.setitem(
        sys.modules,
        "sound_event_detection.models",
        SimpleNamespace(FrameDetector=detector),
    )
    monkeypatch.setitem(
        sys.modules,
        "sound_event_detection.models.frame_detector",
        SimpleNamespace(create_detector_from_config=legacy_loader),
    )
    for scope in ("global", "canada"):
        assert "ConvNeXt" in model_coverage.birdcode_runtime_error(scope)


def test_service_translation_and_regional_fallback(app, tmp_path, monkeypatch):
    root = Path(__file__).resolve().parents[1]
    config = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    scripts = config["tool"]["hatch"]["envs"]["hawkears"]["scripts"]
    args = shlex.split(scripts["translations"].split("{args:")[0])
    if not all(shutil.which(tool) for tool in (args[0], "pyside6-lrelease")):
        pytest.skip("Qt translation tools unavailable")
    catalog = tmp_path / "hawkears_fr.ts"
    subprocess.run([*args, str(catalog)], cwd=root, check=True)
    tree = ET.parse(catalog)
    source = "This run has no saved target species."
    translated = "Aucune espèce cible enregistrée pour cette analyse."
    message = tree.find(
        f"./context[name='AnalysisRunner']/message[source='{source}']/translation"
    )
    assert message is not None
    message.clear()
    message.text = translated
    tree.write(catalog, encoding="utf-8")
    subprocess.run(["pyside6-lrelease", str(catalog)], check=True)
    monkeypatch.setattr(i18n, "files", lambda package: tmp_path)
    monkeypatch.setattr(i18n, "configured_language", lambda: "fr-CA")
    translators = i18n.install_translators(app)
    try:
        assert app.translate("AnalysisRunner", source) == translated
        assert app.translate("ProjectPage", "Global") == "Global"
    finally:
        for translator in translators:
            app.removeTranslator(translator)


def test_resume_interrupted_pre_scope_project(tmp_path, monkeypatch):
    with monkeypatch.context() as old:
        old.setattr(schema, "LATEST_SCHEMA_VERSION", 23)
        db = ProjectDatabase.create(tmp_path / "old.hawkears", "Legacy")
        species = db.species.add("Marsh Wren", class_name="Marsh Wren")
        paths = [tmp_path / name for name in ("first.wav", "second.wav")]
        for path in paths:
            path.touch()
        first, second = [db.recordings.add(path).id for path in paths]
        run = db.analysis.create_run(
            "test", {}, species_ids=[species.id], recording_ids=[first, second]
        )
        item = db.analysis.item_ids(run)[first]
        db.detections.create_inferred_many([(first, item, species.id, 0, 1500, 0.8)])
        db.analysis.set_item_status(item, "completed")
        with transaction(db.path) as connection:
            connection.execute("UPDATE project SET analysis_settings_json = '{}'")
            connection.execute(
                "UPDATE analysis_run SET settings_json = '{}', status = 'running', process_id = NULL"
            )

    db = ProjectDatabase.open(db.path)
    assert db.analysis.recover_interrupted_runs() == [run]
    calls = []

    def analyze(**kwargs):
        calls.append((kwargs["scope"], kwargs["model_mode"], kwargs["recording_paths"]))
        kwargs["recording_callback"](AnalysisRecordingResult(paths[1], ()))

    monkeypatch.setattr(analysis_runner, "analyze", analyze)
    runner = analysis_runner.AnalysisRunner(
        db.path,
        tmp_path,
        False,
        [],
        {"scope": "global", "model_mode": "birdnet"},
        resume_run_id=run,
    )
    runner.run()
    assert calls == [("canada", "hawkears", [paths[1].resolve()])]
    assert db.analysis.list_runs()[0].status == "completed"
    (row,) = db.analysis.species_processing_summary(run)
    assert (row.recordings_analyzed, row.recordings_detected, row.detection_count) == (
        2,
        1,
        1,
    )


def test_global_coverage_counts_only_completed_items(tmp_path):
    db = ProjectDatabase.create(tmp_path / "world.hawkears", "World", scope="global")
    db.species.set_project_species_from_catalog(load_global_catalog())
    targets = db.species.list_project_species()
    first, second = [
        db.recordings.add(tmp_path / name).id for name in ("a.wav", "b.wav")
    ]
    run = db.analysis.create_run(
        "test", {}, species_ids=[s.id for s in targets], recording_ids=[first, second]
    )
    items = db.analysis.item_ids(run)
    db.detections.create_inferred_many(
        [
            (first, items[first], targets[0].id, 0, 1000, 0.8),
            (first, items[first], targets[0].id, 1500, 2000, 0.9),
            (second, items[second], targets[1].id, 0, 2000, 0.7),
        ]
    )
    db.analysis.set_item_status(items[first], "completed")
    rows = db.analysis.species_processing_summary(run)
    assert len(rows) == 11560
    assert all(row.recordings_analyzed == 1 for row in rows)
    (detected,) = [row for row in rows if row.detection_count]
    assert detected.species_name == targets[0].common_name
    assert detected.recordings_detected == 1
    assert detected.detection_count == 2
    assert detected.detection_seconds == 1.5


@pytest.mark.parametrize("scope", ["canada", "global"])
def test_birdcode_checks_resampling_data(monkeypatch, scope):
    def loader(*, backbone_config_path):
        pytest.fail("preflight must not build a detector")

    detector = SimpleNamespace(from_checkpoint_dir=loader)
    monkeypatch.setitem(
        sys.modules,
        "sound_event_detection.models",
        SimpleNamespace(FrameDetector=detector),
    )
    monkeypatch.setitem(
        sys.modules,
        "sound_event_detection.models.frame_detector",
        SimpleNamespace(create_detector_from_config=loader),
    )

    def missing(name):
        raise FileNotFoundError(name)

    filters = SimpleNamespace(get_filter=missing)
    monkeypatch.setitem(sys.modules, "resampy", SimpleNamespace(filters=filters))
    assert "kaiser_best" in model_coverage.birdcode_runtime_error(scope)
    filters.get_filter = lambda name: object()
    assert not model_coverage.birdcode_runtime_error(scope)
