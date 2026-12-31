"""Desktop preflight and CLI agreement without downloading optional models."""

from dataclasses import asdict
from hashlib import sha256
import json
import os
from pathlib import Path
from threading import Event

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtCore import QTimer
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QDialog, QDialogButtonBox, QMessageBox

from hawkears.core.app_paths import ApplicationPaths
from hawkears.core.config import HawkEarsBaseConfig
from hawkears.gui.database import ProjectDatabase
from hawkears.gui.database.records import Species
from hawkears.gui.services import model_coverage as checks
from hawkears.gui.services.class_catalog import load_class_catalog, load_global_catalog
from hawkears.gui.ui import main_window
from hawkears.gui.ui.model_coverage import CoveragePanel


@pytest.fixture(scope="module")
def catalogs():
    path = Path(__file__).resolve().parents[1] / "install/canada/data/classes.csv"
    return {"canada": load_class_catalog(path), "global": load_global_catalog()}


@pytest.fixture
def config(tmp_path, monkeypatch):
    cfg = HawkEarsBaseConfig()
    cfg.hawkears.class_catalog = str(tmp_path / "data/classes.csv")
    cfg.hawkears.taxonomy_file = None
    cfg.hawkears.birdnet_checkpoint = str(tmp_path / "data/ckpt-birdnet")
    cfg.hawkears.birdcode_checkpoint = str(tmp_path / "data/ckpt-birdcode")
    cfg.misc.ckpt_folder = str(tmp_path / "data/ckpt")
    monkeypatch.setattr(checks, "get_config", lambda **kwargs: cfg)
    return cfg


@pytest.mark.parametrize("scope", ["canada", "global"])
@pytest.mark.parametrize(
    "mode,canada,world",
    [
        ("he", 431, 430),
        ("bc", 380, 8920),
        ("bn", 428, 11560),
        ("he+bc", 431, 8978),
        ("he+bn", 431, 11560),
        ("bc+bn", 392, 11560),
        ("he+bc+bn", 431, 11560),
    ],
)
def test_model_matrix(
    tmp_path, monkeypatch, config, catalogs, scope, mode, canada, world
):
    rows = checks.regional_class_rows(config)
    monkeypatch.setattr(checks, "_checkpoint_rows", lambda *args: rows)
    monkeypatch.setattr(checks, "_birdcode_available", lambda *args: True)
    monkeypatch.setattr(checks, "birdcode_runtime_error", lambda scope: "")
    monkeypatch.setattr(
        checks,
        "prepare_birdnet",
        lambda cfg, mapping: (
            None,
            mapping,
            0,
            {k for k, v in mapping["classes"].items() if v["enabled"]},
        ),
    )
    targets = [Species(id=i, **asdict(item)) for i, item in enumerate(catalogs[scope])]
    result = checks.check_models(
        tmp_path, {"scope": scope, "model_mode": mode}, targets, openvino=False
    )
    assert not result.missing and not result.error and not result.runtime_error
    assert len(targets) - len(result.unsupported) == (
        canada if scope == "canada" else world
    )
    if mode == "bc+bn" and scope == "canada":
        excluded = {item.species_code for item in result.unsupported}
        assert "FROG-GREN" in excluded
        assert "FROG-BULL" not in excluded


def test_missing_files_and_runtime_are_separate(tmp_path, monkeypatch, config):
    monkeypatch.setattr(
        checks, "birdcode_runtime_error", lambda scope: "incompatible loader"
    )
    result = checks.check_models(
        tmp_path, {"model_mode": "he+bc+bn"}, [], openvino=False
    )
    assert result.missing == {"hawkears", "birdcode", "birdnet"}
    assert result.runtime_error == "incompatible loader"
    assert not result.ready


def test_pruned_head_and_installed_full_fallback(tmp_path, monkeypatch):
    from hawkears.core import global_scope

    installed = tmp_path / "installed"
    monkeypatch.setattr(global_scope, "default_data_directory", lambda: installed)
    local = tmp_path / "data/ckpt-birdcode"
    mapping = {
        "format_version": 1,
        "birdcode": {"labels_sha256": sha256(b"one\ntwo\n").hexdigest()},
        "classes": {"ONE": {"labels": ["one"], "enabled": True}},
    }

    def bundle(root, names):
        (root / "checkpoint").mkdir(parents=True)
        (root / "checkpoint/labels.txt").write_bytes(
            ("".join(x + "\n" for x in names)).encode()
        )
        (root / "config.json").write_text(json.dumps({"labels": names}))
        (root / "convnext-config.json").write_text("{}")
        (root / "checkpoint/best_model.pt").write_bytes(b"model")

    bundle(local, ["one"])
    assert checks._birdcode_available(local, mapping, "canada")
    assert not checks._birdcode_available(local, mapping, "global")
    bundle(installed / "data/ckpt-birdcode", ["one", "two"])
    assert checks._birdcode_available(local, mapping, "global")


def test_active_checkpoint_limits_global_coverage(tmp_path, config, catalogs):
    import torch

    directory = Path(config.misc.ckpt_folder)
    directory.mkdir(parents=True)
    torch.save(
        {
            "hyper_parameters": dict(
                train_class_names=["Common Yellowthroat"],
                train_class_codes=["COYE"],
                train_class_alt_names=["Geothlypis trichas"],
                train_class_alt_codes=["comyel"],
            )
        },
        directory / "one.ckpt",
    )
    species = [
        Species(id=i, **asdict(item))
        for i, item in enumerate(catalogs["global"])
        if item.canonical_key in {"birdnet:BN-7001", "birdnet:BN-7092"}
    ]
    result = checks.check_models(tmp_path, {"scope": "global"}, species, openvino=False)
    assert [s.canonical_key for s in result.unsupported] == ["birdnet:BN-7092"]
    assert checks.check_models(
        tmp_path, {"scope": "global"}, species, openvino=True
    ).missing == {"hawkears"}


def wait_for(condition):
    for _ in range(300):
        if condition():
            return
        QTest.qWait(10)
    assert condition()


def test_stale_check_cannot_enable_run():
    app = QApplication.instance() or QApplication([])
    panel = CoveragePanel(Path("."))
    started, release = Event(), Event()

    def slow():
        started.set()
        release.wait(5)
        return checks.ModelCheck()

    try:
        panel.check(1, slow)
        wait_for(started.is_set)
        panel.check(2, lambda: checks.ModelCheck(error="missing"))
        release.set()
        wait_for(lambda: panel.result is not None)
        assert not panel.ready and panel.result.error == "missing"
    finally:
        release.set()
        panel.shutdown()
        panel.close()
        app.processEvents()


def test_remove_requires_confirmation_and_resume_uses_snapshot(
    tmp_path, catalogs, monkeypatch
):
    app = QApplication.instance() or QApplication([])
    db = ProjectDatabase.create(tmp_path / "test.hawkears", "Test")
    db.project.set_recording_scope(tmp_path, recurse=False)
    definitions = catalogs["canada"][:2]
    db.species.set_project_species_from_catalog(definitions)
    first, second = db.species.list_project_species()
    rec = db.recordings.add(tmp_path / "one.wav")
    run = db.analysis.create_run(
        "test",
        {"model_mode": "birdcode"},
        species_ids=[second.id],
        recording_ids=[rec.id],
    )
    db.analysis.set_run_status(run, "cancelled")

    def check(root, settings, species, **kwargs):
        if settings["model_mode"] == "birdcode":
            assert [item.id for item in species] == [second.id]
            return checks.ModelCheck()
        return checks.ModelCheck(
            unsupported=tuple(item for item in species if item.id == second.id)
        )

    monkeypatch.setattr(main_window, "check_models", check)
    window = main_window.MainWindow(
        class_catalog=definitions, application_paths=ApplicationPaths(tmp_path)
    )
    monkeypatch.setattr(window, "_remember_project", lambda path: None)
    page = window.analysis_page
    try:
        window._activate_project("Test", database=db)
        wait_for(lambda: page.coverage.result and page.resume_coverage.ready)
        assert not page.run_button.isEnabled()
        assert page.resume_button.isEnabled()
        assert "1 of 2" in page.coverage.summary.text()

        def remove():
            dialog = app.activeModalWidget()
            assert isinstance(dialog, QDialog)
            buttons = dialog.findChild(QDialogButtonBox)
            next(b for b in buttons.buttons() if b.text().startswith("Remove")).click()

        for reply in (QMessageBox.StandardButton.No, QMessageBox.StandardButton.Yes):
            monkeypatch.setattr(QMessageBox, "question", lambda *args: reply)
            QTimer.singleShot(0, remove)
            page.coverage.details.click()
            if reply == QMessageBox.StandardButton.No:
                assert db.species.list_project_species() == [first, second]
        wait_for(page.run_button.isEnabled)
        assert db.species.list_project_species() == [first]
        assert db.species.list_for_analysis_run(run) == [second]
    finally:
        window.close()
        app.processEvents()


def test_absent_birdnet_snapshot_is_not_a_verification_error(tmp_path, config):
    result = checks.check_models(
        tmp_path, {"model_mode": "birdnet"}, [], openvino=False
    )
    assert result.missing == {"birdnet"}
    assert not result.error


def test_birdnet_corruption_is_reported(tmp_path, config, monkeypatch):
    def corrupt(*args):
        raise checks.InferenceError("bad checkpoint checksum")

    monkeypatch.setattr(checks, "prepare_birdnet", corrupt)
    result = checks.check_models(
        tmp_path, {"model_mode": "birdnet"}, [], openvino=False
    )
    assert result.missing == {"birdnet"}
    assert "checksum" in result.error
