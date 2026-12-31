from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QDialog
import pytest

from hawkears.core.initializer import InitializationCancelled
from hawkears.gui.services import setup_runner
from hawkears.gui.services.setup_runner import SetupRunner
from hawkears.gui.ui.setup_dialog import SetupDialog


@pytest.fixture(scope="module")
def application():
    return QApplication.instance() or QApplication([])


def test_setup_runner_reports_completion(tmp_path: Path, monkeypatch):
    calls = []

    def fake_initialize(destination, **kwargs):
        calls.append((destination, kwargs))

    monkeypatch.setattr(setup_runner, "initialize", fake_initialize)
    completed = []
    runner = SetupRunner(tmp_path)
    runner.completed.connect(lambda: completed.append(True))

    runner.run()

    assert completed == [True]
    assert calls[0][0] == tmp_path
    assert callable(calls[0][1]["progress_callback"])
    assert callable(calls[0][1]["cancellation_callback"])


def test_setup_runner_reports_cancellation(tmp_path: Path, monkeypatch):
    def fake_initialize(destination, **kwargs):
        raise InitializationCancelled

    monkeypatch.setattr(setup_runner, "initialize", fake_initialize)
    cancelled = []
    runner = SetupRunner(tmp_path)
    runner.cancelled.connect(lambda: cancelled.append(True))

    runner.run()

    assert cancelled == [True]


def test_setup_dialog_accepts_an_existing_complete_directory(
    tmp_path: Path, application, install_song_files
):
    (tmp_path / "yaml").mkdir()
    (tmp_path / "yaml" / "default.yaml").touch()
    data = tmp_path / "data"
    data.mkdir()
    install_song_files(tmp_path)
    (data / "classes.csv").touch()
    (data / "locations.db").touch()
    for name in ("ckpt", "ckpt-low-band"):
        directory = data / name
        directory.mkdir()
        (directory / "model.ckpt").touch()
    dialog = SetupDialog(tmp_path)

    dialog._start()

    assert dialog.result() == QDialog.DialogCode.Accepted


def test_escape_cancels_active_setup_without_dismissing_dialog(
    tmp_path: Path, application, monkeypatch
):
    dialog = SetupDialog(tmp_path)
    runner = SetupRunner(tmp_path)
    cancellation_requests = []
    rejections = []
    monkeypatch.setattr(runner, "cancel", lambda: cancellation_requests.append(True))
    dialog.rejected.connect(lambda: rejections.append(True))
    dialog._runner = runner
    dialog.show()
    application.processEvents()

    QTest.keyClick(dialog, Qt.Key.Key_Escape)

    assert cancellation_requests == [True]
    assert rejections == []
    assert dialog.isVisible()
    assert dialog.status.text() == "Cancelling setup…"

    dialog._runner = None
    QTest.keyClick(dialog, Qt.Key.Key_Escape)

    assert rejections == [True]
    assert not dialog.isVisible()


@pytest.mark.parametrize("name", ["BirdNET", "BirdCODE"])
def test_optional_setup_status(application, tmp_path, monkeypatch, name):
    from hawkears.core.initializer import InitializationProgress
    from PySide6.QtWidgets import QMessageBox

    dialog = SetupDialog(tmp_path, models=name.lower())
    assert name in dialog.status.text()
    for stage in ("models", "verify", "complete"):
        dialog._update_progress(InitializationProgress(stage, ""))
        assert name in dialog.status.text()
    titles = []
    monkeypatch.setattr(
        QMessageBox, "critical", lambda parent, title, msg: titles.append(title)
    )
    dialog._failed("test")
    dialog._thread_finished()
    assert name in titles[0]
    assert "could not" in dialog.status.text()
    dialog._cancelled()
    dialog._thread_finished()
    assert "cancelled" in dialog.status.text()
    dialog._completed()
    assert name in dialog.status.text()
    dialog.close()


def run_setup(root, model):
    runner = SetupRunner(root, model)
    outcome = []
    runner.failed.connect(outcome.append)
    runner.completed.connect(lambda: outcome.append("completed"))
    runner.cancelled.connect(lambda: outcome.append("cancelled"))
    runner.run()
    assert len(outcome) == 1
    return outcome[0]


@pytest.mark.parametrize("compiled", [True, False])
def test_birdcode_runtime_failure_prevents_download(tmp_path, monkeypatch, compiled):
    from hawkears.gui.services import model_coverage
    import sys

    monkeypatch.setattr(sys, "frozen", False, raising=False)
    if compiled:
        monkeypatch.setattr(model_coverage, "__compiled__", object(), raising=False)
    monkeypatch.setattr(
        setup_runner,
        "birdcode_runtime_error",
        lambda scope: "broken global loader" if scope == "global" else "",
    )
    monkeypatch.setattr(
        setup_runner, "initialize", lambda *a, **kw: pytest.fail("unexpected download")
    )
    message = run_setup(tmp_path, "birdcode")
    assert "broken global loader" in message
    assert ("reinstall" in message) == compiled
    assert ("hawkears init" in message) == (not compiled)


@pytest.mark.parametrize(
    "model,failure",
    [
        (name, failure)
        for name in ("birdcode", "birdnet")
        for failure in ("", "missing", "error")
    ]
    + [("birdcode", "runtime")],
)
def test_optional_setup_requires_both_scopes(tmp_path, monkeypatch, model, failure):
    from hawkears.gui.services.model_coverage import ModelCheck

    events = []
    monkeypatch.setattr(
        setup_runner, "initialize", lambda *a, **kw: events.append("download")
    )
    if model == "birdcode":
        monkeypatch.setattr(setup_runner, "birdcode_runtime_error", lambda scope: "")

    def check(root, settings, species, *, openvino):
        assert settings["model_mode"] == model
        events.append(settings["scope"])
        if settings["scope"] == "global":
            if failure == "missing":
                return ModelCheck(missing=frozenset({model}))
            if failure == "runtime":
                return ModelCheck(runtime_error="loader failed")
            if failure == "error":
                return ModelCheck(error="invalid model")
        return ModelCheck()

    monkeypatch.setattr(setup_runner, "check_models", check)
    outcome = run_setup(tmp_path, model)
    assert events == ["download", "canada", "global"]
    assert {
        "": "completed",
        "error": "invalid model",
        "runtime": "loader failed",
        "missing": "missing",
    }[failure] in outcome
