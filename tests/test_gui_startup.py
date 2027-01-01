"""Check startup order in a clean interpreter, before pytest imports the analyzer."""

import os
from pathlib import Path
import subprocess
import sys

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


def test_splash_precedes_analysis_imports(tmp_path):
    script = """
import sys
from hawkears.cli import cli
from hawkears.gui.ui import startup
from PySide6.QtWidgets import QApplication, QLabel
from PySide6.QtCore import QSettings
QSettings.setDefaultFormat(QSettings.Format.IniFormat)
QSettings.setPath(QSettings.Format.IniFormat, QSettings.Scope.UserScope, sys.path[0] or ".")

libraries = {"numpy", "scipy", "pandas", "polars", "torch", "hawkears.core.analyzer"}
load = startup.load_libraries

def check_startup(root, prepare_runtime):
    splash = next(w for w in QApplication.topLevelWidgets()
                  if isinstance(w, startup.StartupSplash))
    assert splash.isVisible()
    assert any(label.text() == "Loading libraries…" for label in splash.findChildren(QLabel))
    assert not libraries.intersection(sys.modules)
    assert not load(root, prepare_runtime)
    assert libraries.issubset(sys.modules)
    from hawkears.gui.ui.setup_dialog import SetupDialog

    def cancel_setup(self):
        assert not splash.isVisible()
        print("Reached setup")
        return self.DialogCode.Rejected

    SetupDialog.exec = cancel_setup
    return False

startup.load_libraries = check_startup
cli(["gui"])
"""
    env = dict(
        os.environ,
        PYTHONPATH=str(Path(__file__).resolve().parents[1] / "src"),
        QT_QPA_PLATFORM="offscreen",
        XDG_CONFIG_HOME=str(tmp_path / "config"),
        XDG_STATE_HOME=str(tmp_path / "state"),
        XDG_DATA_HOME=str(tmp_path / "share"),
        HAWKEARS_DATA_DIR=str(tmp_path / "empty"),
    )
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert result.returncode == 0, result.stderr
    assert "Reached setup" in result.stdout


def test_startup_worker_propagates_failure(monkeypatch):
    from PySide6.QtWidgets import QApplication
    from hawkears.gui.ui import startup

    app = QApplication.instance() or QApplication([])

    def fail(root):
        raise ValueError("startup failed")

    monkeypatch.setattr(startup, "is_application_ready", fail)
    with pytest.raises(ValueError, match="startup failed"):
        startup.load_libraries(Path.cwd(), None)
    assert app is QApplication.instance()
