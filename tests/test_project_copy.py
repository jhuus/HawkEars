import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from contextlib import closing

import pytest
from PySide6.QtCore import QSettings, QTimer
from PySide6.QtWidgets import QApplication, QMessageBox

from hawkears.core.app_paths import ApplicationPaths
from hawkears.gui.database import InvalidProjectError, ProjectDatabase, schema
from hawkears.gui.database.connection import connect
from hawkears.gui.database.records import ReviewVerdict, SpeciesDefinition
from hawkears.gui.services import project_copy
from hawkears.gui.ui import main_window
from hawkears.gui.ui.project_copy_dialog import ProjectCopyDialog


def test_snapshot_preserves_reviews_and_relative_audio(tmp_path, monkeypatch):
    source = tmp_path / "old" / "Birds.hawkears"
    with monkeypatch.context() as patch:
        patch.setattr(schema, "LATEST_SCHEMA_VERSION", 23)
        db = ProjectDatabase.create(source, "Birds")
    audio = source.parent / "audio"
    audio.mkdir()
    db.project.set_recording_scope(audio, recurse=True)
    rec = db.recordings.add(audio / "song.wav")
    species = db.species.ensure_catalog_species(
        SpeciesDefinition(
            "hawkears:CONI",
            "Common Nighthawk",
            "Common Nighthawk",
            None,
            "CONI",
            None,
            0,
        )
    )
    run = db.analysis.create_run(
        "test", {}, species_ids=[species.id], recording_ids=[rec.id]
    )
    item = db.analysis.item_ids(run)[rec.id]
    detection = db.detections.create_inferred(rec.id, item, species.id, 0, 3000, 0.9)
    with closing(connect(source)) as live:
        db.detections.set_review(detection.id, ReviewVerdict.CORRECT, notes="verified")
        before = source.read_bytes()
        target = project_copy.copy_project(source, tmp_path / "new")
        assert source.read_bytes() == before
        assert (
            live.execute("SELECT MAX(version) FROM schema_migration").fetchone()[0]
            == 23
        )
    assert schema.schema_version(target) == schema.LATEST_SCHEMA_VERSION
    copy = ProjectDatabase.open(target)
    assert copy.project.get().resolved_recording_directory(target) == audio
    assert copy.recordings.get(rec.id).resolved_path(target) == audio / "song.wav"
    assert not (target.parent / "audio").exists()
    result = copy.detections.get_result(detection.id)
    assert result.review_notes == "verified"
    assert result.review_verdict == ReviewVerdict.CORRECT
    copy.detections.clear_review(detection.id)
    assert db.detections.get_result(detection.id).review_notes == "verified"
    with pytest.raises(FileExistsError):
        project_copy.copy_project(source, target.parent)
    assert copy.detections.get_result(detection.id).review_notes == ""


def test_invalid_copy_leaves_no_file(tmp_path):
    source = tmp_path / "invalid.hawkears"
    source.touch()
    with pytest.raises(InvalidProjectError):
        project_copy.copy_project(source, tmp_path / "new")
    assert not list((tmp_path / "new").iterdir())


def test_offer_skip_then_copy_from_menu(tmp_path, monkeypatch):
    app = QApplication.instance() or QApplication([])
    old = QSettings(str(tmp_path / "old.ini"), QSettings.Format.IniFormat)
    current = QSettings(str(tmp_path / "new.ini"), QSettings.Format.IniFormat)
    monkeypatch.setattr(project_copy, "QSettings", lambda *args: old)
    monkeypatch.setattr(main_window, "QSettings", lambda: current)
    source = tmp_path / "old" / "projects" / "Birds.hawkears"
    ProjectDatabase.create(source, "Birds")
    other = tmp_path / "elsewhere.hawkears"
    ProjectDatabase.create(other, "Other")
    old.setValue("dataDirectory", str(source.parent.parent))
    old.setValue(
        "recentProjects", [str(other), str(source), str(tmp_path / "gone.hawkears")]
    )
    assert project_copy.legacy_projects() == [other, source]
    paths = ApplicationPaths(tmp_path / "new")
    window = main_window.MainWindow(class_catalog=[], application_paths=paths)
    calls = []
    execute = ProjectCopyDialog.exec

    def interact(dialog):
        calls.append(dialog)
        if len(calls) == 1:
            dialog.reject()
            return 0
        QTimer.singleShot(0, dialog.copy_button.click)
        return execute(dialog)

    monkeypatch.setattr(ProjectCopyDialog, "exec", interact)
    monkeypatch.setattr(QMessageBox, "information", lambda *args: None)
    monkeypatch.setattr(QMessageBox, "warning", lambda *args: pytest.fail(str(args)))
    try:
        window.offer_project_copy()
        window.offer_project_copy()
        assert len(calls) == 1
        assert not paths.projects_directory.exists()
        window._populate_project_menu()
        assert window.copy_projects_action in window.project_menu.actions()
        window.copy_projects_action.trigger()
        assert len(calls) == 2
        assert window._recent_projects() == [
            paths.projects_directory / p.name for p in (other, source)
        ]
        assert old.value("recentProjects")[0] == str(other)
        current.clear()
        window.offer_project_copy()
        assert len(calls) == 2
    finally:
        window.close()
        app.processEvents()


def test_add_projects_skip_conflict_and_continue_after_error(tmp_path, monkeypatch):
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QFileDialog, QWidget

    app = QApplication.instance() or QApplication([])
    parent = QWidget()
    directory = tmp_path / "new"
    directory.mkdir()
    conflict = tmp_path / "existing.hawkears"
    conflict.touch()
    (directory / conflict.name).write_bytes(b"existing")
    invalid = tmp_path / "invalid.hawkears"
    invalid.touch()
    skipped = tmp_path / "skipped.hawkears"
    skipped.touch()
    valid = tmp_path / "valid.hawkears"
    ProjectDatabase.create(valid, "Valid")
    dialog = ProjectCopyDialog(parent, [conflict, skipped], directory)
    assert not dialog.projects.item(0).flags() & Qt.ItemFlag.ItemIsEnabled
    dialog.projects.item(1).setCheckState(Qt.CheckState.Unchecked)
    assert not dialog.copy_button.isEnabled()
    monkeypatch.setattr(
        QFileDialog, "getOpenFileNames", lambda *args: ([str(invalid), str(valid)], "")
    )
    dialog.browse.click()
    QTimer.singleShot(0, dialog.copy_button.click)
    dialog.exec()
    dialog.worker.wait()
    assert dialog.worker.copied == [directory / valid.name]
    assert len(dialog.worker.errors) == 1
    assert str(invalid) in dialog.worker.errors[0]
    assert (directory / conflict.name).read_bytes() == b"existing"
    assert not (directory / skipped.name).exists()
    parent.close()
    app.processEvents()


def test_copy_without_hard_links(tmp_path, monkeypatch):
    source = tmp_path / "source.hawkears"
    ProjectDatabase.create(source, "Fallback")

    def unsupported(*args):
        raise OSError("Unsupported")

    monkeypatch.setattr(project_copy.os, "link", unsupported)
    target = project_copy.copy_project(source, tmp_path / "new")
    assert ProjectDatabase.open(target).project.get().name == "Fallback"
