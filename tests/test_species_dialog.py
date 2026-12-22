"""Project scope and the virtualized target-species picker."""

import os
from pathlib import Path
from time import monotonic, sleep

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QFileDialog, QMessageBox

from hawkears.core.app_paths import ApplicationPaths
from hawkears.gui.database import ProjectDatabase
from hawkears.gui.services.class_catalog import load_class_catalog, load_global_catalog
from hawkears.gui.services.species_selection import (
    is_bird,
    match_species,
    read_species_list,
)
from hawkears.gui.ui.main_window import MainWindow
from hawkears.gui.ui.species_dialog import SpeciesDialog


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture(scope="module")
def world():
    return load_global_catalog()


@pytest.fixture(scope="module")
def canada():
    return load_class_catalog(
        Path(__file__).resolve().parents[1] / "install/canada/data/classes.csv"
    )


def wait_for(app, condition):
    deadline = monotonic() + 10
    while not condition() and monotonic() < deadline:
        app.processEvents()
        sleep(0.01)
    assert condition()


def test_scope_switch_confirmation_and_locked_project_copy(
    tmp_path, app, canada, monkeypatch
):
    db = ProjectDatabase.create(tmp_path / "original.hawkears", "Original")
    recordings = tmp_path / "audio"
    recordings.mkdir()
    db.project.set_recording_scope(recordings, recurse=True)
    db.project.set_analysis_settings(
        {"location": {"mode": "region", "region_code": "CA-ON"}}
    )
    db.species.set_project_species_from_catalog(canada[:2])
    window = MainWindow(
        class_catalog=canada, application_paths=ApplicationPaths(tmp_path)
    )
    monkeypatch.setattr(window, "_remember_project", lambda path: None)
    try:
        window._activate_project("Original", database=db)
        page = window.project_page
        assert page.analysis_scope.currentData() == "canada"
        monkeypatch.setattr(
            QMessageBox, "question", lambda *args: QMessageBox.StandardButton.No
        )
        page.analysis_scope.setCurrentIndex(1)
        assert page.analysis_scope.currentData() == db.project.get().scope == "canada"
        assert len(db.species.list_project_species()) == 2
        monkeypatch.setattr(
            QMessageBox, "question", lambda *args: QMessageBox.StandardButton.Yes
        )
        page.analysis_scope.setCurrentIndex(1)
        assert db.project.get().scope == "global"
        assert page.analysis_scope.currentData() == "global"
        assert not db.species.list_project_species()
        assert not window.nav_buttons[1].isEnabled()
        assert window.analysis_page.location_button.isHidden()
        assert len(window._class_catalog) == 11560
        assert "CA-ON" not in db.project.get().analysis_settings_json
        db.analysis.create_run("test", {}, species_ids=[], recording_ids=[])
        window._update_navigation()
        assert not page.analysis_scope.isEnabled()
        assert not page.new_scope_project.isHidden()
        dest = tmp_path / "regional.hawkears"
        monkeypatch.setattr(
            QFileDialog, "getSaveFileName", lambda *args: (str(dest), "")
        )
        page.new_scope_project.click()
        new = ProjectDatabase.open(dest).project.get()
        assert new.scope == "canada" and new.recurse
        assert new.resolved_recording_directory(dest) == recordings
        assert window._class_catalog == canada
        assert page.analysis_scope.isEnabled()
        assert not window.analysis_page.location_button.isHidden()
        assert db.project.get().scope == "global"
        assert len(db.analysis.list_runs()) == 1
    finally:
        window.close()
        app.processEvents()


def test_filters_and_bulk_selection_preserve_hidden_targets(app, world, tmp_path):
    dialog = SpeciesDialog(
        world,
        {"birdnet:BN-15"},
        data_root=tmp_path,
        settings={"scope": "global", "model_mode": "birdcode"},
        modes=[("BirdCODE", "birdcode"), ("BirdNET", "birdnet")],
    )
    try:
        wait_for(app, lambda: dialog.model.unsupported is not None)
        assert dialog.proxy.rowCount() == 11560
        for term in ["BN-2922", "EURGOL", "Carduelis carduelis", "European Goldfinch"]:
            dialog.search.setText(term)
            assert dialog.proxy.rowCount() == 1
        dialog.select_supported.click()
        assert dialog.model.selected == {"birdnet:BN-15", "birdnet:BN-2922"}
        dialog.clear_visible.click()
        assert dialog.model.selected == {"birdnet:BN-15"}
        dialog.search.clear()
        dialog.birds_only.click()
        assert dialog.proxy.rowCount() == 9838
        dialog.select_supported.click()
        assert len(dialog.model.selected) == 8921
        dialog.selected_only.click()
        dialog.coverage_filter.setCurrentIndex(
            dialog.coverage_filter.findData("unsupported")
        )
        assert dialog.proxy.rowCount() == 1
        assert "1 unsupported" in dialog.selection_count.text()
        index = dialog.proxy.index(0, 0)
        assert dialog.proxy.setData(
            index, Qt.CheckState.Unchecked.value, Qt.ItemDataRole.CheckStateRole
        )
        assert dialog.proxy.rowCount() == 0
        assert len(dialog.selected_definitions()) == 8920
        dialog.preview_mode.setCurrentIndex(1)
        wait_for(app, lambda: dialog.model.unsupported == set())
        assert len(dialog.selected_definitions()) == 8920
        assert dialog.proxy.rowCount() == 0
    finally:
        dialog.close()


def test_bird_classification_accounts_for_catalog_errors(world, canada):
    assert sum(map(is_bird, canada)) == 383
    birds = {item.common_name for item in world if is_bird(item)}
    assert {
        "Mountain Plover",
        "Chestnut-banded Plover",
        "Sulawesi Crow",
        "Yellow-wattled Bulbul",
    } <= birds
    assert "Black Bear" not in birds


def test_import_adds_unique_matches_and_previews_ambiguous_names(
    tmp_path, app, world, monkeypatch
):
    dialog = SpeciesDialog(world, {"birdnet:BN-3"})
    path = tmp_path / "list.txt"
    path.write_text(
        "eurgol\nBN-2922\nAcanthis cabaret\nSpot-tailed Nightjar\nUnknown entry\n"
    )
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *args: (str(path), ""))
    preview = []

    def confirm(count, unknown, ambiguous):
        preview.append((count, unknown, ambiguous))
        return len(preview) > 1

    monkeypatch.setattr(dialog, "_confirm_import", confirm)
    dialog.search.setText("unrelated")
    dialog.import_button.click()
    assert preview[0] == (2, ["Unknown entry"], ["Spot-tailed Nightjar"])
    assert dialog.model.selected == {"birdnet:BN-3"}
    dialog.import_button.click()
    assert dialog.model.selected == {"birdnet:BN-3", "birdnet:BN-2922", "birdnet:BN-15"}
    dialog.close()


def test_csv_codes_names_and_duplicate_header(tmp_path, world, canada):
    path = tmp_path / "list.csv"
    path.write_text(
        "\ufeffbirdnet_id,ebird_code,scientific_name,common_name\nBN-7862,,,Spot-tailed Nightjar\n,eurgol,,\n,,Acanthis cabaret,\n,,,Common Yellowthroat\n"
    )
    assert match_species(world, read_species_list(path)) == (
        {"birdnet:BN-7862", "birdnet:BN-2922", "birdnet:BN-15", "birdnet:BN-7001"},
        [],
        [],
    )
    path.write_text("BirdNETID,BirdNETIndex\n2922,123\n")
    assert read_species_list(path) == ["BN-2922"]
    path.write_text("species_code,common_name\nCOYE,Common Yellowthroat\n")
    assert match_species(canada, read_species_list(path)) == ({"hawkears:COYE"}, [], [])
    assert match_species(canada, ["comyel", "Geothlypis trichas"]) == (
        {"hawkears:COYE"},
        [],
        [],
    )
    path.write_text("species_code,species_code\nCOYE,WECE\n")
    with pytest.raises(ValueError):
        read_species_list(path)


def test_full_catalog_roundtrip_and_reselection(tmp_path, world):
    db = ProjectDatabase.create(tmp_path / "all.hawkears", "Global", scope="global")
    db.species.set_project_species_from_catalog(world)
    saved = db.species.list_project_species()
    assert len(saved) == len(world)
    ids = {item.canonical_key: item.id for item in saved}
    db.species.set_project_species_from_catalog(world[:10])
    assert {item.id for item in db.species.list_project_species()} == {
        ids[item.canonical_key] for item in world[:10]
    }
