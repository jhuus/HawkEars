import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication  # noqa: E402

from hawkears.gui.services.location_catalog import LocationCatalog  # noqa: E402
from hawkears.gui.ui.location_dialog import LocationDialog  # noqa: E402


def application() -> QApplication:
    return QApplication.instance() or QApplication([])


def test_dialog_restores_hierarchical_region():
    app = application()
    catalog = LocationCatalog(Path("data/locations.db"))
    dialog = LocationDialog(
        catalog,
        {"mode": "region", "region_code": "CA-ON-OT"},
    )

    assert dialog.location_settings() == {
        "mode": "region",
        "region_code": "CA-ON-OT",
        "date_mode": "none",
    }
    dialog.close()
    app.processEvents()


def test_region_all_selects_and_restores_parent_area():
    app = application()
    catalog = LocationCatalog(Path("data/locations.db"))
    dialog = LocationDialog(catalog, {"mode": "region", "region_code": "CA-ON-OT"})
    province, county = [combo for _, combo in dialog.level_rows]

    county.setCurrentText("All")
    assert dialog.location_settings()["region_code"] == "CA-ON"
    restored = LocationDialog(catalog, dialog.location_settings())
    assert restored.location_settings()["region_code"] == "CA-ON"
    assert restored.level_rows[1][1].currentText() == "All"
    restored.close()

    province.setCurrentText("All")
    assert county.isHidden()
    assert dialog.location_settings()["region_code"] == "CA"
    restored = LocationDialog(catalog, dialog.location_settings())
    assert restored.location_settings()["region_code"] == "CA"
    assert restored.level_rows[1][1].isHidden()
    restored.close()

    province.setCurrentText("Ontario")
    assert not county.isHidden()
    assert county.currentText() == "All"
    assert dialog.location_settings()["region_code"] == "CA-ON"
    dialog.country.setCurrentText("United States")
    assert dialog.location_settings()["region_code"] == "US"
    province.setCurrentText("New York")
    assert dialog.location_settings()["region_code"] == "US-NY"
    dialog.close()
    app.processEvents()


def test_dialog_serializes_global_coordinates():
    app = application()
    catalog = LocationCatalog(Path("data/locations.db"))
    dialog = LocationDialog(
        catalog,
        {"mode": "coordinates", "latitude": 45.4215, "longitude": -75.6972},
    )

    assert dialog.location_settings() == {
        "mode": "coordinates",
        "latitude": 45.4215,
        "longitude": -75.6972,
        "region_code": "CA-ON-OT",
        "date_mode": "none",
    }
    dialog.close()
    app.processEvents()


def test_detected_county_has_room_for_wrapped_name():
    app = application()
    catalog = LocationCatalog(Path("data/locations.db"))
    dialog = LocationDialog(
        catalog,
        {"mode": "coordinates", "latitude": 44.63, "longitude": -79.05},
    )

    assert "Kawartha Lakes" in dialog.coordinate_region.text()
    assert (
        dialog.coordinate_region.minimumHeight()
        >= dialog.coordinate_region.fontMetrics().lineSpacing() * 2
    )
    dialog.close()
    app.processEvents()


def test_coordinate_fields_accept_pasted_decimal_values():
    app = application()
    catalog = LocationCatalog(Path("data/locations.db"))
    dialog = LocationDialog(catalog, {"mode": "coordinates"})
    dialog.latitude.setText("45.421500")
    dialog.longitude.setText("-75.697200")

    settings = dialog.location_settings()
    assert settings["latitude"] == 45.4215
    assert settings["longitude"] == -75.6972
    assert settings["region_code"] == "CA-ON-OT"
    dialog.close()
    app.processEvents()


def test_dialog_serializes_specific_date_for_coordinates():
    app = application()
    catalog = LocationCatalog(Path("data/locations.db"))
    dialog = LocationDialog(
        catalog,
        {
            "mode": "coordinates",
            "latitude": 45.4215,
            "longitude": -75.6972,
            "date_mode": "specific",
            "date": "2026-05-18",
        },
    )

    settings = dialog.location_settings()
    assert settings["date_mode"] == "specific"
    assert settings["date"] == "2026-05-18"
    dialog.close()
    app.processEvents()


def test_dialog_serializes_filename_date_for_region():
    app = application()
    catalog = LocationCatalog(Path("data/locations.db"))
    dialog = LocationDialog(
        catalog,
        {
            "mode": "region",
            "region_code": "CA-ON-OT",
            "date_mode": "filename",
        },
    )

    assert dialog.location_settings() == {
        "mode": "region",
        "region_code": "CA-ON-OT",
        "date_mode": "filename",
    }
    dialog.close()
    app.processEvents()


def test_dialog_removes_date_when_location_is_disabled():
    app = application()
    catalog = LocationCatalog(Path("data/locations.db"))
    dialog = LocationDialog(
        catalog,
        {"mode": "none", "date_mode": "specific", "date": "2026-05-18"},
    )

    assert dialog.location_settings() == {"mode": "none"}
    dialog.close()
    app.processEvents()
