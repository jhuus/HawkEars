import csv
from dataclasses import replace
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QFileDialog, QHeaderView

from hawkears.core.app_paths import ApplicationPaths
from hawkears.gui.database import ProjectDatabase
from hawkears.gui.database.records import ReviewVerdict
from hawkears.gui.ui.main_window import MainWindow, ReportsPage
from hawkears.gui.ui.export_selection import ExportSelection


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def db(tmp_path):
    return ProjectDatabase.create(tmp_path / "reports.hawkears", "Reports")


def add_run(db, files):
    species = (
        db.species.list()[0]
        if db.species.list()
        else db.species.add("American Robin", species_code="AMRO")
    )
    recordings = [
        db.recordings.add(
            db.path.parent / name, recorded_at=stamp, location_name="Marsh"
        )
        for name, stamp, _ in files
    ]
    run = db.analysis.create_run(
        "test", {}, species_ids=[species.id], recording_ids=[r.id for r in recordings]
    )
    items = db.analysis.item_ids(run)
    for r, (_, _, offset) in zip(recordings, files, strict=True):
        item = items[r.id]
        d = db.detections.create_inferred(
            r.id, item, species.id, offset, offset + 3000, 0.93
        )
        db.detections.set_review(d.id, ReviewVerdict.CORRECT)
        db.analysis.set_item_status(item, "completed")
    db.analysis.set_run_status(run, "completed")
    return run


def rows(db, kind, run):
    report = db.detections.validated_report(kind, run)
    return [dict(zip(report.columns, row, strict=True)) for row in report.rows]


def test_first_detection_uses_actual_time_and_local_date(db):
    run = add_run(
        db,
        [
            ("first.wav", "2026-04-15T06:00:00", 121000),
            ("second.wav", "2026-04-15T06:01:00", 1000),
            ("late.wav", "2026-04-15T23:59:59.800-04:00", 250),
            ("next.wav", "2026-04-16T00:00:01-04:00", 0),
        ],
    )
    first = rows(db, "first_detection", run)
    assert [(r["date"], r["recording"], r["start_seconds"]) for r in first] == [
        ("2026-04-15", "second.wav", 1.0),
        ("2026-04-16", "late.wav", 0.25),
    ]
    assert [(r["date"], r["detections"]) for r in rows(db, "date_location", run)] == [
        ("2026-04-15", 2),
        ("2026-04-16", 2),
    ]
    assert (
        next(r for r in rows(db, "recording", run) if r["recording"] == "late.wav")[
            "date"
        ]
        == "2026-04-16"
    )


def test_timestamped_filename_and_unknown_time(db):
    run = add_run(db, [("20261231_235959.wav", None, 1200), ("other.wav", None, 100)])
    assert {r["date"] for r in rows(db, "first_detection", run)} == {
        "2027-01-01",
        "Unknown",
    }


def test_duplicate_recordings_remain_distinct(db):
    run = add_run(
        db,
        [
            ("a/bird.wav", "2026-04-15T06:00:00", 1000),
            ("b/bird.wav", "2026-04-15T06:03:00", 0),
        ],
    )
    records = rows(db, "recording", run)
    assert len(records) == len({r["recording"] for r in records}) == 2
    assert all("bird.wav" in r["recording"] and r["detections"] == 1 for r in records)
    assert rows(db, "first_detection", run)[0]["recording"] == records[0]["recording"]
    assert rows(db, "date_location", run)[0]["recordings"] == 2


def test_queue_and_project_scope(app, db, tmp_path, monkeypatch):
    old = add_run(db, [("one.wav", None, 0)])
    new = add_run(db, [("two.wav", None, 0)])
    db.review_queues.create(
        "First",
        old,
        db.species.list()[0].id,
        min_score=0,
        max_per_recording=3,
        min_spacing_ms=0,
        ordering="score",
    )
    other = ProjectDatabase.create(tmp_path / "other.hawkears", "Other")
    add_run(other, [("three.wav", None, 0)])
    latest = add_run(other, [("four.wav", None, 0)])
    window = MainWindow(class_catalog=[], application_paths=ApplicationPaths(tmp_path))
    monkeypatch.setattr(window, "_remember_project", lambda path: None)
    page = window.reports_page
    try:
        window._activate_project("Reports", database=db)
        window._load_reports()
        assert page.current_run_id() == new
        assert page.queue_table.rowCount() == 0
        assert page.queue_report.isHidden()
        for selected, count in [(old, 1), (new, 0), (None, 1), (old, 1)]:
            page.run.setCurrentIndex(page.run.findData(selected))
            assert page.queue_table.rowCount() == count
        window._activate_project("Other", database=other)
        window._load_reports()
        assert page.current_run_id() == latest
        assert not page.queue_table.rowCount()
    finally:
        window.close()
        app.processEvents()


def test_preview_singular_and_plural(app):
    widget = ExportSelection()
    for labels, text in [
        (None, "1 matching detection"),
        (1, "1 label from 1 matching detection"),
        (2, "2 labels from 1 matching detection"),
    ]:
        widget._preview_ready(widget._generation, (1, labels), "")
        assert widget.preview.text() == text


def test_report_order_and_column_help(app, db, tmp_path, monkeypatch):
    run = add_run(db, [("a_very_long_recording_name.wav", None, 0)])
    summary = db.detections.report_summary(run)
    item = replace(
        summary.species[0], species_name="Zebra", species_code="ZEB", detection_count=20
    )
    page = ReportsPage()
    page.set_summary(replace(summary, species=(*summary.species, item)))
    page.table.sortItems(1, Qt.DescendingOrder)
    target = tmp_path / "sorted.csv"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *args: (str(target), ""))
    page._export_csv()
    with target.open(encoding="utf-8") as f:
        exported = list(csv.reader(f))[1:]
    assert [row[:2] for row in exported] == [
        ["Zebra", "ZEB"],
        ["American Robin", "AMRO"],
    ]
    assert "uncertain" in page.confirmed_value.toolTip().lower()
    page.set_validated_report(db.detections.validated_report("recording", run))
    assert (
        page.validated_table.verticalHeader().sectionResizeMode(0)
        == QHeaderView.ResizeMode.ResizeToContents
    )
    assert page.validated_table.item(0, 0).toolTip() == "a_very_long_recording_name.wav"
    page.set_validated_report(db.detections.validated_report("score_accuracy", run))
    assert "uncertain" in page.validated_table.horizontalHeaderItem(8).toolTip().lower()
    page.close()
