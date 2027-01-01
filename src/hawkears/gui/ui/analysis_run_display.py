"""Consistent labels and saved details for analysis runs across GUI pages."""

import json
from datetime import datetime

from PySide6.QtCore import QCoreApplication

from hawkears.core.model_modes import parse_model_mode
from hawkears.gui.database.records import AnalysisRunSummary, analysis_settings


def run_label(run: AnalysisRunSummary) -> str:
    name = run.name or QCoreApplication.translate(
        "AnalysisRunDisplay", "Run %1"
    ).replace("%1", str(run.id))
    status = {
        "pending": QCoreApplication.translate("AnalysisRunDisplay", "Pending"),
        "running": QCoreApplication.translate("AnalysisRunDisplay", "Running"),
        "completed": QCoreApplication.translate("AnalysisRunDisplay", "Completed"),
        "failed": QCoreApplication.translate("AnalysisRunDisplay", "Failed"),
        "cancelled": QCoreApplication.translate("AnalysisRunDisplay", "Cancelled"),
    }.get(run.status, run.status)
    return f"{name} · {status} · {run.created_at[:10]}"


def detection_count_text(count: int) -> str:
    if count == 1:
        return QCoreApplication.translate("AnalysisRunDisplay", "1 detection")
    return QCoreApplication.translate("AnalysisRunDisplay", "%n detections", None, count)


def run_counts(run: AnalysisRunSummary) -> str:
    return (
        QCoreApplication.translate(
            "AnalysisRunDisplay", "%1/%2 recordings completed · %3"
        )
        .replace("%1", str(run.completed_recordings))
        .replace("%2", str(run.total_recordings))
        .replace("%3", detection_count_text(run.detection_count))
    )


def run_configuration(run: AnalysisRunSummary) -> str:
    scope = (
        QCoreApplication.translate("AnalysisRunDisplay", "Global")
        if run.scope == "global"
        else QCoreApplication.translate("AnalysisRunDisplay", "Canada / Northern USA")
    )
    if run.imported:
        models = QCoreApplication.translate("AnalysisRunDisplay", "Imported results")
    else:
        settings = analysis_settings(run.settings_json)
        mode = str(settings.get("model_mode", "hawkears"))
        names = {"hawkears": "HawkEars", "birdcode": "BirdCODE", "birdnet": "BirdNET"}
        try:
            models = " + ".join(names[family] for family in parse_model_mode(mode))
        except ValueError:
            models = mode
        if run.scope == "canada" and settings.get("songs_only"):
            models += " · " + QCoreApplication.translate(
                "AnalysisRunDisplay", "Songs only"
            )
    return f"{scope} · {models}"


def _format_duration(template: str, seconds: int) -> str:
    hours, remainder = divmod(seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    return (
        template.replace("%1", str(hours))
        .replace("%2", f"{minutes:02d}")
        .replace("%3", f"{seconds:02d}")
    )


def _timing_lines(run: AnalysisRunSummary) -> list[str]:
    timing = run.timing
    if run.imported or timing is None:
        return []
    parts = [
        QCoreApplication.translate(
            "AnalysisRunDisplay", "Initialization time %1 s"
        ).replace("%1", f"{timing.initialization_seconds:.1f}"),
        _format_duration(
            QCoreApplication.translate(
                "AnalysisRunDisplay", "Inference time %1 h %2 m %3 s"
            ),
            round(timing.inference_seconds),
        ),
    ]
    if timing.speed is not None:
        parts.append(
            QCoreApplication.translate(
                "AnalysisRunDisplay", "Processing speed %1× real time"
            ).replace("%1", f"{timing.speed:.1f}")
        )
    if run.timed_recordings < run.completed_recordings:
        parts.append(
            QCoreApplication.translate(
                "AnalysisRunDisplay",
                "Timing available for %1 of %2 completed recordings",
            )
            .replace("%1", str(run.timed_recordings))
            .replace("%2", str(run.completed_recordings))
        )
    return parts


def run_summary(run: AnalysisRunSummary) -> str:
    return "\n".join(filter(None, (run_counts(run), " · ".join(_timing_lines(run)))))


def run_details(run: AnalysisRunSummary) -> str:
    lines = [
        run_label(run),
        run_configuration(run),
        run_counts(run),
        *_timing_lines(run),
    ]
    if run.timing and not run.imported:
        lines.append(
            QCoreApplication.translate(
                "AnalysisRunDisplay", "Audio processed %1 s"
            ).replace("%1", f"{run.timing.audio_seconds:.2f}")
        )
    if not run.imported and run.started_at and run.finished_at:
        started = datetime.fromisoformat(run.started_at)
        finished = datetime.fromisoformat(run.finished_at)
        seconds = max(0, int((finished - started).total_seconds()))
        lines.append(
            _format_duration(
                QCoreApplication.translate(
                    "AnalysisRunDisplay", "Elapsed time: %1 h %2 m %3 s"
                ),
                seconds,
            )
        )
    if run.error_message:
        lines.extend(
            [
                "",
                QCoreApplication.translate("AnalysisRunDisplay", "Error"),
                run.error_message,
            ]
        )
    settings = analysis_settings(run.settings_json)
    labels = {
        "min_score": QCoreApplication.translate(
            "AnalysisRunDisplay", "Score threshold"
        ),
        "max_models": QCoreApplication.translate(
            "AnalysisRunDisplay", "HawkEars models"
        ),
        "bn_overlap": QCoreApplication.translate(
            "AnalysisRunDisplay", "BirdNET overlap (seconds)"
        ),
        "num_threads": QCoreApplication.translate(
            "AnalysisRunDisplay", "Worker threads"
        ),
        "segment_len": QCoreApplication.translate(
            "AnalysisRunDisplay", "Fixed label length (seconds)"
        ),
        "min_label_length": QCoreApplication.translate(
            "AnalysisRunDisplay", "Minimum label length (seconds)"
        ),
        "max_label_length": QCoreApplication.translate(
            "AnalysisRunDisplay", "Maximum label length (seconds)"
        ),
        "location": QCoreApplication.translate(
            "AnalysisRunDisplay", "Location settings"
        ),
    }
    lines.extend(
        ["", QCoreApplication.translate("AnalysisRunDisplay", "Saved run settings")]
    )
    try:
        families = parse_model_mode(str(settings.get("model_mode", "hawkears")))
    except ValueError:
        families = ()
    for key, value in settings.items():
        if key == "bn_overlap" and "birdnet" not in families:
            continue
        if key == "max_models" and "hawkears" not in families:
            continue
        if key in {"scope", "model_mode", "songs_only"}:
            continue
        if isinstance(value, dict):
            value = json.dumps(value, indent=2, ensure_ascii=False)
        elif value is None:
            value = QCoreApplication.translate("AnalysisRunDisplay", "Not set")
        lines.append(f"{labels.get(key, key)}: {value}")
    return "\n".join(lines)
