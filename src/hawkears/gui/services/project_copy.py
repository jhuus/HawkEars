"""Discover legacy projects and upgrade independent SQLite snapshots."""

from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
import os
import shutil
import sqlite3

from PySide6.QtCore import QSettings

from hawkears.core.app_paths import default_data_directory
from hawkears.gui.database import ProjectDatabase
from hawkears.gui.database.connection import connect, transaction


def legacy_projects() -> list[Path]:
    """Prefer recent projects, including ones saved outside the data directory."""
    settings = QSettings("HawkEars", "HawkEars")
    recent = settings.value("recentProjects", []) or []
    if isinstance(recent, str):
        recent = [recent]
    root = settings.value("dataDirectory") or default_data_directory(
        application_name="HawkEars"
    )
    folder = Path(root).expanduser() / "projects"
    candidates = [Path(value) for value in recent]
    try:
        candidates.extend(sorted(folder.iterdir()))
    except OSError:
        pass  # The old installation may have been removed or disconnected.
    projects = {}
    for path in candidates:
        try:
            if path.suffix.lower() == ".hawkears" and path.is_file():
                projects[path.resolve()] = None
        except (OSError, RuntimeError):
            continue
    return list(projects)


def target_exists(target: Path) -> bool:
    """Never attach an orphaned SQLite journal to a newly copied database."""
    return any(
        os.path.lexists(str(target) + ext) for ext in ("", "-wal", "-shm", "-journal")
    )


def copy_project(source: Path, directory: Path) -> Path:
    """Upgrade a private snapshot, then publish without replacing another file."""
    source = source.resolve(strict=True)
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / source.name
    if target_exists(target):
        raise FileExistsError(target)
    with TemporaryDirectory(dir=directory) as staging:
        snapshot = Path(staging) / source.name
        # SQLite backup includes committed changes still in the source WAL.
        with (
            closing(connect(source, readonly=True)) as original,
            closing(sqlite3.connect(snapshot)) as destination,
        ):
            original.backup(destination)

        ProjectDatabase.open(snapshot)
        # Relative paths are anchored at the original database, not the copy.
        with transaction(snapshot) as db:
            db.create_function(
                "original_path", 1, lambda path: str(source.parent / path)
            )
            db.execute(
                """UPDATE project SET recording_directory = original_path(recording_directory),
                   recording_path_type = 'absolute' WHERE recording_path_type = 'project_relative'"""
            )
            db.execute(
                """UPDATE recording SET path = original_path(path), path_type = 'absolute'
                   WHERE path_type = 'project_relative'"""
            )

        # All writable connections have closed and checkpointed the private WAL.
        if target_exists(target):
            raise FileExistsError(target)
        try:
            os.link(snapshot, target)
        except FileExistsError:
            raise
        except OSError:
            # FAT and some network shares don't support hard links.
            with snapshot.open("rb") as src, target.open("xb") as dst:
                try:
                    shutil.copyfileobj(src, dst)
                    dst.flush()
                except BaseException:
                    dst.close()
                    target.unlink(missing_ok=True)
                    raise
    return target
