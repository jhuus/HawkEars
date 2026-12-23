"""Project metadata persistence."""

import json
import sqlite3
from pathlib import Path
from typing import Mapping, Optional

from hawkears.gui.database.connection import connect, transaction
from hawkears.gui.database.records import (
    PathType,
    Project,
    analysis_settings,
    validate_scope,
)


def stored_settings(connection: sqlite3.Connection) -> dict[str, object]:
    row = connection.execute(
        "SELECT analysis_settings_json FROM project WHERE id = 1"
    ).fetchone()
    if row is None:
        raise LookupError("Project metadata is missing.")
    return analysis_settings(row[0])


def scoped_settings(
    connection: sqlite3.Connection, settings: Mapping[str, object]
) -> dict[str, object]:
    """Bind a settings save or run to the project in the same transaction."""
    scope = stored_settings(connection)["scope"]
    if settings.get("scope", scope) != scope:
        raise ValueError("Analysis scope does not match the project.")
    result = {**settings, "scope": scope}
    if scope == "global":
        result.pop("location", None)
    return result


def _scope_locked(connection: sqlite3.Connection) -> bool:
    return bool(
        connection.execute(
            "SELECT EXISTS(SELECT 1 FROM analysis_run) OR EXISTS(SELECT 1 FROM detection)"
        ).fetchone()[0]
    )


class ProjectRepository:
    def __init__(self, database_path: Path) -> None:
        self.database_path = database_path

    def get(self) -> Project:
        connection = connect(self.database_path, readonly=True)
        try:
            row = connection.execute("SELECT * FROM project WHERE id = 1").fetchone()
            if row is None:
                raise LookupError("Project metadata is missing.")
            return Project(
                name=row["name"],
                description=row["description"],
                analysis_settings_json=row["analysis_settings_json"],
                format_version=row["format_version"],
                created_at=row["created_at"],
                updated_at=row["updated_at"],
                recording_directory=row["recording_directory"],
                recording_path_type=(
                    PathType(row["recording_path_type"])
                    if row["recording_path_type"] is not None
                    else None
                ),
                recurse=bool(row["recurse"]),
            )
        finally:
            connection.close()

    def update(
        self,
        *,
        name: str,
        description: str,
        analysis_settings_json: str,
    ) -> Project:
        with transaction(self.database_path) as connection:
            settings = scoped_settings(connection, json.loads(analysis_settings_json))
            connection.execute(
                """
                UPDATE project
                SET name = ?, description = ?, analysis_settings_json = ?,
                    updated_at = strftime('%Y-%m-%dT%H:%M:%fZ', 'now')
                WHERE id = 1
                """,
                (name.strip(), description, json.dumps(settings, sort_keys=True)),
            )
        return self.get()

    def set_recording_scope(
        self, directory: Optional[Path], *, recurse: bool
    ) -> Project:
        """Set the directory whose audio files belong to this project."""
        if directory is None:
            stored_directory = None
            path_type = None
        else:
            absolute = directory.expanduser().resolve()
            if not absolute.is_dir():
                raise ValueError(f"Recording directory does not exist: {absolute}")
            try:
                stored_directory = str(
                    absolute.relative_to(self.database_path.resolve().parent)
                )
                path_type = PathType.PROJECT_RELATIVE.value
            except ValueError:
                stored_directory = str(absolute)
                path_type = PathType.ABSOLUTE.value

        with transaction(self.database_path) as connection:
            connection.execute(
                """
                UPDATE project
                SET recording_directory = ?, recording_path_type = ?, recurse = ?,
                    updated_at = strftime('%Y-%m-%dT%H:%M:%fZ', 'now')
                WHERE id = 1
                """,
                (stored_directory, path_type, int(recurse)),
            )
        return self.get()

    def set_analysis_settings(self, settings: Mapping[str, object]) -> Project:
        """Persist the editable inference defaults for this project."""
        with transaction(self.database_path) as connection:
            settings_json = json.dumps(
                scoped_settings(connection, settings), sort_keys=True
            )
            connection.execute(
                """
                UPDATE project
                SET analysis_settings_json = ?,
                    updated_at = strftime('%Y-%m-%dT%H:%M:%fZ', 'now')
                WHERE id = 1
                """,
                (settings_json,),
            )
        return self.get()

    def scope_locked(self) -> bool:
        connection = connect(self.database_path, readonly=True)
        try:
            return _scope_locked(connection)
        finally:
            connection.close()

    def set_scope(self, scope: str) -> Project:
        """Change catalogs before analysis, clearing the previous catalog selection."""
        validate_scope(scope)
        with transaction(self.database_path) as connection:
            settings = stored_settings(connection)
            if settings["scope"] != scope:
                if _scope_locked(connection):
                    raise ValueError(
                        "Cannot change scope while the project has runs or detections."
                    )
                # Catalog rows can share eBird codes across scopes. No run or
                # detection references them at this point. Keep custom species.
                connection.execute("DELETE FROM project_species WHERE project_id = 1")
                connection.execute(
                    "DELETE FROM species WHERE source = 'hawkears' AND canonical_key IS NOT NULL"
                )
                settings["scope"] = scope
                settings.pop("location", None)
                settings.pop("songs_only", None)
                connection.execute(
                    """UPDATE project SET analysis_settings_json = ?,
                       updated_at = strftime('%Y-%m-%dT%H:%M:%fZ', 'now') WHERE id = 1""",
                    (json.dumps(settings, sort_keys=True),),
                )
        return self.get()
