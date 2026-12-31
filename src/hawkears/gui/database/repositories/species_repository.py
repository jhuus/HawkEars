"""Species catalog and project target persistence."""

import sqlite3
from pathlib import Path
from typing import List, Optional, Sequence

from hawkears.gui.database.connection import connect, transaction
from hawkears.gui.database.records import Species, SpeciesDefinition, SpeciesSource
from hawkears.gui.database.repositories.project_repository import stored_settings


def _check_catalog(
    connection: sqlite3.Connection, definitions: Sequence[SpeciesDefinition]
) -> None:
    scope = stored_settings(connection)["scope"]
    prefix = "birdnet:" if scope == "global" else "hawkears:"
    if any(not item.canonical_key.startswith(prefix) for item in definitions):
        raise ValueError("Species catalog does not match the project scope.")


def _species_from_row(row) -> Species:  # type: ignore[no-untyped-def]
    return Species(
        id=row["id"],
        canonical_key=row["canonical_key"],
        class_name=row["class_name"],
        common_name=row["common_name"],
        scientific_name=row["scientific_name"],
        species_code=row["species_code"],
        ebird_code=row["ebird_code"],
        model_class_index=row["model_class_index"],
        source=SpeciesSource(row["source"]),
    )


class SpeciesRepository:
    def __init__(self, database_path: Path) -> None:
        self.database_path = database_path

    def add(
        self,
        common_name: str,
        *,
        source: SpeciesSource = SpeciesSource.CUSTOM,
        canonical_key: Optional[str] = None,
        class_name: Optional[str] = None,
        scientific_name: Optional[str] = None,
        species_code: Optional[str] = None,
        ebird_code: Optional[str] = None,
        model_class_index: Optional[int] = None,
    ) -> Species:
        with transaction(self.database_path) as connection:
            cursor = connection.execute(
                """
                INSERT INTO species(
                    canonical_key, class_name, common_name, scientific_name,
                    species_code, ebird_code, model_class_index, source
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    canonical_key,
                    class_name,
                    common_name.strip(),
                    scientific_name,
                    species_code,
                    ebird_code,
                    model_class_index,
                    source.value,
                ),
            )
            if cursor.lastrowid is None:
                raise RuntimeError("SQLite did not return the new species ID.")
            species_id = cursor.lastrowid
        return self.get(species_id)

    def get(self, species_id: int) -> Species:
        connection = connect(self.database_path, readonly=True)
        try:
            row = connection.execute(
                "SELECT * FROM species WHERE id = ?", (species_id,)
            ).fetchone()
            if row is None:
                raise LookupError(f"Species {species_id} does not exist.")
            return _species_from_row(row)
        finally:
            connection.close()

    def ensure_catalog_species(self, definition: SpeciesDefinition) -> Species:
        """Upsert one supported class without changing project target species."""
        with transaction(self.database_path) as connection:
            return self.ensure_catalog_species_in(connection, definition)

    @staticmethod
    def ensure_catalog_species_in(
        connection: sqlite3.Connection, definition: SpeciesDefinition
    ) -> Species:
        _check_catalog(connection, [definition])
        connection.execute(
            """
            INSERT INTO species(
                canonical_key, class_name, common_name, scientific_name,
                species_code, ebird_code, model_class_index, source
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(canonical_key) DO UPDATE SET
                class_name = excluded.class_name,
                common_name = excluded.common_name,
                scientific_name = excluded.scientific_name,
                species_code = excluded.species_code,
                ebird_code = excluded.ebird_code,
                model_class_index = excluded.model_class_index,
                source = excluded.source
            """,
            (
                definition.canonical_key,
                definition.class_name,
                definition.common_name,
                definition.scientific_name,
                definition.species_code,
                definition.ebird_code,
                definition.model_class_index,
                definition.source.value,
            ),
        )
        row = connection.execute(
            "SELECT * FROM species WHERE canonical_key = ?",
            (definition.canonical_key,),
        ).fetchone()
        if row is None:
            raise RuntimeError("Could not read the saved species.")
        return _species_from_row(row)

    def list(self) -> list[Species]:
        connection = connect(self.database_path, readonly=True)
        try:
            return [
                _species_from_row(row)
                for row in connection.execute(
                    "SELECT * FROM species ORDER BY common_name COLLATE NOCASE"
                )
            ]
        finally:
            connection.close()

    def refresh_global_names(self, definitions: Sequence[SpeciesDefinition]) -> None:
        """Update catalog labels in place, retaining project IDs and custom names."""
        by_key = {item.canonical_key: item for item in definitions}
        with transaction(self.database_path) as connection:
            saved = connection.execute("""
                SELECT id, canonical_key, common_name FROM species
                WHERE source = 'hawkears' AND canonical_key LIKE 'birdnet:%'
                  AND common_name = class_name
                """).fetchall()
            changes = []
            for row in saved:
                item = by_key.get(row["canonical_key"])
                if item and item.common_name != row["common_name"]:
                    changes.append((item.common_name, item.class_name, row["id"]))
            if changes:
                connection.executemany(
                    "UPDATE species SET common_name = ?, class_name = ? WHERE id = ?",
                    changes,
                )

    def reconcile_catalog_keys(self, definitions: Sequence[SpeciesDefinition]) -> None:
        """Refresh missing alternate codes and renamed keys without replacing IDs."""
        by_key = {item.canonical_key: item for item in definitions}
        by_ebird = {item.ebird_code: item for item in definitions if item.ebird_code}
        with transaction(self.database_path) as connection:
            saved = connection.execute(
                "SELECT id, canonical_key, ebird_code, species_code, scientific_name "
                "FROM species WHERE source = 'hawkears'"
            ).fetchall()
            for row in saved:
                current = by_key.get(row["canonical_key"])
                if current is not None:
                    if current.ebird_code and not row["ebird_code"]:
                        connection.execute(
                            "UPDATE species SET ebird_code = ? WHERE id = ?",
                            (current.ebird_code, row["id"]),
                        )
                    continue
                item = by_ebird.get(row["ebird_code"])
                if item is None or not (
                    (item.species_code and row["species_code"] == item.species_code)
                    or (
                        item.scientific_name
                        and row["scientific_name"] == item.scientific_name
                    )
                ):
                    continue
                connection.execute(
                    """
                    UPDATE species SET canonical_key = ?, class_name = ?, common_name = ?,
                        scientific_name = ?, species_code = ?, model_class_index = ?
                    WHERE id = ? AND NOT EXISTS (
                        SELECT 1 FROM species WHERE canonical_key = ?
                    )
                    """,
                    (
                        item.canonical_key,
                        item.class_name,
                        item.common_name,
                        item.scientific_name,
                        item.species_code,
                        item.model_class_index,
                        row["id"],
                        item.canonical_key,
                    ),
                )

    def set_project_species(self, species_ids: Sequence[int]) -> None:
        unique_ids = list(dict.fromkeys(species_ids))
        with transaction(self.database_path) as connection:
            connection.execute("DELETE FROM project_species WHERE project_id = 1")
            connection.executemany(
                "INSERT INTO project_species(project_id, species_id) VALUES (1, ?)",
                ((species_id,) for species_id in unique_ids),
            )

    def set_project_species_from_catalog(
        self, definitions: Sequence[SpeciesDefinition]
    ) -> None:
        """Upsert supported classes and make them the project's target species."""
        with transaction(self.database_path) as connection:
            _check_catalog(connection, definitions)
            connection.executemany(
                """
                INSERT INTO species(
                    canonical_key, class_name, common_name, scientific_name,
                    species_code, ebird_code, model_class_index, source
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(canonical_key) DO UPDATE SET
                    class_name = excluded.class_name,
                    common_name = excluded.common_name,
                    scientific_name = excluded.scientific_name,
                    species_code = excluded.species_code,
                    ebird_code = excluded.ebird_code,
                    model_class_index = excluded.model_class_index,
                    source = excluded.source
                """,
                (
                    (
                        item.canonical_key,
                        item.class_name,
                        item.common_name,
                        item.scientific_name,
                        item.species_code,
                        item.ebird_code,
                        item.model_class_index,
                        item.source.value,
                    )
                    for item in definitions
                ),
            )
            connection.execute("DELETE FROM project_species WHERE project_id = 1")
            connection.executemany(
                """INSERT INTO project_species(project_id, species_id)
                   SELECT 1, id FROM species WHERE canonical_key = ?""",
                ((item.canonical_key,) for item in definitions),
            )

    def has_project_species(self) -> bool:
        """Avoid materializing the entire catalog for navigation checks."""
        connection = connect(self.database_path, readonly=True)
        try:
            return (
                connection.execute(
                    "SELECT 1 FROM project_species WHERE project_id = 1 LIMIT 1"
                ).fetchone()
                is not None
            )
        finally:
            connection.close()

    def list_project_species(self) -> List[Species]:
        connection = connect(self.database_path, readonly=True)
        try:
            return [_species_from_row(row) for row in connection.execute("""
                    SELECT species.*
                    FROM species
                    JOIN project_species ON project_species.species_id = species.id
                    WHERE project_species.project_id = 1
                    ORDER BY species.common_name COLLATE NOCASE
                    """)]
        finally:
            connection.close()

    def list_for_analysis_run(self, run_id: int) -> List[Species]:
        """Return the immutable target-species snapshot for an analysis run."""
        connection = connect(self.database_path, readonly=True)
        try:
            return [
                _species_from_row(row)
                for row in connection.execute(
                    """
                SELECT species.*
                FROM species
                JOIN analysis_run_species
                  ON analysis_run_species.species_id = species.id
                WHERE analysis_run_species.analysis_run_id = ?
                ORDER BY species.common_name COLLATE NOCASE
                """,
                    (run_id,),
                )
            ]
        finally:
            connection.close()
