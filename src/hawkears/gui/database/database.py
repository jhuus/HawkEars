"""Facade for creating and opening HawkEars project databases."""

import json
from pathlib import Path

from hawkears.gui.database.connection import transaction
from hawkears.gui.database.errors import InvalidProjectError, OriginalSpeciesError
from hawkears.gui.database.records import (
    ReviewVerdict,
    SpeciesDefinition,
    validate_scope,
)
from hawkears.gui.database.repositories import (
    AnalysisRepository,
    DetectionRepository,
    ImportRepository,
    ProjectRepository,
    RecordingRepository,
    ReviewQueueRepository,
    SpeciesRepository,
)
from hawkears.gui.database.schema import migrate, validate


class ProjectDatabase:
    """A lightweight handle that creates thread-safe, short-lived repositories."""

    def __init__(self, path: Path) -> None:
        self.path = path.expanduser().resolve()
        self.project = ProjectRepository(self.path)
        self.species = SpeciesRepository(self.path)
        self.recordings = RecordingRepository(self.path)
        self.review_queues = ReviewQueueRepository(self.path)
        self.analysis = AnalysisRepository(self.path)
        self.imports = ImportRepository(self.path)
        self.detections = DetectionRepository(self.path)

    def save_review(
        self,
        detection_id: int,
        verdict: ReviewVerdict,
        *,
        correction: SpeciesDefinition | None,
        notes: str,
    ) -> None:
        """Commit the species, revision, verdict and all queue states together."""
        with transaction(self.path) as connection:
            detection = self.detections.get_in(connection, detection_id)
            target_id = detection.original.species_id
            revision_notes = (
                "Species restored to original identification during review."
            )
            if verdict is ReviewVerdict.INCORRECT and correction is not None:
                target_id = self.species.ensure_catalog_species_in(
                    connection, correction
                ).id
                if target_id == detection.original.species_id:
                    raise OriginalSpeciesError
                revision_notes = "Species corrected during review."
            if detection.current.species_id != target_id:
                self.detections.revise_in(
                    connection, detection_id, species_id=target_id, notes=revision_notes
                )
            self.detections.set_review_in(connection, detection_id, verdict, notes=notes)
            self.review_queues.recalculate_for_detection_in(connection, detection_id)

    @classmethod
    def create(
        cls, path: Path, name: str, *, scope: str = "canada"
    ) -> "ProjectDatabase":
        """Create a new project file and its initial metadata."""
        resolved = path.expanduser().resolve()
        settings = json.dumps({"scope": validate_scope(scope)})
        if resolved.exists():
            raise FileExistsError(f"Project already exists: {resolved}")
        if not name.strip():
            raise ValueError("Project name cannot be empty.")
        resolved.parent.mkdir(parents=True, exist_ok=True)
        migrate(resolved)
        try:
            with transaction(resolved) as connection:
                connection.execute(
                    "INSERT INTO project(id, name, analysis_settings_json) VALUES (1, ?, ?)",
                    (name.strip(), settings),
                )
        except Exception:
            # A schema without its required project row is never a usable project.
            resolved.unlink(missing_ok=True)
            raise
        validate(resolved)
        return cls(resolved)

    @classmethod
    def open(cls, path: Path) -> "ProjectDatabase":
        """Validate, migrate, and open an existing project file."""
        resolved = path.expanduser().resolve()
        validate(resolved)
        migrate(resolved)
        validate(resolved)
        return cls(resolved)

    @staticmethod
    def is_project(path: Path) -> bool:
        try:
            validate(path.expanduser().resolve())
        except (InvalidProjectError, OSError):
            return False
        return True
