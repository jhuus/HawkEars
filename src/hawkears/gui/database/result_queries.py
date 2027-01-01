"""Bounded queries for the Results table and Review navigation."""

import sqlite3
from dataclasses import dataclass, replace
from pathlib import Path
from threading import Event
from unicodedata import combining, normalize

from hawkears.gui.database.connection import connect
from hawkears.gui.database.records import DetectionResult, ReviewVerdict
from hawkears.gui.recording_time import detection_time_of_day, recording_start_seconds

RESULT_SELECT = """
SELECT detection.id AS detection_id,
       analysis_run.id AS analysis_run_id,
       analysis_run.name AS analysis_run_name,
       species.common_name AS species_name,
       species.id AS species_id,
       species.scientific_name, species.species_code, species.ebird_code,
       CASE WHEN species.canonical_key LIKE 'birdnet:%'
            THEN substr(species.canonical_key, 9) END AS birdnet_id,
       detection.score,
       recording.display_name AS recording_name,
       detection_revision.start_ms,
       detection_revision.end_ms,
       coalesce(
           analysis_item.recorded_at,
           recording.recorded_at,
           CASE WHEN json_extract(
               analysis_run.settings_json,
               '$.location.date_mode'
           ) = 'specific' THEN json_extract(
               analysis_run.settings_json,
               '$.location.date'
           ) END
       ) AS recorded_at,
       coalesce(
           analysis_item.latitude,
           recording.latitude,
           json_extract(
               analysis_run.settings_json,
               '$.location.latitude'
           )
       ) AS latitude,
       coalesce(
           analysis_item.longitude,
           recording.longitude,
           json_extract(
               analysis_run.settings_json,
               '$.location.longitude'
           )
       ) AS longitude,
       coalesce(
           analysis_item.region_code,
           recording.region_code,
           json_extract(
               analysis_run.settings_json,
               '$.location.region_code'
           )
       ) AS region_code,
       coalesce(
           analysis_item.location_name,
           recording.location_name
       ) AS location_name,
       review.verdict AS review_verdict,
       coalesce(review.notes, '') AS review_notes
"""

_RECORDING_JOINS = """
FROM detection
JOIN detection_revision
  ON detection_revision.id = detection.current_revision_id
JOIN species ON species.id = detection_revision.species_id
JOIN recording ON recording.id = detection.recording_id
LEFT JOIN analysis_item
  ON analysis_item.id = detection.analysis_item_id
"""

_REVIEW_JOIN = "LEFT JOIN review ON review.detection_id = detection.id"
RESULT_JOINS = f"""
{_RECORDING_JOINS}
LEFT JOIN analysis_run ON analysis_run.id = analysis_item.analysis_run_id
{_REVIEW_JOIN}
"""
QUEUE_RESULT_JOINS = f"""
{_RECORDING_JOINS}
JOIN review_queue_item ON review_queue_item.detection_id = detection.id
JOIN review_queue ON review_queue.id = review_queue_item.review_queue_id
JOIN analysis_run ON analysis_run.id = review_queue.analysis_run_id
{_REVIEW_JOIN}
"""


def result_from_row(row: sqlite3.Row) -> DetectionResult:
    return DetectionResult(
        detection_id=row["detection_id"],
        analysis_run_id=row["analysis_run_id"],
        analysis_run_name=row["analysis_run_name"],
        species_name=row["species_name"],
        species_code=row["species_code"],
        scientific_name=row["scientific_name"],
        birdnet_id=row["birdnet_id"],
        ebird_code=row["ebird_code"],
        score=row["score"],
        recording_name=row["recording_name"],
        start_ms=row["start_ms"],
        end_ms=row["end_ms"],
        recorded_at=row["recorded_at"],
        latitude=row["latitude"],
        longitude=row["longitude"],
        region_code=row["region_code"],
        location_name=row["location_name"],
        review_verdict=(
            ReviewVerdict(row["review_verdict"])
            if row["review_verdict"] is not None
            else None
        ),
        review_notes=row["review_notes"],
    )


def _fold_search(text: str) -> str:
    """Compare names without case or accents, preserving the displayed text."""
    folded = text.casefold()
    if folded.isascii():
        return folded
    return "".join(char for char in normalize("NFD", folded) if not combining(char))


def result_location(
    location_name: str | None,
    region_code: str | None,
    latitude: float | None,
    longitude: float | None,
) -> str:
    place = location_name or region_code
    if place:
        return place
    if latitude is not None and longitude is not None:
        return f"{latitude:.4f}, {longitude:.4f}"
    return "—"


_LOCATION = "result_location(location_name, region_code, latitude, longitude)"
_DATE = "coalesce(substr(recorded_at, 1, 10), '—')"
_STATE = """CASE WHEN queue_state = 'skipped' THEN 'skipped'
            ELSE coalesce(review_verdict, 'unreviewed') END"""
_SORT_COLUMNS = (
    ("species_name",),
    ("coalesce(score, -1.0)",),
    ("recording_name", "start_ms"),
    (_DATE,),
    ("coalesce(detection_clock(recorded_at, recording_name, start_ms), '—')",),
    (_LOCATION,),
    ("start_ms", "end_ms"),
    (f"review_label({_STATE})",),
)
_QUEUE_ORDERS = {
    "queue": ("queue_position",),
    "score": ("-coalesce(score, -1.0)", "lower(recording_name)", "start_ms"),
    "chronological": ("lower(recording_name)", "start_ms"),
}


@dataclass(frozen=True)
class ResultQuery:
    run_id: int | None = None
    queue_id: int | None = None
    queue_order: str = "queue"
    search: str = ""
    species: str | None = None
    review_state: str = ""
    sort_column: int = 1
    descending: bool = True
    review_labels: tuple[tuple[str, str], ...] = ()

    @property
    def sort_keys(self) -> tuple[str, ...]:
        columns = (
            _SORT_COLUMNS[self.sort_column]
            if self.queue_id is None
            else _QUEUE_ORDERS[self.queue_order]
        )
        tie_breaker = "detection_id" if self.ascending else "-detection_id"
        return (*columns, tie_breaker)

    @property
    def ascending(self) -> bool:
        return self.queue_id is not None or not self.descending

    def source(self) -> tuple[str, tuple[int, ...]]:
        if self.queue_id is not None:
            return (
                f"""{RESULT_SELECT}, review_queue_item.state AS queue_state,
                       review_queue_item.position AS queue_position
                   {QUEUE_RESULT_JOINS}
                   WHERE review_queue_item.review_queue_id = ?""",
                (self.queue_id,),
            )
        base = f"{RESULT_SELECT}, NULL AS queue_state {RESULT_JOINS}"
        if self.run_id is None:
            return base, ()
        return f"{base} WHERE analysis_item.analysis_run_id = ?", (self.run_id,)

    def matches(self) -> tuple[str, tuple[str, ...]]:
        clauses = []
        params = []
        if self.search:
            clauses.append(
                "(instr(fold(species_name), ?) OR instr(fold(recording_name), ?) "
                "OR instr(fold(coalesce(scientific_name, '')), ?) "
                "OR lower(species_code) = ? OR lower(ebird_code) = ? OR lower(birdnet_id) = ? "
                f"OR instr(fold({_DATE}), ?) OR instr(fold({_LOCATION}), ?))"
            )
            # Keep identifiers exact. A bare combining mark must not become
            # an empty substring, which SQLite would match in every row.
            term = _fold_search(self.search) or self.search
            code = self.search.lower()
            params.extend((term, term, term, code, code, code, term, term))
        if self.species is not None:
            clauses.append("species_name = ?")
            params.append(self.species)
        if self.review_state == "reviewed":
            clauses.append(f"({_STATE}) NOT IN ('unreviewed', 'skipped')")
        elif self.review_state:
            clauses.append(f"({_STATE}) = ?")
            params.append(self.review_state)
        return " AND ".join(clauses) or "1", tuple(params)


@dataclass(frozen=True)
class ResultPage:
    detections: list[DetectionResult]
    skipped: set[int]
    species: tuple[str, ...]
    total: int
    offset: int


@dataclass(frozen=True)
class ReviewPosition:
    detection_id: int
    ordinal: int
    total: int
    next_id: int | None


def _open_query(path: Path, query: ResultQuery, cancel: Event) -> sqlite3.Connection:
    db = connect(path, readonly=True)
    db.set_progress_handler(cancel.is_set, 1000)
    # Large sorts and the review sequence can spill to disk.
    db.execute("PRAGMA temp_store = FILE")
    db.create_function("fold", 1, _fold_search, deterministic=True)
    db.create_function("result_location", 4, result_location, deterministic=True)
    db.create_function("detection_clock", 3, detection_time_of_day, deterministic=True)
    labels = dict(query.review_labels)
    db.create_function("review_label", 1, lambda state: labels.get(state, state))
    return db


def _species(db: sqlite3.Connection, source: str, params: tuple) -> tuple[str, ...]:
    return tuple(
        row[0]
        for row in db.execute(
            f"SELECT DISTINCT species_name FROM ({source}) ORDER BY species_name",
            params,
        )
    )


def queue_metadata(path: Path, run_id: int, cancel: Event) -> dict[int, set[str]]:
    """Collect available grouping metadata per species off the GUI thread."""
    query = ResultQuery(run_id=run_id)
    db = _open_query(path, query, cancel)
    try:
        source, params = query.source()
        available: dict[int, set[str]] = {}
        for row in db.execute(
            f"""SELECT DISTINCT species_id, recording_name, recorded_at, location_name,
                       region_code, latitude, longitude
                FROM ({source}) WHERE score IS NOT NULL""",
            params,
        ):
            fields = available.setdefault(row["species_id"], set())
            clock = (
                recording_start_seconds(row["recorded_at"], row["recording_name"])
                is not None
            )
            if clock:
                fields.add("clock")
            if (
                row["location_name"]
                or row["region_code"]
                or (row["latitude"] is not None and row["longitude"] is not None)
            ):
                fields.add("location")
                if row["recorded_at"]:
                    fields.add("location_date")
                if clock:
                    fields.add("location_clock")
        return available
    finally:
        db.close()


class ResultsPager:
    """Cache ordered IDs on disk and read each page in a fresh snapshot."""

    def __init__(self) -> None:
        self._db: sqlite3.Connection | None = None
        self._path: Path | None = None
        self._query: ResultQuery | None = None
        self._version: int | None = None
        self._species: tuple[str, ...] = ()
        self._total = 0

    def close(self) -> None:
        if self._db is not None:
            self._db.close()
            self._db = None
        self._version = None

    def fetch(
        self,
        path: Path,
        query: ResultQuery,
        size: int,
        offset: int,
        cancel: Event,
        *,
        focus_id: int | None = None,
    ) -> ResultPage:
        if self._db is None or (path, query) != (self._path, self._query):
            self.close()
            self._db = _open_query(path, query, cancel)
            self._path, self._query = path, query
        db = self._db
        db.set_progress_handler(cancel.is_set, 1000)
        source, params = query.source()
        try:
            db.execute("BEGIN")
            version = db.execute("PRAGMA main.data_version").fetchone()[0]
            if version != self._version:
                self._species = _species(db, source, params)
                if query.species is not None and query.species not in self._species:
                    query = replace(query, species=None)
                matches, match_params = query.matches()
                direction = "ASC" if query.ascending else "DESC"
                order = ", ".join(f"{key} {direction}" for key in query.sort_keys)
                db.execute("DROP TABLE IF EXISTS temp.result_order")
                db.execute("""CREATE TEMP TABLE result_order (
                    ordinal INTEGER PRIMARY KEY, detection_id INTEGER UNIQUE
                )""")
                self._total = db.execute(
                    f"""INSERT INTO result_order (detection_id)
                        SELECT detection_id FROM ({source}) WHERE {matches}
                        ORDER BY {order}""",
                    (*params, *match_params),
                ).rowcount
                self._version = version
            if focus_id is not None:
                row = db.execute(
                    "SELECT ordinal FROM result_order WHERE detection_id = ?",
                    (focus_id,),
                ).fetchone()
                if row is not None:
                    offset = (row[0] - 1) // size * size
            offset = min(offset, (max(self._total, 1) - 1) // size * size)
            # The ordinal range is the outer loop. Each row resolves its details
            # by primary key, regardless of its position or the selected sort.
            rows = db.execute(
                f"""SELECT result.* FROM result_order AS page
                    CROSS JOIN ({source}) AS result
                    WHERE page.ordinal BETWEEN ? AND ?
                      AND result.detection_id = page.detection_id
                    ORDER BY page.ordinal""",
                (*params, offset + 1, offset + size),
            ).fetchall()
            db.commit()
            return ResultPage(
                [result_from_row(row) for row in rows],
                {
                    row["detection_id"]
                    for row in rows
                    if row["queue_state"] == "skipped"
                },
                self._species,
                self._total,
                offset,
            )
        except Exception:
            self.close()
            raise


class ReviewSequence:
    """Keep session order on disk and check each successor against live filters."""

    def __init__(self) -> None:
        self._db: sqlite3.Connection | None = None
        self._query = ResultQuery()
        self._total = 0

    def close(self) -> None:
        if self._db is not None:
            self._db.close()
            self._db = None

    def start(
        self, path: Path, query: ResultQuery, detection_id: int, cancel: Event
    ) -> ReviewPosition | None:
        self.close()
        source, source_params = query.source()
        matches, match_params = query.matches()
        direction = "ASC" if query.ascending else "DESC"
        order = ", ".join(f"{key} {direction}" for key in query.sort_keys)
        db = _open_query(path, query, cancel)
        try:
            db.execute("""CREATE TEMP TABLE review_sequence (
                       ordinal INTEGER PRIMARY KEY, detection_id INTEGER UNIQUE
                   )""")
            result = db.execute(
                f"""INSERT INTO review_sequence
                    SELECT row_number() OVER (ORDER BY {order}), detection_id
                    FROM ({source}) WHERE {matches}""",
                (*source_params, *match_params),
            )
            self._total = result.rowcount
            db.commit()
            self._db = db
            self._query = query
            return self.position(detection_id, cancel)
        except Exception:
            self._db = None
            db.close()
            raise

    def position(self, detection_id: int, cancel: Event) -> ReviewPosition | None:
        db = self._db
        if db is None:
            return None
        db.set_progress_handler(cancel.is_set, 1000)
        row = db.execute(
            "SELECT ordinal FROM review_sequence WHERE detection_id = ?",
            (detection_id,),
        ).fetchone()
        if row is None:
            return None
        ordinal = row[0]
        source, source_params = self._query.source()
        matches, match_params = self._query.matches()
        # The correlated lookup only tests each ordered candidate until one matches.
        successor = db.execute(
            f"""SELECT sequence.detection_id FROM review_sequence AS sequence
                WHERE ordinal > ? AND EXISTS (
                    SELECT 1 FROM ({source}) AS result
                    WHERE result.detection_id = sequence.detection_id AND ({matches})
                )
                ORDER BY ordinal LIMIT 1""",
            (ordinal, *source_params, *match_params),
        ).fetchone()
        return ReviewPosition(
            detection_id, ordinal, self._total, successor[0] if successor else None
        )

    def advance(self, detection_id: int, cancel: Event) -> ReviewPosition | None:
        current = self.position(detection_id, cancel)
        if current is None or current.next_id is None:
            return None
        return self.position(current.next_id, cancel)
