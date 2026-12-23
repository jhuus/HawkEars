"""Identifiers, taxonomy filters and list imports for project catalogs."""

from collections.abc import Iterable, Sequence
import csv
from functools import lru_cache
from pathlib import Path

from hawkears.gui.database.records import SpeciesDefinition


@lru_cache(maxsize=1)
def _global_classes() -> dict[str, str]:
    from hawkears.core.global_scope import resource

    # BirdNET's source class disagrees with eBird for these four birds.
    # See region-data/global/README.md. Keep the original catalog unchanged.
    exceptions = {"BN-767", "BN-768", "BN-4442", "BN-10203"}
    with resource("classes.csv").open("r", encoding="utf-8") as stream:
        return {
            f"birdnet:{row['Code']}": (
                "Aves" if row["AltCode"] or row["Code"] in exceptions else row["Class"]
            )
            for row in csv.DictReader(stream)
        }


def supports_songs_only(canonical_key: str | None) -> bool:
    """Match the embedded Canadian model code even after a taxonomy rename."""
    from hawkears.core.songs_only import song_thresholds

    return bool(
        canonical_key
        and canonical_key.startswith("hawkears:")
        and canonical_key.removeprefix("hawkears:") in song_thresholds()
    )


def species_class(item: SpeciesDefinition) -> str | None:
    if item.canonical_key.startswith("birdnet:"):
        return _global_classes().get(item.canonical_key)
    code = item.canonical_key.removeprefix("hawkears:")
    if code.startswith(("FROG-", "TOAD-")):
        return "Amphibia"
    # Canadian mammals repeat their species code in the alternate column.
    # Rooster is the only bird that follows the same convention.
    if code == "Rooster":
        return "Aves"
    if not item.ebird_code:
        return None
    return "Mammalia" if item.ebird_code in (code, item.species_code) else "Aves"


def identifiers(item: SpeciesDefinition) -> tuple[str, ...]:
    return (
        item.common_name,
        item.scientific_name or "",
        item.species_code or "",
        item.ebird_code or "",
        item.canonical_key.partition(":")[2],
    )


def read_species_list(path: Path) -> list[str]:
    with path.open(encoding="utf-8-sig", newline="") as source:
        if path.suffix.lower() == ".txt":
            return list(source)
        if path.suffix.lower() != ".csv":
            raise ValueError("Choose a .txt or .csv file.")
        reader = csv.DictReader(source, strict=True)
        headers = [name.strip().casefold() for name in reader.fieldnames or ()]
        headers = ["birdnet_id" if name == "birdnetid" else name for name in headers]
        reader.fieldnames = headers
        columns = [
            name
            for name in (
                "birdnet_id",
                "species_code",
                "ebird_code",
                "scientific_name",
                "common_name",
            )
            if name in headers
        ]
        if not columns or any(headers.count(name) != 1 for name in columns):
            raise ValueError(
                "Use unique CSV headers including common_name, scientific_name, species_code, ebird_code or birdnet_id."
            )
        values = []
        for row in reader:
            for name in columns:
                value = (row[name] or "").strip()
                if value:
                    if name == "birdnet_id" and value.isdecimal():
                        value = f"BN-{value}"
                    values.append(value)
                    break
        return values


class SpeciesLookup:
    """Resolve unique catalog identifiers without guessing between names."""

    def __init__(self, definitions: Sequence[SpeciesDefinition]):
        self._labels: dict[str, SpeciesDefinition | None] = {}
        self._exact: dict[str, SpeciesDefinition | None] = {}
        for item in definitions:
            labels = [*identifiers(item), item.class_name]
            if item.canonical_key.startswith("birdnet:"):
                labels.append(item.common_name.split(" [BN-")[0])
            for label in labels:
                if not label:
                    continue
                label = label.strip()
                for index, key in (
                    (self._labels, label.casefold()),
                    (self._exact, label),
                ):
                    if index.setdefault(key, item) is not item:
                        index[key] = None

    def resolve(self, label: str) -> SpeciesDefinition | None:
        label = label.strip()
        # Some scientific names in CLI output differ only in capitalization.
        return self._labels.get(label.casefold()) or self._exact.get(label)

    def __contains__(self, label: str) -> bool:
        return label.strip().casefold() in self._labels


def match_species(
    definitions: Sequence[SpeciesDefinition], values: Iterable[str]
) -> tuple[set[str], list[str], list[str]]:
    """Match exact identifiers and never guess between duplicate names."""
    lookup = SpeciesLookup(definitions)
    matched: set[str] = set()
    unknown: list[str] = []
    ambiguous: list[str] = []
    unresolved: dict[str, str] = {}
    for value in values:
        text = value.strip()
        if not text:
            continue
        item = lookup.resolve(text)
        if item is not None:
            matched.add(item.canonical_key)
        else:
            unresolved.setdefault(text.casefold(), text)
    for text in unresolved.values():
        (ambiguous if text in lookup else unknown).append(text)
    return matched, unknown, ambiguous
