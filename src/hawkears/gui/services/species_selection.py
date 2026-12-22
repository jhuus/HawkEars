"""Identifiers, taxonomy filters and list imports for the target picker."""

from collections import defaultdict
from collections.abc import Iterable, Sequence
import csv
from functools import lru_cache
from pathlib import Path

from hawkears.gui.database.records import SpeciesDefinition


@lru_cache(maxsize=1)
def global_bird_keys() -> frozenset[str]:
    from hawkears.core.global_scope import resource

    # BirdNET's source class disagrees with eBird for these four birds.
    # See region-data/global/README.md. Keep the original catalog unchanged.
    exceptions = {"BN-767", "BN-768", "BN-4442", "BN-10203"}
    with resource("classes.csv").open("r", encoding="utf-8") as stream:
        return frozenset(
            "birdnet:" + row["Code"]
            for row in csv.DictReader(stream)
            if row["Class"] == "Aves" or row["AltCode"] or row["Code"] in exceptions
        )


def is_bird(item: SpeciesDefinition) -> bool:
    if item.canonical_key.startswith("birdnet:"):
        return item.canonical_key in global_bird_keys()
    # Canadian mammal entries lack eBird codes. Amphibians use local codes
    # in the alternate-code column. Domestic Rooster is included as a bird.
    code = item.canonical_key.removeprefix("hawkears:")
    return code == "Rooster" or bool(
        item.ebird_code and not code.startswith(("FROG-", "TOAD-"))
    )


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


def match_species(
    definitions: Sequence[SpeciesDefinition], values: Iterable[str]
) -> tuple[set[str], list[str], list[str]]:
    """Match exact identifiers and never guess between duplicate names."""
    lookup: dict[str, set[str]] = defaultdict(set)
    for item in definitions:
        for label in identifiers(item):
            if label:
                lookup[label.casefold()].add(item.canonical_key)
        if item.canonical_key.startswith("birdnet:"):
            lookup[item.common_name.split(" [BN-")[0].casefold()].add(
                item.canonical_key
            )
    matched: set[str] = set()
    unknown: list[str] = []
    ambiguous: list[str] = []
    entries: dict[str, str] = {}
    for value in values:
        if value.strip():
            entries.setdefault(value.strip().casefold(), value.strip())
    for key, text in entries.items():
        choices = lookup.get(key)
        if not choices:
            unknown.append(text)
        elif len(choices) > 1:
            ambiguous.append(text)
        else:
            matched.update(choices)
    return matched, unknown, ambiguous
