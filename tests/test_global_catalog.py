"""Check the global catalog without requiring either model installation."""

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "region-data" / "global"


def rows(name):
    with (ROOT / f"{name}.csv").open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def test_global_catalog_alignment():
    catalog = rows("classes")
    mapping = json.loads((ROOT / "birdcode-mapping.json").read_bytes())["classes"]
    assert len(catalog) == len(mapping) == 11560
    assert list(mapping) == [row["Code"] for row in catalog]
    assert len({row["AltName"] for row in catalog}) == len(catalog)
    aliases = {}
    active = set()
    for index, row in enumerate(catalog):
        assert int(row["BirdNETIndex"]) == index
        assert row["Code"] == "BN-" + row["BirdNETID"]
        entry = mapping[row["Code"]]
        if not entry["enabled"]:
            assert not entry["labels"] and entry["aggregation"] is None
            continue
        labels = entry["labels"]
        assert labels
        assert entry["aggregation"] == ("direct" if len(labels) == 1 else "maximum")
        for label in labels:
            assert label not in active
            active.add(label)
            if label != row["AltName"]:
                aliases[label] = row["Code"]
    assert set(mapping["BN-427"]["labels"]) == {
        "Ailuroedus melanotis",
        "Ailuroedus astigmaticus",
        "Ailuroedus jobiensis",
    }
    assert aliases == {r["BirdCODE"]: r["Code"] for r in rows("birdcode-aliases")}
    review = rows("birdcode-review")
    assert {r["BirdCODE"] for r in review} == {
        label
        for entry in mapping.values()
        for label in entry.get("review_candidates", [])
    }
    for row in review:
        assert row["Status"] in {"disabled", "exact retained"}
        assert (row["BirdCODE"] in active) == (row["Status"] == "exact retained")
    inactive = [r["BirdCODE"] for r in review if r["Status"] == "disabled"]
    inactive.extend(r["BirdCODE"] for r in rows("birdcode-unmatched"))
    assert not active.intersection(inactive)
    assert len(active) + len(set(inactive)) == len(active) + len(inactive) == 9422


def test_global_hawkears_mapping():
    data = json.loads((ROOT / "hawkears-mapping.json").read_bytes())
    canada = json.loads((ROOT.parent / "canada/birdnet-mapping.json").read_bytes())
    catalog = {row["Code"]: row for row in rows("classes")}
    assert data["birdnet"] == canada["birdnet"]
    assert list(data["classes"]) == list(catalog)
    sources = set()
    aliases = set()
    for code, entry in data["classes"].items():
        if not entry["enabled"]:
            assert not entry["labels"] and entry["aggregation"] is None
            continue
        (source,) = entry["labels"]
        assert source not in sources
        sources.add(source)
        assert entry["aggregation"] == "direct"
        regional = canada["classes"][source]
        assert code in {f"BN-{label['id']}" for label in regional["labels"]}
        proxies = {"SQRL-FLY": "BN-7092", "Rooster": "BN-6804", "Speech": "BN-12375"}
        if source in proxies:
            assert entry["match_type"] == "proxy"
            assert code == proxies[source]
            assert not data["classes"]["BN-7091"]["enabled"]
        elif entry["match_type"] == "exact":
            assert entry["source_scientific_name"] == catalog[code]["AltName"]
        else:
            assert (
                entry["match_type"] == regional["match_type"] == "scientific_name_alias"
            )
            assert len(regional["labels"]) == 1
            aliases.add(source)
    excluded = set(data["unmapped_sources"])
    assert excluded == {
        "Insects",
        "Noise",
        "Other",
        "Skunk",
        "TUPU",
    }
    assert not sources & excluded
    assert sources | excluded == set(canada["classes"])
    assert len(sources) == 430 and len(aliases) == 12
    assert data["hawkears"]["class_count"] == len(sources | excluded) == 435


def test_global_projection_resolves_codes_and_missing_coverage():
    import numpy as np
    from hawkears.core.global_scope import GlobalCatalog

    catalog = GlobalCatalog()
    assert len({row[0] for row in catalog.rows}) == len(catalog.rows)
    assert len({row[3] for row in catalog.rows}) == len(catalog.rows)
    projection = catalog.projection(["Speech", "Noise", "SQRL-FLY", "Rooster"])
    scores = projection.apply(np.array([[0.2, 1.0, 0.4, 0.6]]))
    assert projection.coverage.sum() == 3
    assert not projection.coverage[catalog.indices["BN-7091"]]
    for code, expected in (("BN-12375", 0.2), ("BN-7092", 0.4), ("BN-6804", 0.6)):
        assert scores[0, catalog.indices[code]] == expected


def test_global_birdnet_identity():
    from hawkears.core.global_scope import GlobalCatalog

    catalog = GlobalCatalog()
    entries = catalog.birdnet_mapping()["classes"]
    for i, (_, code, scientific, _) in enumerate(catalog.rows):
        assert entries[code]["labels"] == [
            {"index": i, "id": int(code[3:]), "scientific_name": scientific}
        ]


def test_old_global_include_lists_keep_matching_common_and_scientific_names(tmp_path):
    from hawkears.core.class_manager import ClassManager
    from hawkears.core.config import HawkEarsBaseConfig
    from hawkears.core.global_scope import GlobalCatalog

    cfg = HawkEarsBaseConfig()
    include = tmp_path / "include.txt"
    exclude = tmp_path / "exclude.txt"
    include.write_text("Alces alces\namerican beaver\nagile gibbon\nHomo sapiens\n")
    exclude.write_text("agile gibbon\n")
    cfg.hawkears.include_list = str(include)
    cfg.hawkears.exclude_list = str(exclude)
    manager = ClassManager(
        cfg,
        class_rows=list(GlobalCatalog.read_rows()),
        apply_taxonomy=False,
        casefold_common_names=True,
    )
    assert not manager.unknown_labels
    assert {item.name for item in manager.included_classes()} == {
        "Moose",
        "American Beaver",
        "Human",
    }
