from pathlib import Path

import pytest

from hawkears.gui.services.class_catalog import (
    ClassCatalogError,
    load_class_catalog,
)


def write_catalog(path: Path, content: str) -> Path:
    path.write_text(content, encoding="utf-8")
    return path


def test_load_catalog_hides_non_species_classes(tmp_path: Path):
    path = write_catalog(
        tmp_path / "classes.csv",
        "Name,Code,AltName,AltCode\n"
        "Marsh Wren,MAWR,Cistothorus palustris,marwre\n"
        "Canine,Canine,Canine,Canine\n"
        "Noise,Noise,Noise,Noise\n"
        "Insects,Insects,Insects,Insects\n"
        "Swamp Sparrow,SWSP,Melospiza georgiana,swaspa\n"
        "Other,Other,Other,Other\n"
        "Speech,Speech,Speech,Speech\n"
        "Squirrel,Squirrel,Squirrel,Squirrel\n",
    )

    definitions = load_class_catalog(path)

    assert [definition.common_name for definition in definitions] == [
        "Marsh Wren",
        "Swamp Sparrow",
    ]
    assert [definition.model_class_index for definition in definitions] == [0, 4]
    assert definitions[0].canonical_key == "hawkears:MAWR"


def test_catalog_requires_expected_columns(tmp_path: Path):
    path = write_catalog(tmp_path / "classes.csv", "name,code\nMarsh Wren,MAWR\n")

    with pytest.raises(ClassCatalogError, match="must contain the columns"):
        load_class_catalog(path)


def test_catalog_applies_taxonomy_with_stable_model_key(tmp_path: Path):
    catalog = write_catalog(
        tmp_path / "classes.csv",
        "Name,Code,AltName,AltCode\nBarred Owl,BADO,Strix varia,brdowl\n",
    )
    taxonomy = write_catalog(
        tmp_path / "taxonomy.csv",
        "model_code,name,code,alt_name,alt_code\nBADO,,BAOW,,\n",
    )

    definitions = load_class_catalog(catalog, taxonomy)

    assert definitions[0].canonical_key == "hawkears:BADO"
    assert definitions[0].species_code == "BAOW"
    assert definitions[0].common_name == "Barred Owl"
    assert definitions[0].scientific_name == "Strix varia"


def test_development_catalog_accepts_directory_column(tmp_path: Path):
    catalog = write_catalog(
        tmp_path / "classes.csv",
        "Name,Code,AltName,AltCode,Dir\n"
        "Black Bear,Bear,Ursus americanus,,Bear\n"
        "California Scrub-Jay,CASJ,Aphelocoma californica,cowscj1,\n",
    )
    definitions = load_class_catalog(catalog, include_birdcode=True)
    assert [item.species_code for item in definitions] == ["Bear", "CASJ", "WECE"]
    assert definitions[0].ebird_code == "Bear"


def test_canadian_catalog_upgrades_legacy_selection_in_memory(tmp_path: Path):
    from hawkears.core.package_regions import default_package_region, package_resources

    packaged = package_resources(default_package_region()).joinpath(
        "data", "classes.csv"
    )
    current = load_class_catalog(Path(str(packaged)), include_birdcode=True)
    expected = {item.species_code for item in current}
    assert len(current) == len(expected) == 431
    assert {"CASJ", "WECE", "Bear", "SQRL-GRAY", "Moose", "Dog"} <= expected

    original = (
        "Name,Code,AltName,AltCode\n"
        "Canine,Canine,Canine,Canine\n"
        "Squirrel,Squirrel,Squirrel,Squirrel\n"
        "Barn Owl,BANO,Tyto furcata,brnowl\n"
        "Barred Owl,BADO,Strix varia,brdowl\n"
    )
    catalog = write_catalog(tmp_path / "classes.csv", original)
    upgraded = load_class_catalog(catalog, include_birdcode=True)
    assert len(upgraded) == len(current)
    assert {item.species_code for item in upgraded} == expected
    assert (
        next(item for item in upgraded if item.species_code == "ABOW").canonical_key
        == "hawkears:ABOW"
    )
    assert catalog.read_text() == original
