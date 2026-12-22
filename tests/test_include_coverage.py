import pytest

from britekit.core.exceptions import InferenceError
from hawkears.core import analyzer
from hawkears.core.config import HawkEarsBaseConfig


@pytest.fixture
def cfg(tmp_path, monkeypatch):
    config = HawkEarsBaseConfig()
    config.hawkears.taxonomy_file = None
    config.hawkears.exclude_list = None
    config.hawkears.model_mode = "bc"
    catalog = tmp_path / "classes.csv"
    catalog.write_text(
        "Name,Code,AltName,AltCode\n"
        "Common Yellowthroat,COYE,Geothlypis trichas,comyel\n"
        "Green Frog,FROG-GREN,Lithobates clamitans,FROG-GREN\n"
        "American Bullfrog,FROG-BULL,Lithobates catesbeianus,FROG-BULL\n"
    )
    config.hawkears.class_catalog = str(catalog)
    monkeypatch.setattr(
        analyzer,
        "prepare_birdnet",
        lambda cfg: (None, {}, 2, {"FROG-GREN": 0, "FROG-BULL": 1}),
    )
    return config


def test_mixed_file_rejects_all_unsupported_and_unknown_labels(cfg, tmp_path):
    include = tmp_path / "include.txt"
    include.write_text("COYE\nGreen Frog\nLithobates catesbeianus\nunknown-code\n")
    cfg.hawkears.include_list = str(include)
    with pytest.raises(InferenceError) as exc:
        analyzer.Analyzer(cfg)
    message = str(exc.value)
    assert "Green Frog (FROG-GREN)" in message
    assert "American Bullfrog (FROG-BULL)" in message
    assert "unknown-code" in message
    assert "COYE" not in message


def test_no_include_allows_partial_catalog(cfg):
    analyzer.Analyzer(cfg)


def test_positive_weight_in_any_family_is_enough(cfg):
    cfg.hawkears.model_mode = "bc+bn"
    analyzer.Analyzer(cfg, {"comyel", "FROG-BULL"})
    with pytest.raises(InferenceError, match="FROG-GREN"):
        analyzer.Analyzer(cfg, {"COYE", "FROG-GREN"})
    cfg.hawkears.model_mode = "bn"
    analyzer.Analyzer(cfg, {"FROG-GREN"})


def test_global_selection_checks_installed_hawkears_codes(cfg, monkeypatch):
    cfg.hawkears.model_mode = "he"
    monkeypatch.setattr(
        analyzer,
        "checkpoint_class_rows",
        lambda cfg: [("Common Yellowthroat", "COYE", "Geothlypis trichas", "comyel")],
    )
    analyzer.Analyzer(cfg, {"BN-7001"}, scope="global")
    with pytest.raises(InferenceError) as exc:
        analyzer.Analyzer(cfg, {"BN-7001", "BN-3", "BN-7092"}, scope="global")
    assert "BN-3" in str(exc.value) and "BN-7092" in str(exc.value)
    assert "BN-7001" not in str(exc.value)


@pytest.mark.parametrize(
    "field, goldfinch",
    [("codes", "eurgol"), ("alt_codes", "BN-2922")],
)
def test_global_code_labels_preserve_model_ids(cfg, monkeypatch, field, goldfinch):
    cfg.hawkears.model_mode = "bn"
    cfg.infer.label_field = field
    monkeypatch.setattr(
        analyzer,
        "prepare_birdnet",
        lambda cfg, mapping: (None, {}, 2, {"BN-2922": 0, "BN-15": 1}),
    )
    run = analyzer.Analyzer(cfg, {"eurgol", "BN-15"}, scope="global")
    manager = run.class_mgr
    assert manager.class_info_by_label_field(goldfinch).model_code == "BN-2922"
    # Acanthis cabaret has no eBird code in the global catalog.
    assert manager.class_info_by_label_field("BN-15").model_code == "BN-15"
    assert cfg.infer.label_field == field
