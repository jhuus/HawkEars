import json
import numpy as np
import pytest

from britekit.core.exceptions import InferenceError
from hawkears.core.config_loader import get_config
from hawkears.core.model_modes import (
    combine_scores,
    family_weights,
    load_weight_overrides,
    ensemble_metadata,
    parse_model_mode,
    regional_class_rows,
)


def test_combination_uses_only_available_model_scores():
    hawk = np.array([[0.8, 0.6], [0.4, 0.9], [0.3, 0.5], [0.2, 0.1]])
    bird = np.array([[0.2, 0.9], [0.7, 0.6], [0.9, 0.7], [0.9, 0.4]])
    scores, coverage = combine_scores(
        [
            (hawk, np.array([True, True, False, False]), np.array([True, True])),
            (bird, np.array([True, False, True, False]), np.array([True, False])),
        ]
    )
    np.testing.assert_allclose(scores, [[0.5, 0.6], [0.4, 0.9], [0.9, 0], [0, 0]])
    np.testing.assert_array_equal(
        coverage, [[True, True], [True, True], [True, False], [False, False]]
    )


def test_three_families_receive_equal_weight_when_available():
    maps = [
        (
            np.array([[0.9, 0.6], [0.9, 0.6]]),
            np.array([True, False]),
            np.array([True, True]),
        ),
        (
            np.array([[0.3, 0.9], [0.3, 0.9]]),
            np.array([True, True]),
            np.array([True, False]),
        ),
        (
            np.array([[0.0, 0.2], [0.0, 0.2]]),
            np.array([True, True]),
            np.array([True, True]),
        ),
    ]
    scores, coverage = combine_scores(maps)
    np.testing.assert_allclose(scores, [[0.4, 0.4], [0.15, 0.2]])
    np.testing.assert_array_equal(coverage, True)
    cropped, cropped_coverage = combine_scores(maps, first_frame=1)
    np.testing.assert_allclose(cropped, [[0, 0], [0.15, 0.2]])
    np.testing.assert_array_equal(cropped_coverage, [[False, False], [True, True]])
    with pytest.raises(InferenceError, match="share a grid"):
        combine_scores([*maps, (maps[0][0][:1], *maps[0][1:])])


@pytest.fixture
def weight_table(tmp_path):
    cfg = get_config(data_root=tmp_path)
    path = tmp_path / "data" / "ensemble-weights.json"
    path.parent.mkdir(exist_ok=True)
    weights = {
        "class0": {"hawkears": 0},
        "class1": {"birdcode": 1 / 3},
        "class2": {"birdcode": 0},
    }
    path.write_text(json.dumps({"format_version": 1, "weights": weights}))
    return load_weight_overrides(cfg, ("hawkears", "birdcode", "birdnet"))


@pytest.mark.parametrize(
    "entry",
    [
        {"unknown": 1},
        {"birdnet": -1},
        {"birdcode": True},
        {"hawkears": float("inf")},
        [],
    ],
)
def test_invalid_ensemble_weights(tmp_path, entry):
    cfg = get_config(data_root=tmp_path)
    path = tmp_path / "custom.json"
    cfg.hawkears.ensemble_weights_file = str(path)
    path.write_text(json.dumps({"format_version": 1, "weights": {"A": entry}}))
    assert load_weight_overrides(cfg, ("hawkears",)) == {}
    with pytest.raises(ValueError):
        load_weight_overrides(cfg, ("hawkears", "birdcode"))


def test_species_weights_follow_class_order_and_selected_families(weight_table):
    codes = ["class0", "class1", "class2", "default"]
    coverage = np.ones(len(codes), dtype=bool)
    maps = [
        (np.full((1, len(codes)), value), np.ones(1, dtype=bool), coverage)
        for value in (0.9, 0.3, 0.6)
    ]
    families = ("hawkears", "birdcode", "birdnet")
    for count, expected in [
        (2, [0.3, 0.75, 0.9, 0.6]),
        (3, [0.45, 4.8 / 7, 0.75, 0.6]),
    ]:
        scores, available = combine_scores(
            maps[:count], weights=family_weights(families[:count], codes, weight_table)
        )
        np.testing.assert_allclose(scores, [expected])
        assert available.all()

    assert family_weights(("birdcode",), codes, weight_table) is None
    # Missing HawkEars coverage cannot turn a zero-weight BirdCODE score into a target.
    maps[0][1][:] = False
    scores, available = combine_scores(
        maps[:2], weights=family_weights(families[:2], codes, weight_table)
    )
    np.testing.assert_array_equal(available, [[True, True, False, True]])
    np.testing.assert_allclose(scores, [[0.3, 0.3, 0, 0.3]])


@pytest.mark.parametrize(
    ("families", "expected", "overrides"),
    [
        (("hawkears", "birdnet"), [0.6, 0.75], {"class0": {"hawkears": 0}}),
        (("birdcode", "birdnet"), [0.45, 0.525], {"class1": {"birdcode": 1 / 3}}),
    ],
)
def test_birdnet_pair_weights_and_manifest(families, expected, overrides, weight_table):
    codes = ["class0", "class1"]
    values = {"hawkears": 0.9, "birdcode": 0.3, "birdnet": 0.6}
    maps = [
        (np.full((1, 2), values[family]), np.ones(1, bool), np.ones(2, bool))
        for family in families
    ]
    scores, available = combine_scores(
        maps, weights=family_weights(families, codes, weight_table)
    )
    np.testing.assert_allclose(scores, [expected])
    assert available.all()
    assert (
        ensemble_metadata(families, codes, weight_table)["weight_overrides"]
        == overrides
    )
    assert (
        ensemble_metadata(families[:1], codes, weight_table)["weight_overrides"] == {}
    )


@pytest.mark.parametrize(
    ("mode", "expected"),
    [
        ("combined", ("hawkears", "birdcode")),
        ("he+bc", ("hawkears", "birdcode")),
        ("hawkears", ("hawkears",)),
        ("birdcode", ("birdcode",)),
        ("bn", ("birdnet",)),
        ("birdnet+he", ("hawkears", "birdnet")),
        ("he+bc+bn", ("hawkears", "birdcode", "birdnet")),
        ("bc+he+bn", ("hawkears", "birdcode", "birdnet")),
    ],
)
def test_parse_model_mode(mode, expected):
    assert parse_model_mode(mode) == expected


@pytest.mark.parametrize("mode", ["he+hawkears", "he+", "", "combined+bn", "cat"])
def test_invalid_model_mode(mode):
    with pytest.raises(ValueError, match="Invalid model mode"):
        parse_model_mode(mode)


def test_external_models_use_regional_catalog_without_checkpoints(tmp_path):
    yaml_dir = tmp_path / "yaml"
    yaml_dir.mkdir()
    (yaml_dir / "default.yaml").write_text(
        "infer:\n  birdcode_platt_slope: 1.25\n  birdnet_platt_slope: 1.5\n"
        "hawkears:\n  birdnet_platt_intercept: -0.25\n",
        encoding="utf-8",
    )
    cfg = get_config(data_root=tmp_path)
    assert cfg.hawkears.birdcode_platt_slope == 1.25
    assert cfg.hawkears.birdnet_platt_slope == 1.5
    assert cfg.hawkears.birdnet_platt_intercept == -0.25
    codes = {row[1] for row in regional_class_rows(cfg)}
    assert {"CASJ", "WECE", "Rooster"} <= codes


def test_birdnet_overlap_under_infer_in_defaults_and_overrides(tmp_path):
    yaml_dir = tmp_path / "yaml"
    yaml_dir.mkdir()
    (yaml_dir / "default.yaml").write_text(
        "infer:\n  birdnet_overlap_seconds: 0.0\n", encoding="utf-8"
    )
    assert get_config(data_root=tmp_path).hawkears.birdnet_overlap_seconds == 0.0

    override = tmp_path / "override.yaml"
    override.write_text("infer:\n  birdnet_overlap_seconds: 0.75\n", encoding="utf-8")
    assert (
        get_config(str(override), data_root=tmp_path).hawkears.birdnet_overlap_seconds
        == 0.75
    )

    override.write_text(
        "infer:\n  birdnet_overlap_seconds: 0.75\n"
        "hawkears:\n  birdnet_overlap_seconds: 1.5\n",
        encoding="utf-8",
    )
    assert (
        get_config(str(override), data_root=tmp_path).hawkears.birdnet_overlap_seconds
        == 1.5
    )


def test_birdnet_uses_logit_pooling(monkeypatch):
    from unittest.mock import Mock
    from hawkears.core.config import HawkEarsBaseConfig
    from hawkears.core.model_modes import load_birdnet

    predictor = Mock()
    monkeypatch.setattr("britekit.BirdNetPredictor", predictor)
    cfg = HawkEarsBaseConfig()
    load_birdnet(cfg, ["A"], ("test.pt", {}, 1, {"A": 0}), device="cpu")
    assert predictor.call_args.kwargs["overlap_pooling"] == "logit"


def test_external_predictors_keep_mps_with_coreml_enabled(tmp_path, monkeypatch):
    monkeypatch.setattr("hawkears.core.config_loader.find_spec", lambda name: object())
    from unittest.mock import Mock
    from hawkears.core.config_loader import get_config
    from hawkears.core.model_modes import load_birdcode, load_birdnet

    monkeypatch.setattr("britekit.util.get_device", lambda: "mps")
    birdcode, birdnet = Mock(), Mock()
    monkeypatch.setattr("britekit.BirdCodePredictor", birdcode)
    monkeypatch.setattr("britekit.BirdNetPredictor", birdnet)
    cfg = get_config(data_root=tmp_path)
    assert cfg.infer.coreml
    cfg.hawkears.birdcode_checkpoint = str(tmp_path)
    (tmp_path / "checkpoint").mkdir()
    for name in ("config.json", "checkpoint/best_model.pt", "checkpoint/labels.txt"):
        (tmp_path / name).touch()
    load_birdcode(cfg, ["A"], mapping={"format_version": 1, "classes": {}})
    load_birdnet(cfg, ["A"], ("test.pt", {}, 1, {"A": 0}))
    assert birdcode.call_args.kwargs["device"] == "mps"
    assert birdnet.call_args.kwargs["device"] == "mps"


def test_mps_without_coremltools_uses_pytorch(tmp_path, monkeypatch):
    from hawkears.core.config_loader import get_config, get_config_with_dict

    monkeypatch.setattr("britekit.util.get_device", lambda: "mps")
    monkeypatch.setattr("hawkears.core.config_loader.find_spec", lambda name: None)
    cfg = get_config(data_root=tmp_path)
    assert not cfg.infer.coreml
    assert cfg.infer.max_models == 2
    assert not get_config_with_dict(
        {"infer": {"coreml": True}}, data_root=tmp_path
    ).infer.coreml
