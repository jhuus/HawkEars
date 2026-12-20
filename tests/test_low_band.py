from unittest.mock import Mock

import pytest

from hawkears.core.class_manager import ClassManager
from hawkears.core.config import HawkEarsBaseConfig
from hawkears.heuristics.canada import low_band


@pytest.mark.parametrize(
    "include,exclude,enabled,expected",
    [
        (["AMRO"], [], True, []),
        ([], [], True, []),
        (None, ["Ruffed Grouse", "SPGR"], True, []),
        (["RUGR"], [], False, []),
        (["Ruffed Grouse"], [], True, [(1, 0)]),
        (["SPGR"], [], True, [(0, 2)]),
        (None, [], True, [(1, 0), (0, 2)]),
    ],
)
def test_low_band_selection(tmp_path, monkeypatch, include, exclude, enabled, expected):
    cfg = HawkEarsBaseConfig()
    cfg.hawkears.low_band_classifier = enabled
    cfg.misc.ckpt_folder = str(tmp_path)
    (tmp_path / "model.ckpt").touch()
    exclusions = tmp_path / "exclude.txt"
    exclusions.write_text("\n".join(exclude))
    cfg.hawkears.exclude_list = str(exclusions)
    rows = [
        ("Ruffed Grouse", "RUGR", "", ""),
        ("American Robin", "AMRO", "", ""),
        ("Spruce Grouse", "SPGR", "", ""),
    ]
    main = ClassManager(cfg, include, apply_taxonomy=False, class_rows=rows)
    auxiliary = ClassManager(cfg, apply_taxonomy=False, class_rows=rows[::-2])
    init_config = Mock(return_value=cfg)
    manager = Mock(return_value=auxiliary)
    predictor = Mock()
    monkeypatch.setattr(low_band.LowBandHeuristics, "_init_config", init_config)
    monkeypatch.setattr(low_band, "ClassManager", manager)
    monkeypatch.setattr(low_band, "Predictor", predictor)

    handler = low_band.LowBandHeuristics(cfg, main, None, None, "cpu")
    assert handler.enabled == bool(expected)
    if expected:
        assert handler.class_indexes == expected
        predictor.assert_called_once()
    else:
        init_config.assert_not_called()
        manager.assert_not_called()
        predictor.assert_not_called()
