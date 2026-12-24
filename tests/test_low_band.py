from unittest.mock import Mock

import numpy as np
import pytest

from hawkears.core.class_manager import ClassManager
from hawkears.core.config import HawkEarsBaseConfig
from hawkears.heuristics.canada import low_band


@pytest.mark.parametrize("mode", ["he", "he+bn", "bc+he", "he+bc+bn"])
@pytest.mark.parametrize(
    "include,exclude,enabled,expected",
    [
        (["AMRO"], [], True, []),
        ([], [], True, []),
        (None, ["Ruffed Grouse", "SPGR"], True, []),
        (["RUGR"], [], False, []),
        (["Ruffed Grouse"], [], True, [(1, 0, 0.80)]),
        (["SPGR"], [], True, [(0, 2, 0.85)]),
        (None, [], True, [(1, 0, 0.80), (0, 2, 0.85)]),
    ],
)
def test_low_band_selection(
    tmp_path, monkeypatch, include, exclude, enabled, expected, mode
):
    cfg = HawkEarsBaseConfig()
    cfg.hawkears.model_mode = mode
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


def test_shared_audio_uses_low_band_checkpoint_settings():
    handler = low_band.LowBandHeuristics.__new__(low_band.LowBandHeuristics)
    handler.enabled = True
    handler.shared_audio = True
    handler.class_indexes = [(0, 1, 0.80)]
    handler.cfg = HawkEarsBaseConfig()
    handler.cfg.audio.convert_to_db = True
    resolved = HawkEarsBaseConfig()
    resolved.audio.convert_to_db = False
    handler.predictor = Mock(cfg=resolved)

    def score(path, start, *, use_loaded_audio):
        assert use_loaded_audio
        handler.predictor.audio.set_config.assert_called_once_with(resolved)
        return None, np.array([[0.95], [0.25]]), [start]

    handler.predictor.get_recording_scores.side_effect = score
    frame_map = np.array([[0.1, 0.2], [0.3, 0.8]])
    handler("grouse.wav", frame_map, 0.0)
    np.testing.assert_allclose(frame_map, [[0.1, 0.95], [0.3, 0.8]])
    assert handler.cfg.audio.convert_to_db


@pytest.mark.parametrize("cached", [False, True])
def test_low_band_floors_apply_before_merge_and_leave_evidence_intact(cached):
    handler = low_band.LowBandHeuristics.__new__(low_band.LowBandHeuristics)
    handler.class_indexes = [(1, 0, 0.80), (0, 1, 0.85)]
    handler.cache_indexes = [1, 0]
    main = np.array(
        [[0.1, 0.2], [0.2, 0.3], [0.98, 0.2], [0.11, 0.12]], dtype=np.float32
    )
    auxiliary = np.array([[0.799, 0.849], [0.80, 0.85], [0.91, 0.95]], dtype=np.float32)
    auxiliary.flags.writeable = False
    coverage = np.ones_like(main, dtype=bool)
    coverage[2, 1] = False
    handler.apply(
        main, auxiliary if cached else auxiliary[:, ::-1], coverage, cached=cached
    )
    np.testing.assert_allclose(
        main, [[0.1, 0.2], [0.80, 0.85], [0.98, 0.2], [0.11, 0.12]]
    )


@pytest.mark.parametrize("mode", ["bn", "bc", "bn+bc"])
def test_external_only_skips_low_band_before_loading_models(mode, monkeypatch):
    cfg = HawkEarsBaseConfig()
    cfg.hawkears.model_mode = mode
    cfg.hawkears.low_band_classifier = True
    init = Mock()
    monkeypatch.setattr(low_band.LowBandHeuristics, "_init_config", init)
    handler = low_band.LowBandHeuristics(cfg, Mock(), None, None, "cpu")
    assert not handler.enabled
    init.assert_not_called()
