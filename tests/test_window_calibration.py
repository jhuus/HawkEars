import numpy as np
import pytest
from britekit.core.exceptions import InferenceError
from britekit.core.score_labeler import ScoreLabeler

from hawkears.core.config import HawkEarsBaseConfig
from hawkears.core.model_modes import parse_model_mode
from hawkears.core.window_calibration import WindowScoreLabeler, window_calibration


def labeler(mode, count, *, seconds=4, overlap=1, scope="canada", threshold=0.1):
    cfg = HawkEarsBaseConfig()
    cfg.train.sed_fps = 4
    cfg.infer.max_models = count
    cfg.infer.segment_len = seconds
    cfg.infer.label_field = "names"
    cfg.infer.min_score = threshold
    cfg.hawkears.birdnet_overlap_seconds = overlap
    fit = window_calibration(cfg, parse_model_mode(mode), scope)
    return WindowScoreLabeler(
        cfg, ["Robin"], ["AMRO"], ["Robin"], ["AMRO"], window_platt=fit
    )


@pytest.mark.parametrize(
    "mode,expected",
    [
        ("BC", [0.75]),
        ("BirdNET", [0.60851692]),
        ("bc+bn", [0.80703153]),
        ("HE", [0.49132983, 0.57823739, 0.62071535, 0.66599385]),
        ("combined", [0.73648078, 0.75627148, 0.76495860, 0.77592529]),
        ("bn+he", [0.66612835, 0.69108035, 0.70253936, 0.71904738]),
        ("bc+he+bn", [0.77967440, 0.78664324, 0.78958334, 0.79687845]),
    ],
)
def test_all_fits_after_pooling(mode, expected):
    frames = np.zeros((17, 1), dtype=np.float32)
    frames[[1, 9, 16], 0] = [0.875, 0.375, 0.75]
    original = frames.copy()
    for count, score in enumerate(expected, start=1):
        scorer = labeler(mode, count)
        assert scorer.window_platt is not None
        labels = scorer.get_frame_labels(frames)["Robin"]
        assert [item.score for item in labels] == pytest.approx(
            [score, score], abs=1e-7
        )
        np.testing.assert_array_equal(frames, original)


def test_threshold_uses_calibrated_score_in_both_directions():
    frames = np.full((16, 1), 0.75)
    assert not labeler("he", 1, threshold=0.5).get_frame_labels(frames)["Robin"]
    assert labeler("bn+bc", None, threshold=0.8).get_frame_labels(frames)["Robin"]
    assert not labeler("bn+bc", None, threshold=0.80704).get_frame_labels(frames)[
        "Robin"
    ]


@pytest.mark.parametrize(
    "options",
    [dict(seconds=None), dict(seconds=3), dict(overlap=2), dict(scope="global")],
)
def test_outside_fit_keeps_original_scores(options):
    scorer = labeler("he+bn", 4, **options)
    assert scorer.window_platt is None
    assert scorer.get_frame_labels(np.full((16, 1), 0.75))["Robin"][0].score == 0.75


def test_legacy_counts_masks_and_identity():
    assert labeler("he", 5).window_platt is None
    assert labeler("he", 4, overlap=2).window_platt is not None
    frames = np.array([[[-1.0, 0.0, 1.0]]])
    np.testing.assert_array_equal(
        labeler("bc", None)._pool_windows(frames), frames[:, 0]
    )
    result = labeler("he", 1)._pool_windows(frames)
    assert result[0, :2].tolist() == [-1.0, 0.0]
    assert 0.99 < result[0, 2] < 1


def test_legacy_britekit_cannot_silently_skip_calibration(monkeypatch):
    monkeypatch.delattr(ScoreLabeler, "_pool_windows")
    with pytest.raises(InferenceError, match="75/25"):
        labeler("he", 4)
    assert labeler("he", 4, seconds=None).window_platt is None
