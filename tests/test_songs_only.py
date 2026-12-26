from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from hawkears.core import songs_only as songs
from hawkears.core.config import HawkEarsBaseConfig


def test_packaged_thresholds():
    thresholds = songs.song_thresholds()
    assert len(thresholds) == 162
    expected = {
        0.15: "AMBI PUFI RECR",
        0.2: "YEWA YRWA",
        0.25: "AMRE ATSP BAIS BGGN COYE INBU KEWA LOWA MOWA OROR SCTA SUTA WEVI WIWR YTWA",
        0.3: "ACFL AMRO BAWW BBWA BCCH BLBW BTYW CHSP EABL FISP FOSP NOWA OCWA PIWA PROW RBNU SEWR SOSP WCSP",
        0.35: "BOBO BRTH CCLO CLSW EAPH HAFL HUVI LEFL SNBU TOSO VEER VGSW WIWA WWCR",
        0.4: "BHCO BLPW BLRA CAWA GCFL GCKI HOWA NAWA NOCA OVEN SAPH TUTI VIRA WAVI",
        0.45: "AGOL CSWA DEJU WBNU WOTH",
        0.55: "MOBL",
        0.75: "HOLA",
        0.8: "BHGR",
    }
    overrides = {code: t for t, codes in expected.items() for code in codes.split()}
    assert {k: v for k, v in thresholds.items() if v != 0.5} == overrides


def test_candidates_require_selection_support_and_detection():
    manager = Mock()
    manager.included_classes.return_value = [
        SimpleNamespace(model_code=code, index=i)
        for i, code in enumerate(["ACFL", "RECR", "Noise"])
    ]
    frames = np.array([[0.69, 0.7, 1.0, 1.0]])
    assert songs.song_candidates(manager, frames, 0.7) == {"RECR": 1}
    assert not songs.song_candidates(manager, frames, 0.71)
    assert not songs.song_candidates(manager, frames[:0], 0.7)


def evidence(code, pairs):
    scores = np.zeros((len(pairs), len(songs.song_thresholds()), 2), dtype=np.float32)
    scores[:, list(songs.song_thresholds()).index(code)] = pairs
    return scores


@pytest.mark.parametrize("code", list(songs.song_thresholds()))
def test_threshold_and_call_veto(code):
    t = songs.song_thresholds()[code]
    scores = evidence(code, [(t, 0), (0, 0), (t, t), (t, t + 0.1), (t - 0.01, 0)])
    frames = np.full((5, 2), 0.8)
    songs.filter_songs(frames, {code: 1}, scores, 0.7)
    np.testing.assert_array_equal(frames[:, 1], [0.8, 0.8, 0, 0, 0])
    np.testing.assert_array_equal(frames[:, 0], 0.8)


def test_expand_only_from_same_frame_species_and_song_matches():
    frames = np.array([[0.7, 0.81, 0.95, 0.99, 0.6, 0.8, 0.9]]).T
    scores = evidence("ACFL", [(s, 0) for s in [0, 1, 0, 0, 1, 0, 0]])
    original = scores.copy()
    songs.filter_songs(frames, {"ACFL": 0}, scores, 0.7)
    np.testing.assert_array_equal(frames[:, 0], [0.7, 0.81, 0.95, 0, 0.6, 0, 0])
    np.testing.assert_array_equal(scores, original)


@pytest.mark.parametrize("size", [3, 4, 5])
def test_bridge_short_song_dips_only_between_anchors(size):
    pairs = [(0.3, 0.01)] * 2 + [(0.6, 0.01)] + [(0.3, 0.01)] * size
    pairs += [(0.8, 0.01)] + [(0.3, 0.01)] * 2
    frames = np.linspace(0.8, 1, len(pairs))[:, None]
    expected = frames.copy()
    expected[[0, -1]] = 0
    if size == 5:
        expected[4:-4] = 0
    songs.filter_songs(frames, {"OVEN": 0}, evidence("OVEN", pairs), 0.7)
    np.testing.assert_array_equal(frames, expected)


@pytest.mark.parametrize("species, call", [(0.6, 0.01), (0.9, 0.3), (0.9, 0.8)])
def test_song_bridge_requires_continuous_species_and_song_preference(species, call):
    frames = np.array([[0.9, species, 0.9, 0.9, 0.9, 0.9]]).T
    pairs = [(0.8, 0), (0.3, call)] + [(0.3, 0.01)] * 3 + [(0.8, 0)]
    songs.filter_songs(frames, {"OVEN": 0}, evidence("OVEN", pairs), 0.7)
    np.testing.assert_array_equal(frames[:, 0], [0.9, species, 0, 0, 0.9, 0.9])


def test_zero_cutoff_and_alignment():
    frames = np.ones((4, 1))
    scores = evidence("ACFL", [(0, 0)] * 3 + [(1, 0)])
    with pytest.raises(ValueError, match="frame grid"):
        songs.filter_songs(frames, {"ACFL": 0}, scores[:-1], 0)
    np.testing.assert_array_equal(frames, 1)
    songs.filter_songs(frames, {"ACFL": 0}, scores, 0)
    np.testing.assert_array_equal(frames[:, 0], [-1, -1, 1, 1])


def test_predictor_maps_embedded_codes_and_ignores_unknown(monkeypatch, tmp_path):
    cfg = HawkEarsBaseConfig()
    folder = tmp_path / "data/ckpt-songs-only"
    folder.mkdir(parents=True)
    with pytest.raises(FileNotFoundError):
        songs.SongDetector(tmp_path, cfg, "cpu")
    (folder / "songs-only.ckpt").touch()
    model = Mock()
    model.cfg.train.sed_fps = 4
    model.class_codes = [
        f"{c}-{kind}"
        for c in reversed(songs.song_thresholds())
        for kind in ("unknown", "call", "song")
    ]
    raw = np.arange(len(model.class_codes))[None, :]
    model.get_overlapping_scores.return_value = raw
    monkeypatch.setattr(songs, "Predictor", Mock(return_value=model))
    detector = songs.SongDetector(tmp_path, cfg, "cpu")
    scores = detector.predict("song.wav")
    assert scores.shape == (1, 162, 2)
    np.testing.assert_array_equal(scores[0, -1], [2, 1])
    np.testing.assert_array_equal(scores[0, 0], [485, 484])
    model.get_overlapping_scores.assert_called_once_with(
        "song.wav", [0.0], decoded_audio=None
    )


def test_worker_filters_rarities_and_regular_output_once_per_recording(
    tmp_path, monkeypatch
):
    model = Mock()
    model.return_value.predict.return_value = evidence("ACFL", [(0, 1), (0, 1)])
    monkeypatch.setattr(songs, "SongDetector", model)
    monkeypatch.setattr(songs.util, "get_device", lambda: "cpu")
    manager = Mock()
    manager.included_classes.return_value = [
        SimpleNamespace(model_code=c, index=i)
        for i, c in enumerate(["ACFL", "RECR", "RUGR"])
    ]
    cfg = HawkEarsBaseConfig()
    cfg.infer.min_score = 0.7
    worker = songs.SongFilter(tmp_path, cfg, manager)
    quiet = np.array([[0.5, 0.6, 0.9, 1.0]] * 2)
    worker.apply("skip.wav", quiet, None)
    model.assert_not_called()
    rare = np.array([[0.0, 0.8, 0.0, 0.0]] * 2)
    worker.apply("rare.wav", quiet, rare)
    np.testing.assert_array_equal(rare, 0)
    main = np.array([[0.8, 0.0, 0.9, 1.0]] * 2)
    rare[:, 1] = 0.9
    worker.apply("both.wav", main, rare)
    np.testing.assert_array_equal(rare, 0)
    np.testing.assert_array_equal(main, [[0.0, 0.0, 0.9, 1.0]] * 2)
    model.assert_called_once_with(tmp_path, cfg, "cpu")
    assert [call.args[0] for call in model.return_value.predict.call_args_list] == [
        "rare.wav",
        "both.wav",
    ]


@pytest.mark.parametrize("cutoff", [0.0, 0.7, 1.0])
def test_candidate_scan_matches_individual_columns(cutoff):
    codes = [*songs.song_thresholds(), "RUGR"]
    manager = Mock()
    manager.included_classes.return_value = [
        SimpleNamespace(model_code=code, index=i)
        for i, code in reversed(list(enumerate(codes)))
        if i != 7
    ]
    frames = np.random.default_rng(42).random((7, len(codes)), dtype=np.float32)
    frames[:, :6] = -1
    frames[0, 1] = cutoff
    frames[1, 1] = np.nan
    frames[:, 2] = np.nan
    frames[:, 3] = 0
    frames[:, 7] = frames[:, -1] = 1
    expected = {
        code: i
        for i, code in enumerate(codes)
        if i != 7 and code != "RUGR" and np.any(frames[:, i] >= cutoff)
    }
    assert songs.song_candidates(manager, frames, cutoff) == expected
