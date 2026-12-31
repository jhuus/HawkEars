import csv
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from britekit.core.score_labeler import ScoreLabeler

from hawkears.core import analyzer, class_manager
from hawkears.core.config import HawkEarsBaseConfig


def assert_cached_result(actual, fresh):
    assert actual.recording_count == fresh.recording_count
    for hit, original in zip(actual.detections, fresh.detections, strict=True):
        assert replace(hit, score=original.score) == original
        assert hit.score in (original.score, float(np.float16(original.score)))


@pytest.fixture
def recordings(tmp_path, monkeypatch):
    root = tmp_path / "audio"
    root.mkdir()
    for name in ("a.wav", "b.wav"):
        (root / name).touch()
    rows = [("Robin", "AMRO", "Robin", "AMRO"), ("Grouse", "RUGR", "Grouse", "RUGR")]
    monkeypatch.setattr(class_manager, "checkpoint_class_rows", lambda cfg: rows)
    monkeypatch.setattr(analyzer.util, "get_device", lambda: "cpu")
    events = []
    duration = 1.0

    class Predictor(ScoreLabeler):
        def __init__(self, directory, cfg, *, audio_overrides, alternate_channel_model):
            assert audio_overrides == {"top_db": cfg.audio.top_db}
            assert alternate_channel_model == (
                3 if cfg.infer.max_models == 4 and cfg.audio.choose_channel else None
            )
            super().__init__(cfg, *map(list, zip(*rows)))
            events.append("load")
            self.audio = SimpleNamespace(
                seconds=lambda: duration, set_config=lambda *a, **kw: None
            )

        def get_overlapping_scores(self, path, starts, *, return_coverage=False):
            events.append(Path(path).name)
            scores = np.tile(np.array([0.9, 0.7], dtype=np.float32), (10, 1))
            return (scores, np.ones(10, dtype=bool)) if return_coverage else scores

        def save_manifest(self, path, *, metadata=None):
            self.metadata = metadata

    monkeypatch.setattr(analyzer, "Predictor", Predictor)

    def run(
        *,
        include=None,
        threshold=0.5,
        recording_duration=1.0,
        segment_len=None,
        threads=1,
        cache=True,
        count=1,
        top_db=60,
        choose_channel=True,
        cancel_after=None,
        songs_only=False,
        rtypes=None,
    ):
        nonlocal duration
        duration = recording_duration
        cfg = HawkEarsBaseConfig()
        cfg.misc.ckpt_folder = str(tmp_path)
        cfg.hawkears.exclude_list = None
        cfg.hawkears.low_band_classifier = False
        cfg.infer.label_field = "names"
        cfg.infer.max_models = count
        cfg.audio.top_db = top_db
        cfg.audio.choose_channel = choose_channel
        cfg.infer.num_threads = threads
        cfg.infer.min_score = threshold
        cfg.infer.segment_len = segment_len
        cfg.train.sed_fps = 10
        worker = analyzer.Analyzer(cfg, include)
        events.clear()
        completed = []
        progress = []
        result = worker.run(
            str(root),
            str(tmp_path),
            rtypes or [],
            songs_only_root=tmp_path if songs_only else None,
            quiet=True,
            return_results=True,
            cache=cache,
            recording_callback=completed.append,
            progress_callback=progress.append,
            cancellation_callback=lambda: len(completed) == cancel_after,
        )
        assert len(completed) == (cancel_after or result.recording_count)
        assert sum(item.cached for item in progress) == worker.cache_hits
        return worker, result

    return root, events, run


def test_filters_reapplied_without_predictors(recordings):
    root, events, run = recordings
    worker, first = run(include=["Robin"], threshold=0.8)
    assert worker.cache_misses == 2
    assert {d.species for d in first.detections} == {"Robin"}
    worker, second = run(include=["Grouse"], threads=2)
    assert not events
    assert worker.cache_hits == 2
    assert worker.audio_seconds == 2
    assert {d.species for d in second.detections} == {"Grouse"}
    _, fresh = run(include=["Grouse"], cache=False)
    assert_cached_result(second, fresh)
    assert "load" in events
    worker, _ = run(count=2)
    assert worker.cache_misses == 2


def test_main_model_preprocessing_invalidates_cache(recordings):
    _, _, run = recordings
    first, _ = run(count=4)
    options = first.frame_cache.config.inference["hawkears_preprocessing"]
    assert options == {"audio_overrides": {"top_db": 60}, "alternate_channel_model": 3}
    repeat, _ = run(count=4)
    assert repeat.cache_hits == 2
    for overrides, expected in (
        ({"count": 4, "top_db": 80}, 3),
        ({"count": 4, "choose_channel": False}, None),
        ({"count": 3}, None),
    ):
        changed, _ = run(**overrides)
        assert changed.cache_misses == 2
        options = changed.frame_cache.config.inference["hawkears_preprocessing"]
        assert options["alternate_channel_model"] == expected


def test_mixed_hits_and_recovery(recordings):
    root, events, run = recordings
    worker, _ = run()
    (root / "b.wav").write_bytes(b"modified")
    (root / "c.wav").touch()
    worker, _ = run()
    assert worker.cache_hits == 1
    assert sorted(events) == ["b.wav", "c.wav", "load"]
    next(worker.frame_cache.directory.glob("*.npz")).write_bytes(b"broken")
    worker, _ = run()
    assert (worker.cache_hits, worker.cache_misses) == (2, 1)
    run()
    assert not events


def test_discovery_skips_cache(recordings):
    root, _, run = recordings
    worker, _ = run()
    (worker.frame_cache.directory / "stray.wav").touch()
    assert len(analyzer.find_recording_paths(str(root), recurse=True)) == 2


def test_low_band_reuses_both_columns_and_respects_selection():
    from unittest.mock import Mock
    from hawkears.core.frame_cache import FrameData
    from hawkears.heuristics.canada.main import CanadaHeuristicsManager
    from hawkears.heuristics.canada.low_band import LowBandHeuristics

    manager = CanadaHeuristicsManager.__new__(CanadaHeuristicsManager)
    manager.process_remaining = Mock()
    handler = LowBandHeuristics.__new__(LowBandHeuristics)
    manager.low_band = handler
    handler.enabled = False
    handler.cache_indexes = [1, 0]
    handler.class_indexes = [(1, 0, 0.80)]
    handler.predict = Mock(return_value=np.array([[0.86, 0.9], [0.95, 0.6]]))
    data = FrameData(
        np.zeros((2, 2)), 0.2, coverage=np.array([[True, True], [True, False]])
    )
    assert not manager.populate_low_band(data, "test.wav", 0, None, False)
    handler.enabled = True
    assert manager.populate_low_band(data, "test.wav", 0, None, False)
    output = manager.process_cached("test.wav", data, 0)
    assert not data.scores.any()
    np.testing.assert_array_equal(output, [[0.9, 0], [0, 0]])
    data.scores.fill(0)
    handler.class_indexes = [(0, 1, 0.85)]
    assert not manager.populate_low_band(data, "test.wav", 0, None, False)
    output = manager.process_cached("test.wav", data, 0)
    assert not data.scores.any()
    np.testing.assert_array_equal(output, [[0, 0.86], [0, 0]])
    handler.predict.assert_called_once()


def test_cancelled_run_keeps_finished_entries(recordings):
    _, events, run = recordings
    worker, _ = run(cancel_after=1)
    assert worker.cache_misses == 1
    worker, resumed = run()
    assert worker.cache_hits == worker.cache_misses == 1
    assert events == ["load", "b.wav"]
    _, fresh = run(cache=False)
    assert_cached_result(resumed, fresh)


def test_cache_write_error_preserves_detections(recordings, monkeypatch):
    _, _, run = recordings
    _, baseline = run(cache=False)

    def disk_full(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(np, "savez_compressed", disk_full)
    worker, result = run()
    assert worker.cache_misses == 2
    assert result == baseline
    assert not list(worker.frame_cache.directory.glob("*.npz"))


def test_song_filter_runs_after_selection_and_raw_export(recordings, monkeypatch):
    from unittest.mock import Mock
    from hawkears.core import songs_only

    root, _, run = recordings
    model = Mock()
    model.return_value.predict.return_value = np.zeros(
        (10, len(songs_only.song_thresholds()), 2)
    )
    monkeypatch.setattr(songs_only, "SongDetector", model)
    _, baseline = run(cache=False)
    _, unsupported = run(cache=False, songs_only=True, include=["Grouse"])
    run(cache=False, songs_only=True, threshold=0.95)
    model.assert_not_called()
    _, filtered = run(cache=False, songs_only=True, rtypes=["frames"])
    assert filtered == unsupported
    assert filtered.detections == tuple(
        d for d in baseline.detections if d.species == "Grouse"
    )
    model.assert_called_once()
    assert model.return_value.predict.call_count == 2
    with np.load(root.parent / "a_frames.npz") as raw:
        np.testing.assert_allclose(raw["scores"][:, 0], 0.9)


def test_incremental_song_cache_and_model_replacement(recordings, monkeypatch):
    from unittest.mock import Mock
    from hawkears.core import songs_only

    root, events, run = recordings
    directory = root.parent / "data/ckpt-songs-only"
    directory.mkdir(parents=True)
    checkpoint = directory / "songs-only.ckpt"
    checkpoint.write_bytes(b"first")
    model = Mock()
    model.return_value.predict.return_value = np.zeros(
        (10, len(songs_only.song_thresholds()), 2), dtype=np.float32
    )
    monkeypatch.setattr(songs_only, "SongDetector", model)
    worker, baseline = run()
    folder = worker.frame_cache.directory
    original = {p: p.read_bytes() for p in folder.glob("*.npz")}
    run(songs_only=True, include=["Grouse"])
    run(songs_only=True, threshold=0.95)
    model.assert_not_called()
    assert not list(folder.glob("*.songs.npz"))
    _, filtered = run(songs_only=True)
    assert not events and {d.species for d in filtered.detections} == {"Grouse"}
    assert model.return_value.predict.call_count == 2
    assert len(list(folder.glob("*.songs.npz"))) == 2
    model.reset_mock()
    assert run(songs_only=True, threads=2)[1] == filtered
    assert not events
    assert_cached_result(run()[1], baseline)
    assert not events
    model.assert_not_called()
    next(folder.glob("*.songs.npz")).write_bytes(b"corrupt")
    assert run(songs_only=True)[1] == filtered
    assert not events and model.return_value.predict.call_count == 1
    checkpoint.write_bytes(b"second")
    assert run(songs_only=True)[1] == filtered
    assert not events and model.return_value.predict.call_count == 3
    assert all(p.read_bytes() == contents for p, contents in original.items())
    (root / "a.wav").write_bytes(b"new recording")
    run(songs_only=True)
    assert events == ["load", "a.wav"]
    assert model.return_value.predict.call_count == 4


@pytest.mark.parametrize("mode", ["he", "bc", "bn", "bc+bn", "he+bc+bn"])
def test_mps_backend_cache_keys(tmp_path, monkeypatch, mode):
    monkeypatch.setattr("hawkears.core.config_loader.find_spec", lambda name: object())
    from hawkears.core import inference_cache
    from hawkears.core.config_loader import get_config_with_dict
    from hawkears.core.model_modes import parse_model_mode

    monkeypatch.setattr(inference_cache.util, "get_device", lambda: "mps")
    monkeypatch.setattr(inference_cache, "checkpoint_identity", lambda p: p.name)
    families = parse_model_mode(mode)
    worker = SimpleNamespace(
        model_mode=mode,
        model_families=families,
        class_mgr=SimpleNamespace(
            all_classes=lambda: [SimpleNamespace(model_code="AMRO")]
        ),
        global_catalog=None,
        _external_platt={},
        _hawk_platt=(1, 0, 1e-7),
        _weight_overrides={},
        _birdnet_snapshot=(None, {"birdnet": {}}),
        _birdcode_mapping={},
    )

    def cache(**options):
        worker.cfg = get_config_with_dict({"infer": options}, data_root=tmp_path)
        return inference_cache.create_cache(worker, tmp_path, 0)

    default = cache()
    expected = {family: "mps" for family in families}
    torch_cache = cache(coreml=False)
    assert torch_cache.config.inference["backends"] == expected
    if "hawkears" in families:
        expected["hawkears"] = "coreml"
    assert default.config.inference["backends"] == expected
    assert (default.fingerprint != torch_cache.fingerprint) == ("hawkears" in families)
    changed = cache(coreml_compute_units="cpu_and_gpu")
    assert (default.fingerprint != changed.fingerprint) == ("hawkears" in families)


@pytest.mark.parametrize("include_hawkears", [False, True])
def test_low_band_cache_requires_hawkears(tmp_path, monkeypatch, include_hawkears):
    from hawkears.core import inference_cache

    cfg = HawkEarsBaseConfig()
    cfg.hawkears.low_band_classifier = True
    cfg.hawkears.model_mode = "he+bn" if include_hawkears else "bn"
    cfg.infer.max_models = 1
    worker = SimpleNamespace(
        cfg=cfg,
        model_mode=cfg.hawkears.model_mode,
        model_families=("hawkears", "birdnet") if include_hawkears else ("birdnet",),
        class_mgr=SimpleNamespace(
            all_classes=lambda: [SimpleNamespace(model_code="RUGR")]
        ),
        global_catalog=None,
        _external_platt={},
        _hawk_platt=(1, 0, 1e-7),
        _weight_overrides={},
        _birdnet_snapshot=(None, {"birdnet": {}}),
    )
    monkeypatch.setattr(inference_cache, "_models", lambda *args: [])
    monkeypatch.setattr(inference_cache, "load_auxiliary_config", lambda *a, **kw: {})
    cache = inference_cache.create_cache(worker, tmp_path, 0)
    assert ("hawkears_preprocessing" in cache.config.inference) is include_hawkears
    assert cache.config.inference["birdnet_overlap_pooling"] == "logit"
    assert bool(cache.config.low_band_codes) is include_hawkears
    assert ("low_band" in cache.config.checkpoints) is include_hawkears
    assert ("low_band" in cache.config.inference) is include_hawkears


@pytest.mark.parametrize("count, split", [(4, True), (2, False)])
def test_lazy_low_band_uses_same_preferred_channel(monkeypatch, count, split):
    from unittest.mock import Mock
    from hawkears.core.frame_cache import FrameData
    from hawkears.heuristics.canada import main

    audio = Mock()
    monkeypatch.setattr(main, "Audio", lambda cfg: audio)
    manager = main.CanadaHeuristicsManager.__new__(main.CanadaHeuristicsManager)
    manager.cfg = HawkEarsBaseConfig()
    manager.cfg.infer.max_models = count
    manager.cfg.audio.choose_channel = True
    manager.low_band = Mock(enabled=True)
    data = FrameData(np.zeros((2, 2)), 0.5)
    assert manager.populate_low_band(data, "test.wav", 0, None, True)
    audio.load.assert_called_once_with("test.wav", keep_alternate=split)
    assert audio.alternate is None
    manager.low_band.cache_scores.assert_called_once_with("test.wav", 0, audio)


def test_window_calibration_reuses_frames_and_preserves_variable_labels(recordings):
    root, events, run = recordings
    _, variable = run(threshold=0.8)
    assert [d.score for d in variable.detections] == pytest.approx([0.9, 0.9])
    worker, cached = run(segment_len=4, threshold=0.8)
    assert worker.cache_hits == 2 and not events
    assert not cached.detections
    _, fresh = run(
        segment_len=4, threshold=0.5, cache=False, rtypes=["frames", "audacity"]
    )
    assert len(fresh.detections) == 2
    with np.load(root.parent / "a_frames.npz") as data:
        np.testing.assert_allclose(data["scores"], np.tile([0.9, 0.7], (10, 1)))
    _, hit = run(segment_len=4)
    assert not events
    assert [d.score for d in hit.detections] == pytest.approx(
        [d.score for d in fresh.detections], abs=0.0005
    )
    assert all(0.73 < d.score < 0.75 for d in fresh.detections)
    _, again = run(threshold=0.8)
    assert_cached_result(again, variable)


@pytest.mark.parametrize("length", [None, 0.6, 3.0])
def test_labels_end_at_decoded_duration_on_cache_hit_and_miss(recordings, length):
    root, _, run = recordings
    for hit in (False, True):
        worker, result = run(
            recording_duration=0.96198,
            segment_len=length,
            rtypes=["audacity", "csv", "raven"],
        )
        assert worker.cache_hits == (2 if hit else 0)
        assert result.detections
        assert all(0 <= d.start_time < d.end_time <= 0.96198 for d in result.detections)
        assert max(d.end_time for d in result.detections) == pytest.approx(0.96198)
        lines = (root.parent / "a_scores.txt").read_text().splitlines()
        assert lines and all(float(line.split()[1]) <= 0.96198 for line in lines)
        for name, delimiter, column in [
            ("scores.csv", ",", "end_time"),
            ("a.HawkEars.selection.table.txt", "\t", "End Time (s)"),
        ]:
            with (root.parent / name).open(encoding="utf8") as source:
                rows = list(csv.DictReader(source, delimiter=delimiter))
            assert rows and max(float(row[column]) for row in rows) <= 0.96198
