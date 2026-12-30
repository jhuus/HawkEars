from dataclasses import replace

import numpy as np
import soundfile

from hawkears.core.frame_cache import CacheConfig, FrameCache, FrameData
from hawkears.gui.services import cache_space


def test_incremental_estimate_and_safe_clear(tmp_path, monkeypatch):
    cfg = CacheConfig("canada", "he", 1, {}, ("A", "B"), 10, {}, {}, {}, {})
    cache = FrameCache(tmp_path, cfg)
    other = FrameCache(tmp_path, replace(cfg, model_count=2))
    monkeypatch.setattr(cache_space, "_cache_for_project", lambda *args: cache)
    estimate = cache_space.CacheEstimate(
        tmp_path, tmp_path, False, dict(scope="canada", model_mode="he", max_models=1)
    )
    wav = tmp_path / "test.wav"
    soundfile.write(wav, np.zeros(8000), 8000)
    first = estimate.measure()
    assert first.available > 0 and first.used == 0 and first.needed > 0
    data = FrameData(np.zeros((10, 2), dtype=np.float32), 1)
    assert other.save(other.snapshot(wav), data)
    assert estimate.measure().needed == first.needed
    assert cache.save(cache.snapshot(wav), data)
    assert estimate.measure().needed == 0
    assert estimate.measure().used == sum(
        p.stat().st_size for p in cache.directory.parent.rglob("*") if p.is_file()
    )
    soundfile.write(wav, np.zeros(16000), 8000)
    assert estimate.measure().needed > 0
    keep = cache.directory / "notes.txt"
    keep.touch()
    unknown = cache.directory.parent / "unknown"
    unknown.mkdir()
    (unknown / "metadata.json").write_text("{}")
    cache_space.clear_cache(tmp_path)
    assert estimate.measure().used == 0
    assert keep.exists() and wav.exists() and (unknown / "metadata.json").exists()
    assert not other.directory.exists()
    estimate.settings["cache"] = False
    assert estimate.measure().needed == 0


def test_clear_ignores_linked_cache(tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    data = outside / "unrelated.npz"
    data.touch()
    try:
        (root / "HawkEars-cache").symlink_to(outside, target_is_directory=True)
    except OSError:
        import pytest

        pytest.skip("Directory links unavailable")
    cache_space.clear_cache(root)
    assert data.exists()


def test_estimate_accounts_for_new_grouse_targets(tmp_path, monkeypatch):
    cfg = CacheConfig(
        "canada",
        "he",
        1,
        {},
        ("RUGR", "SPGR"),
        10,
        {},
        {},
        {},
        {},
        low_band_codes=("RUGR", "SPGR"),
    )
    cache = FrameCache(tmp_path, cfg)
    monkeypatch.setattr(cache_space, "_cache_for_project", lambda *args: cache)
    settings = dict(scope="canada", model_mode="he", max_models=1)
    estimate = cache_space.CacheEstimate(tmp_path, tmp_path, False, settings)
    wav = tmp_path / "sample.wav"
    soundfile.write(wav, np.zeros(8000), 8000)
    data = FrameData(np.zeros((10, 2), dtype=np.float32), 1)
    assert cache.save(cache.snapshot(wav), data)
    assert estimate.measure().needed == 0
    estimate.grouse = True
    assert estimate.measure().needed == 256 + 10 * 2 * 2
    data.low_band = data.scores.copy()
    assert cache.save(cache.snapshot(wav), data)
    assert estimate.measure().needed == 0


def test_file_list_ignores_unselected_and_reports_unknown_duration(
    tmp_path, monkeypatch
):
    cfg = CacheConfig("canada", "he", 1, {}, ("A",), 10, {}, {}, {}, {})
    cache = FrameCache(tmp_path, cfg)
    monkeypatch.setattr(cache_space, "_cache_for_project", lambda *args: cache)
    soundfile.write(tmp_path / "sample.wav", np.zeros(8000), 8000)
    (tmp_path / "invalid.wav").touch()
    filelist = tmp_path / "list.csv"
    filelist.write_text("filename,recording_date,region\nsample.wav,2026-05-01,CA-ON\n")
    settings = dict(
        scope="canada",
        model_mode="he",
        max_models=1,
        location=dict(mode="filelist", path=str(filelist)),
    )
    estimate = cache_space.CacheEstimate(tmp_path, tmp_path, False, settings)
    assert estimate.measure().needed > 0
    settings["location"] = {}
    assert estimate.measure().needed is None


def test_song_space_is_incremental_and_clearable(tmp_path, monkeypatch):
    cfg = CacheConfig(
        "canada",
        "he",
        1,
        {},
        ("AMRO",),
        4,
        {},
        {},
        {},
        {"backends": {"hawkears": "cuda"}},
    )
    cache = FrameCache(tmp_path, cfg)
    monkeypatch.setattr(cache_space, "_cache_for_project", lambda *args: cache)
    wav = tmp_path / "sample.wav"
    soundfile.write(wav, np.zeros(8000), 8000)
    recording = cache.snapshot(wav)
    assert cache.save(recording, FrameData(np.ones((4, 1)), 1))
    settings = dict(scope="canada", model_mode="he", max_models=1)
    estimate = cache_space.CacheEstimate(tmp_path, tmp_path, False, settings)
    initial = estimate.measure()
    assert initial.needed == 0
    settings["songs_only"] = True
    assert estimate.measure().needed == 1024 + 256 + 4 * 162 * 2 * 2
    scores = np.ones((4, 162, 2), dtype=np.float32)
    assert estimate.song_cache.save(recording, scores, 4)
    after = estimate.measure()
    assert after.needed == 0 and after.used > initial.used
    cache_space.clear_cache(tmp_path)
    assert not cache.directory.exists()
