from dataclasses import replace
import json
import os

import numpy as np
import pytest

from hawkears.core import frame_cache
from hawkears.core.frame_cache import (
    CacheConfig,
    FrameCache,
    FrameData,
    checkpoint_identity,
)


@pytest.fixture
def cache(tmp_path):
    model = tmp_path / "model.ckpt"
    model.write_bytes(b"weights")
    (tmp_path / "audio.wav").write_bytes(b"audio")
    return FrameCache(
        tmp_path,
        CacheConfig(
            scope="canada",
            model_mode="he+bn",
            model_count=1,
            checkpoints={"hawkears": [checkpoint_identity(model)]},
            class_codes=("A", "B"),
            frame_rate=10,
            weights={},
            calibration={},
            mappings={},
            inference={},
            low_band_codes=("RUGR", "SPGR"),
        ),
    )


@pytest.fixture
def data():
    return FrameData(
        np.array([[0.12345678, 0.5], [0.2, 0]], dtype=np.float32),
        0.21,
        np.array([True, True]),
        np.array([[True, True], [True, False]]),
        np.ones((3, 2), dtype=np.float32),
    )


def test_half_precision_and_independent(cache, data):
    recording = cache.snapshot("audio.wav")
    assert cache.load(recording) is None
    assert not cache.directory.exists()
    assert cache.save(recording, data)
    metadata = json.loads((cache.directory / "metadata.json").read_text())
    assert metadata["model_mode"] == "hawkears+birdnet"
    assert metadata["class_codes"] == ["A", "B"]
    loaded = cache.load(recording)
    assert loaded.audio_seconds == data.audio_seconds
    with np.load(cache._path(recording)) as archive:
        for name in ("scores", "low_band"):
            assert archive[name].dtype == np.float16
            original = getattr(data, name)
            assert original.dtype == np.float32
            np.testing.assert_array_equal(
                getattr(loaded, name),
                original.astype(np.float16).astype(np.float32),
                strict=True,
            )
    for name in ("coverage", "frame_coverage"):
        np.testing.assert_array_equal(
            getattr(loaded, name), getattr(data, name), strict=True
        )
    loaded.scores[:] = -1
    np.testing.assert_array_equal(
        cache.load(recording).scores, data.scores.astype(np.float16)
    )


def test_legacy_float32_cache_preserves_precision(cache, data):
    recording = cache.snapshot("audio.wav")
    assert cache.save(recording, data)
    path = cache._path(recording)
    with np.load(path) as archive:
        arrays = dict(archive)
    arrays.update(scores=data.scores, low_band=data.low_band)
    np.savez_compressed(path, **arrays)
    np.testing.assert_array_equal(
        cache.load(recording).scores, data.scores, strict=True
    )


def test_optional_arrays(cache, data):
    recording = cache.snapshot("audio.wav")
    assert cache.save(recording, FrameData(data.scores, 1))
    hit = cache.load(recording)
    assert hit.coverage is hit.frame_coverage is hit.low_band is None
    assert cache.save(recording, data)
    assert cache.load(recording).low_band is not None


@pytest.mark.parametrize(
    "change",
    [
        dict(scope="global"),
        dict(model_mode="bn"),
        dict(model_count=2),
        dict(class_codes=("B", "A")),
        dict(frame_rate=5),
        dict(start_seconds=3),
        dict(weights={"A": 0.3}),
        dict(calibration={"bn": [1, 2]}),
        dict(mappings={"bn": "v2"}),
        dict(inference={"overlap": 2}),
        dict(low_band_codes=("SPGR", "RUGR")),
    ],
)
def test_invalidation(cache, change):
    assert (
        FrameCache(cache.root, replace(cache.config, **change)).directory
        != cache.directory
    )


def test_normalized_identity(cache, monkeypatch):
    alias = replace(cache.config, model_mode="birdnet+hawkears")
    assert FrameCache(cache.root, alias).directory == cache.directory
    model = cache.root / "model.ckpt"
    model.write_bytes(b"changed")
    updated = replace(alias, checkpoints={"hawkears": [checkpoint_identity(model)]})
    assert FrameCache(cache.root, updated).directory != cache.directory
    monkeypatch.setattr(frame_cache, "FORMAT_VERSION", 999)
    assert FrameCache(cache.root, alias).directory != cache.directory


def test_incremental(cache, data):
    paths = [cache.root / name for name in ("audio.wav", "sub/audio.wav", "audio.mp3")]
    for path in paths:
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(b"audio")
        assert cache.save(cache.snapshot(path), data)
    assert len(list(cache.directory.glob("*.npz"))) == 3
    old = cache.snapshot(paths[0])
    os.utime(paths[0], ns=(old.mtime_ns, old.mtime_ns + 2000000000))
    assert cache.load(old) is None
    assert cache.load(cache.snapshot(paths[0])) is None
    assert not cache.save(old, data)
    paths[1].unlink()
    assert cache.load(cache.snapshot(paths[1])) is None
    assert cache.load(cache.snapshot(paths[2])) is not None


def test_corruption_and_failed_replacement(cache, data, monkeypatch):
    recording = cache.snapshot("audio.wav")
    assert cache.save(recording, data)
    path = next(cache.directory.glob("*.npz"))
    path.write_bytes(b"truncated")
    assert cache.load(recording) is None
    assert cache.save(recording, data)

    def fail(stream, **kwargs):
        stream.write(b"partial")
        raise OSError("disk full")

    monkeypatch.setattr(np, "savez_compressed", fail)
    assert not cache.save(recording, data)
    assert cache.load(recording) is not None
    assert set(cache.directory.iterdir()) == {path, cache.directory / "metadata.json"}


def test_bad_arrays(cache, data):
    recording = cache.snapshot("audio.wav")
    for change in (
        dict(scores=np.ones((1, 3))),
        dict(coverage=np.ones((2, 2))),
        dict(frame_coverage=np.ones(3, bool)),
        dict(low_band=np.ones((2, 1))),
    ):
        assert not cache.save(recording, replace(data, **change))
    assert cache.load(recording) is None


def test_unavailable_cache(cache, data):
    cache.directory.parent.touch()
    recording = cache.snapshot("audio.wav")
    assert not cache.save(recording, data)
    assert cache.load(recording) is None


def test_estimate_skips_scores_and_missing_mask_is_a_miss(cache, data, monkeypatch):
    recording = cache.snapshot("audio.wav")
    assert not cache.contains(recording)
    assert cache.save(recording, data)
    with monkeypatch.context() as patch:
        original = np.lib.npyio.NpzFile.__getitem__

        def check(archive, key):
            assert key not in {"scores", "coverage", "frame_coverage", "low_band"}
            return original(archive, key)

        patch.setattr(np.lib.npyio.NpzFile, "__getitem__", check)
        assert cache.contains(recording)
    path = next(cache.directory.glob("*.npz"))
    with np.load(path) as archive:
        incomplete = {key: archive[key] for key in archive.files if key != "coverage"}
    np.savez(path, **incomplete)
    assert not cache.contains(recording)
    assert cache.load(recording) is None


def test_song_scores_require_same_axis_grid_and_recording(cache, data):
    from hawkears.core.frame_cache import SongCache

    recording = cache.snapshot("audio.wav")
    assert cache.save(recording, data)
    songs = SongCache(cache, ("A", "B"), lambda: "checkpoint")
    scores = np.arange(8, dtype=np.float32).reshape(2, 2, 2) / 8
    assert songs.save(recording, scores, 2)
    with np.load(songs._path(recording)) as archive:
        assert archive["scores"].dtype == np.float16
    np.testing.assert_array_equal(songs.load(recording, 2), scores, strict=True)
    assert songs.load(recording, 3) is None
    reordered = SongCache(cache, ("B", "A"), lambda: "checkpoint")
    assert not reordered.contains(recording)
    assert not songs.save(recording, scores[:, :1], 2)
    assert not songs.save(recording, np.full_like(scores, np.nan), 2)
    np.testing.assert_array_equal(songs.load(recording, 2), scores)
    (cache.root / "audio.wav").write_bytes(b"changed")
    assert not songs.save(recording, scores, 2)
    assert songs.load(recording, 2) is None
    assert songs.load(cache.snapshot("audio.wav"), 2) is None
