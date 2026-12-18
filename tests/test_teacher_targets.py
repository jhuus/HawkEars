"""Teacher target alignment, fusion, pooling, and audio preflight checks."""

import importlib
import pickle
import sqlite3
from types import SimpleNamespace

from click.testing import CliRunner
import numpy as np
import pytest
import torch

from britekit.core.indexed_store import read_store
from britekit.models.temporal_pooling import pool_temporal_logits
from hawkears.cli import cli
from hawkears.core.config import HawkEarsBaseConfig

command = importlib.import_module("hawkears.commands._teacher_targets")


@pytest.fixture
def inputs(tmp_path, monkeypatch):
    source = tmp_path / "training.pkl"
    # Intentionally reverse both segment and class order.
    data = dict(
        class_codes=["B", "A"],
        spec_values=[b"two", b"one"],
        spec_segment_ids=[22, 11],
        spec_recording_ids=[7, 7],
        spec_class_indexes=[[1], [0, 1]],
    )
    source.write_bytes(pickle.dumps(data))
    audio = tmp_path / "audio.wav"
    audio.touch()
    db = tmp_path / "training.db"
    with sqlite3.connect(db) as connection:
        connection.executescript(
            "CREATE TABLE Recording (ID INTEGER, Path TEXT);"
            "CREATE TABLE Segment (ID INTEGER, RecordingID INTEGER, Offset REAL);"
        )
        connection.execute("INSERT INTO Recording VALUES (7, ?)", (str(audio),))
        connection.executemany("INSERT INTO Segment VALUES (?,7,?)", [(11, 0), (22, 1)])
    cfg = HawkEarsBaseConfig()
    cfg.audio.spec_duration = 1
    cfg.train.sed_fps = 2
    monkeypatch.setattr("hawkears.core.config_loader.get_config", lambda *a, **kw: cfg)
    return source, db, audio, cfg


def test_dry_run_checks_audio_without_loading_models_or_creating_output(
    inputs, tmp_path, monkeypatch
):
    source, db, _, _ = inputs

    def forbidden(*args, **kwargs):
        pytest.fail("Dry run must not load models or generate targets")

    monkeypatch.setattr(command, "_generate", forbidden)
    output = tmp_path / "targets"
    result = CliRunner().invoke(
        cli,
        [
            "teacher-targets",
            str(source),
            "--db",
            str(db),
            "--model-mode",
            "he+bc",
            "--dry-run",
            "-o",
            str(output),
        ],
    )
    assert result.exit_code == 0, result.output
    assert not output.exists()


def test_dry_run_logs_each_species_once(inputs, caplog):
    source, db, _, _ = inputs
    with caplog.at_level("INFO"):
        command.teacher_targets(
            str(source), db_path=str(db), model_mode="he+bc", dry_run=True
        )
    assert [
        msg for msg in caplog.messages if msg.startswith("Checking audio for ")
    ] == [
        "Checking audio for A (first encountered at segment 1/2)",
        "Checking audio for B (first encountered at segment 2/2)",
    ]


def test_preflight_reports_all_missing_segments_and_files(inputs):
    _, db, audio, _ = inputs
    audio.unlink()
    with pytest.raises(ValueError) as error:
        command._resolve_audio(db, [22, 99, 11])
    assert "Segment 22: audio file unavailable" in str(error.value)
    assert "Segment 99: not found" in str(error.value)
    assert "Segment 11: audio file unavailable" in str(error.value)


def test_preflight_rejects_wrong_database_recording(inputs):
    _, db, _, _ = inputs
    with pytest.raises(ValueError, match="recording ID disagrees"):
        command._resolve_audio(db, [11], [88])


def test_external_mode_requires_database(inputs):
    source, _, _, _ = inputs
    with pytest.raises(ValueError, match="--db is required"):
        command.teacher_targets(str(source), model_mode="he+bc", dry_run=True)


def test_crop_preserves_offsets_and_pads_boundaries():
    samples = np.arange(8, dtype=np.float32)[None]
    np.testing.assert_array_equal(
        command._segment_audio(samples, 4, 0.5, 1), [[2, 3, 4, 5]]
    )
    np.testing.assert_array_equal(
        command._segment_audio(samples, 4, -0.5, 1), [[0, 0, 0, 1]]
    )
    np.testing.assert_array_equal(
        command._segment_audio(samples, 4, 1.5, 1), [[6, 7, 0, 0]]
    )
    with pytest.raises(ValueError, match="no source audio"):
        command._segment_audio(samples, 4, 2, 1)


def test_lse_uses_britekit_normalized_logit_pooling():
    frames = np.array([[[0.1, 0.9], [0, 1], [0.3, 0.3]]], dtype=np.float32)
    expected = torch.sigmoid(
        pool_temporal_logits(
            torch.logit(torch.from_numpy(frames).clamp(1e-7, 1 - 1e-7)),
            "logsumexp",
            0.5,
        )
    ).numpy()
    actual = command._pool_segment(frames, 0.5)
    np.testing.assert_allclose(actual, expected)
    assert actual[0, 2] == pytest.approx(0.3)
    assert actual[0, 0] < 0.9
    assert np.isfinite(actual).all()


def _fake_models(monkeypatch, cfg, *, missing=False, invalid=False):
    class Hawk:
        def __init__(self, cfg, checkpoint, codes, device):
            assert codes == ["B", "A"]
            self.checkpoint_scale = (
                cfg.infer.scaling_coefficient,
                cfg.infer.scaling_intercept,
            )
            self.audio, self.fps = cfg.audio, cfg.train.sed_fps
            self.paths = []
            self.coverage = np.array([not missing, True])

        def predict(self, specs):
            from scipy.special import expit, logit

            raw = np.array([[[0.2, 0.6], [0.3, 0.7]]] * len(specs), dtype=np.float32)
            slope, intercept = self.checkpoint_scale
            return expit(slope * logit(raw) + intercept)

    class Bird:
        def get_frame_map(self, path, *, decoded_audio, recording_duration_sec):
            clip, rate = decoded_audio
            calls.append(clip.copy())
            assert rate == 4
            assert recording_duration_sec == 1
            # Only B is covered by BirdCODE; A must retain its HawkEars score.
            return SimpleNamespace(
                scores=np.array(
                    [[np.nan if invalid else 0.8, 0], [0.4, 0]], dtype=np.float32
                ),
                frame_coverage=np.ones(2, bool),
                class_coverage=np.array([not missing, False]),
            )

    calls = []
    decodes = []
    monkeypatch.setattr(command, "_HawkTeacher", Hawk)
    monkeypatch.setattr(
        "hawkears.core.model_modes.load_birdcode", lambda *a, **kw: (Bird(), {})
    )

    def decode(path):
        decodes.append(path)
        return np.arange(12, dtype=np.float32)[None], 4

    monkeypatch.setattr("britekit.core.audio.decode_audio", decode)
    monkeypatch.setattr(command, "_fingerprints", lambda paths: [])
    return calls, decodes


@pytest.mark.parametrize("hard", [None, 0.55])
def test_combined_targets_round_trip_with_class_and_segment_order(
    inputs, tmp_path, monkeypatch, hard, caplog
):
    caplog.set_level("INFO")
    source, db, _, cfg = inputs
    calls, decodes = _fake_models(monkeypatch, cfg)
    cfg.infer.scaling_coefficient = 0.8784
    cfg.infer.scaling_intercept = 1.557
    cfg.hawkears.birdcode_platt_slope = 2
    weights = tmp_path / "custom-weights.json"
    weights.write_text('{"format_version": 1, "weights": {"B": {"birdcode": 3}}}')
    cfg.hawkears.ensemble_weights_file = str(weights)
    output = tmp_path / "targets"
    command.teacher_targets(
        str(source),
        str(output),
        db_path=str(db),
        model_mode="he+bc",
        device="cpu",
        hard=hard,
        batch_size=1,
    )
    result = read_store(str(output), "teacher-targets")
    assert result["class_codes"] == ["B", "A"]
    np.testing.assert_array_equal(result["segment_ids"][:], [22, 11])
    from hawkears.core.model_modes import scale_scores

    bird = scale_scores(np.array([0.8, 0.4], dtype=np.float32), (2, 0, 1e-7))
    he = scale_scores(
        np.array([[0.2, 0.6], [0.3, 0.7]], dtype=np.float32), (0.8784, 1.557, 1e-7)
    )
    assert result["teacher"]["weight_overrides"] == {"B": {"birdcode": 3}}
    expected = np.array([[(he[0] + 3 * bird) / 4, he[1]]] * 2, dtype=np.float32)
    pooled = command._pool_segment(expected, 0.5)
    np.testing.assert_allclose(
        result["frame_probabilities"][:],
        expected if hard is None else expected >= hard,
        atol=3e-4,
    )
    np.testing.assert_allclose(
        result["probabilities"][:], pooled if hard is None else pooled >= hard
    )
    stats = result["teacher"]["positive_target_stats"]
    assert stats["B"]["positive_segments"] == 1
    assert stats["A"]["positive_segments"] == 2
    assert stats["A"]["frame_max"] == result["frame_probabilities"][0, 1].max()
    for stage in ("Checking audio", "Generating targets"):
        for code in ("A", "B"):
            assert (
                sum(msg.startswith(f"{stage} for {code} (") for msg in caplog.messages)
                == 1
            )
    assert len(decodes) == 1
    np.testing.assert_array_equal(calls[0], [[4, 5, 6, 7]])
    np.testing.assert_array_equal(calls[1], [[0, 1, 2, 3]])
    assert result["teacher"]["calibration"]["birdcode"][0] == 2
    assert result["teacher"]["hawkears_checkpoint_calibration"] == {
        "slope": 0.8784,
        "intercept": 1.557,
    }


@pytest.mark.parametrize("failure", ["missing", "invalid"])
def test_failure_does_not_publish_or_leave_partial_output(
    inputs, tmp_path, monkeypatch, failure
):
    source, db, _, cfg = inputs
    _fake_models(monkeypatch, cfg, **{failure: True})
    output = tmp_path / "targets"
    with pytest.raises(ValueError, match="coverage|finite probabilities"):
        command.teacher_targets(
            str(source), str(output), db_path=str(db), model_mode="he+bc"
        )
    assert not output.exists()
    assert not list(tmp_path.glob(".targets-*"))


def test_existing_output_is_preserved(inputs, tmp_path, monkeypatch):
    source, db, _, cfg = inputs
    _fake_models(monkeypatch, cfg)
    output = tmp_path / "targets"
    output.mkdir()
    (output / "keep").write_text("existing")
    with pytest.raises(FileExistsError):
        command.teacher_targets(
            str(source), str(output), db_path=str(db), model_mode="he+bc"
        )
    assert (output / "keep").read_text() == "existing"


def test_hawk_teacher_selects_and_averages_frame_outputs(inputs, tmp_path, monkeypatch):
    _, _, _, cfg = inputs
    cfg.audio.spec_height = 1
    cfg.audio.spec_width = 2
    cfg.audio.convert_to_db = False
    paths = [tmp_path / name for name in ("a.ckpt", "b.ckpt")]
    for path in paths:
        path.touch()

    class Model:
        train_class_codes = ["A", "extra", "B"]
        use_sed = True

        def __init__(self, value):
            self.value = value

        def eval(self):
            return self

        def to(self, device):
            assert device == "cpu"
            return self

        def apply_training_config(self, config):
            self.cfg = config

        def predict(self, batch, device):
            assert batch.shape == (1, 1, 1, 2)
            np.testing.assert_array_equal(batch, [[[[1, 2]]]])
            # Deliberately unrelated segment scores: output must use frames.
            return (
                np.ones((1, 3)),
                np.array([[[0.1, 0.3], [0.99, 0.99], [0.4, 0.8]]], dtype=np.float32)
                * self.value,
            )

    monkeypatch.setattr(
        "britekit.models.model_loader.load_from_checkpoint",
        lambda path, **kw: Model(1 if path.endswith("a.ckpt") else 0.5),
    )
    monkeypatch.setattr(
        "britekit.core.util.expand_spectrogram", lambda spec, cfg: np.array([1, 2])
    )
    teacher = command._HawkTeacher(cfg, tmp_path, ["B", "A"], "cpu")
    actual = teacher.predict([b"spec"])
    np.testing.assert_allclose(actual, [[[0.3, 0.6], [0.075, 0.225]]])
    np.testing.assert_array_equal(teacher.coverage, [True, True])


def test_help_exposes_teacher_targets():
    result = CliRunner().invoke(cli, ["teacher-targets", "--help"])
    assert result.exit_code == 0
    assert "--dry-run" in result.output
    assert "--model-mode" in result.output
    assert "--lse-temp" in result.output
    assert "--clip" in result.output


@pytest.mark.parametrize("clip", [None, 0, 1])
def test_teacher_clip(inputs, tmp_path, monkeypatch, clip):
    source, _, _, cfg = inputs
    _fake_models(monkeypatch, cfg)
    cfg.infer.scaling_coefficient = 1
    cfg.infer.scaling_intercept = 0
    output = tmp_path / "targets"
    command.teacher_targets(
        str(source),
        str(output),
        model_mode="he",
        **({} if clip is None else {"clip": clip}),
    )
    targets = read_store(str(output), "teacher-targets")
    threshold = 0.3 if clip is None else clip
    assert targets["teacher"]["clip_threshold"] == threshold
    frames = np.array([[[0.2, 0.6], [0.3, 0.7]]] * 2, dtype=np.float32)
    segments = command._pool_segment(frames, 0.5)
    frames[frames <= threshold] = 0
    segments[segments <= threshold] = 0
    np.testing.assert_allclose(targets["frame_probabilities"][:], frames, atol=3e-4)
    np.testing.assert_allclose(targets["probabilities"][:], segments, atol=1e-6)


def test_indexed_training_store_is_supported(inputs, tmp_path, monkeypatch):
    from britekit.core.convert_pickles import _training

    source, db, _, cfg = inputs
    data = pickle.loads(source.read_bytes())
    data.update(
        class_names=["Bee", "Ay"],
        alt_names=["Bee", "Ay"],
        alt_codes=["B", "A"],
        spec_class_indexes=[[0], [1]],
    )
    store = tmp_path / "training-store"
    store.mkdir()
    _training(data, store, source)
    _fake_models(monkeypatch, cfg)
    output = tmp_path / "targets"
    command.teacher_targets(
        str(store), str(output), db_path=str(db), model_mode="he+bc"
    )
    result = read_store(str(output), "teacher-targets")
    np.testing.assert_array_equal(result["segment_ids"][:], [22, 11])
    assert result["source"]["hash_method"] == "sha256-file-map-v1"
    assert result["frame_probabilities"].shape == (2, 2, 2)


def test_selected_columns_keep_all_rows_and_remap_positive_stats(
    inputs, tmp_path, monkeypatch
):
    source, db, _, cfg = inputs
    data = pickle.loads(source.read_bytes())
    data.update(class_codes=["A", "mammal", "B"], spec_class_indexes=[[1], [2]])
    source.write_bytes(pickle.dumps(data))
    classes = tmp_path / "birds.csv"
    classes.write_text("Code\nB\nA\n")
    _fake_models(monkeypatch, cfg)
    output = tmp_path / "targets"
    command.teacher_targets(
        str(source),
        str(output),
        db_path=str(db),
        model_mode="he+bc",
        classes_path=str(classes),
    )
    target = read_store(str(output), "teacher-targets")
    assert target["class_codes"] == ["B", "A"]
    assert target["segment_ids"][:].tolist() == [22, 11]
    assert target["frame_probabilities"].shape == (2, 2, 2)
    assert set(target["teacher"]["positive_target_stats"]) == {"B"}
