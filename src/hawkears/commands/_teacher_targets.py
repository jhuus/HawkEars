"""Generate BriteKit-compatible distillation targets from HawkEars model families."""

from collections import defaultdict
from contextlib import ExitStack, closing
from copy import deepcopy
import csv
import logging
import math
from pathlib import Path
import pickle
import sqlite3

import click


def _log_species(stage, labels, codes, seen, row, position, total):
    if labels is None or len(seen) == len(codes):
        return
    for index in labels[row]:
        if index not in seen:
            seen.add(index)
            logging.info(
                "%s for %s (first encountered at segment %d/%d)",
                stage,
                codes[index],
                position,
                total,
            )


def _resolve_audio(db_path, segment_ids, recording_ids=None, *, labels=None, codes=()):
    """Read metadata without opening TrainingDatabase (which can migrate the DB)."""
    if not Path(db_path).is_file():
        raise ValueError(f"Training database does not exist: {db_path}")
    seen_classes = set()
    groups = defaultdict(list)
    errors = []
    uri = Path(db_path).resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as connection:
        for row, segment_id in enumerate(segment_ids):
            _log_species(
                "Checking audio",
                labels,
                codes,
                seen_classes,
                row,
                row + 1,
                len(segment_ids),
            )
            result = connection.execute(
                "SELECT s.RecordingID, s.Offset, r.Path FROM Segment s "
                "JOIN Recording r ON r.ID=s.RecordingID WHERE s.ID=?",
                (int(segment_id),),
            ).fetchone()
            if result is None:
                errors.append(f"Segment {segment_id}: not found in database")
                continue
            recording_id, offset, path = result
            if recording_ids is not None and recording_id != int(recording_ids[row]):
                errors.append(
                    f"Segment {segment_id}: recording ID disagrees with store"
                )
                continue
            if not isinstance(offset, (int, float)) or not math.isfinite(offset):
                errors.append(f"Segment {segment_id}: invalid audio offset {offset}")
                continue
            if not path or not Path(path).is_file():
                errors.append(f"Segment {segment_id}: audio file unavailable: {path}")
                continue
            groups[str(Path(path).resolve())].append((row, float(offset)))
    if errors:
        raise ValueError("Audio availability check failed:\n" + "\n".join(errors))
    return groups


def _segment_audio(samples, rate, offset, duration):
    """Crop on the source sample grid; pad negative starts and short tails."""
    import numpy as np

    start = int(offset * rate)
    stop = int((offset + duration) * rate)
    if stop <= 0 or start >= samples.shape[-1]:
        raise ValueError(f"Segment at {offset}s has no source audio")
    clip = np.zeros((samples.shape[0], stop - start), dtype=np.float32)
    left, right = max(0, start), min(stop, samples.shape[-1])
    clip[:, left - start : right - start] = samples[:, left:right]
    return clip


def _pool_segment(frames, temperature):
    import numpy as np
    import torch
    from britekit.models.temporal_pooling import pool_temporal_logits

    # Clip only for finite log odds, before the float16 output conversion.
    values = torch.from_numpy(np.asarray(frames, dtype=np.float32))
    logits = torch.logit(values.clamp(1e-7, 1 - 1e-7))
    return torch.sigmoid(pool_temporal_logits(logits, "logsumexp", temperature)).numpy()


class _HawkTeacher:
    def __init__(self, cfg, checkpoint_path, codes, device):
        import numpy as np
        from britekit.models import model_loader

        path = Path(checkpoint_path)
        self.paths = [path] if path.is_file() else sorted(path.glob("*.ckpt"))
        if not self.paths:
            raise ValueError(f"No teacher checkpoints found in {path}")
        self.models = []
        self.indexes = []
        self.device = device
        for path in self.paths:
            model = model_loader.load_from_checkpoint(
                str(path), apply_training_config=False
            ).eval()
            model.apply_training_config(deepcopy(cfg))
            model = model.to(device)
            teacher_codes = list(model.train_class_codes)
            if len(set(teacher_codes)) != len(teacher_codes):
                raise ValueError(f"Duplicate teacher class codes in {path}")
            self.indexes.append(
                np.asarray(
                    [
                        teacher_codes.index(code) if code in teacher_codes else -1
                        for code in codes
                    ]
                )
            )
            if not model.use_sed:
                raise ValueError("Teacher-target generation requires SED frame outputs")
            self.models.append(model)
        self.audio = self.models[0].cfg.audio
        self.fps = self.models[0].cfg.train.sed_fps
        keys = (
            "spec_height",
            "spec_width",
            "spec_duration",
            "sampling_rate",
            "win_length",
            "n_fft",
            "min_freq",
            "max_freq",
            "freq_scale",
            "mel_norm",
            "log_freq_gain",
            "power",
            "decibels",
        )
        for model in self.models:
            settings = model.cfg.audio
            for key in keys:
                if getattr(settings, key) != getattr(self.audio, key):
                    raise ValueError(f"Teacher ensemble source features differ: {key}")
            if settings.decibels and (settings.top_db, settings.db_power) != (
                self.audio.top_db,
                self.audio.db_power,
            ):
                raise ValueError("Teacher ensemble dB source features differ")
            if settings.convert_to_db and settings.decibels:
                raise ValueError("convert_to_db requires linear stored spectrograms")
            if model.cfg.train.sed_fps != self.fps:
                raise ValueError("Teacher ensemble frame rates differ")
        self.coverage = np.logical_or.reduce([index >= 0 for index in self.indexes])

    def predict(self, specs):
        import numpy as np
        from britekit.core import util
        from britekit.core.audio_util import convert_to_db

        batch = np.stack(
            [
                util.expand_spectrogram(spec, cfg=self.models[0].cfg).reshape(
                    1, self.audio.spec_height, self.audio.spec_width
                )
                for spec in specs
            ]
        ).astype(np.float32)
        count = round(self.audio.spec_duration * self.fps)
        scores = np.zeros((len(specs), len(self.coverage), count), dtype=np.float32)
        votes = np.zeros(len(self.coverage), dtype=np.int32)
        for model, indexes in zip(self.models, self.indexes):
            settings = model.cfg.audio
            values = batch
            if settings.convert_to_db:
                values = convert_to_db(
                    batch, settings.power, settings.top_db, db_power=settings.db_power
                )
            _, frames = model.predict(values, self.device)
            expected = (len(specs), len(model.train_class_codes), count)
            if frames is None or np.shape(frames) != expected:
                raise ValueError(
                    f"Unexpected HawkEars frame output; expected {expected}"
                )
            _validate_scores(frames)
            present = indexes >= 0
            scores[:, present] += np.asarray(frames)[:, indexes[present]]
            votes[present] += 1
        scores[:, self.coverage] /= votes[self.coverage][None, :, None]
        return scores


def _validate_scores(scores):
    import numpy as np

    if not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1)):
        raise ValueError("Teacher scores must be finite probabilities in [0, 1]")


def _fingerprints(paths):
    from britekit.commands._teacher_targets import _sha256

    return [{"path": str(path), "sha256": _sha256(path)} for path in paths]


class _SelectedLabels:
    """Translate sparse positive labels without materializing the training store."""

    def __init__(self, labels, columns):
        self.labels = labels
        self.columns = {source: target for target, source in enumerate(columns)}

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, row):
        return [self.columns[i] for i in self.labels[row] if i in self.columns]


def teacher_targets(
    train_pickle_path: str,
    output_path: str | None = None,
    *,
    db_path: str | None = None,
    checkpoint_path: str | None = None,
    model_mode: str | None = None,
    cfg_path: str | None = None,
    data_root: str | None = None,
    batch_size: int = 256,
    device: str | None = None,
    hard: float | None = None,
    lse_temp: float = 0.5,
    dry_run: bool = False,
    classes_path: str | None = None,
    clip: float = 0.3,
) -> None:
    """Generate segment and frame targets in training-store class/segment order.

    --classes selects output columns in CSV Code order. All segment IDs are retained.
    HawkEars scores stored spectrograms. External families score matching audio
    clips resolved through the BriteKit training database, with zero padding at
    recording boundaries. Species weights combine regionally calibrated frame scores; occurrence filters, heuristics and detection cutoffs are omitted.
    Segment probabilities use normalized LSE over combined frame log odds.

    --dry-run validates store IDs, database links and audio-file availability;
    it does not decode audio, load models or create an output directory.
    """
    import numpy as np
    from britekit.core import util
    from britekit.core.indexed_store import read_store
    from hawkears.core.config_loader import get_config
    from hawkears.core.model_modes import load_weight_overrides, parse_model_mode

    if not 0 <= clip <= 1:
        raise ValueError("clip must be between 0 and 1")
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    if not math.isfinite(lse_temp) or lse_temp <= 0:
        raise ValueError("lse_temp must be finite and positive")
    if hard is not None and not 0 <= hard <= 1:
        raise ValueError("hard must be between 0 and 1")
    cfg = deepcopy(get_config(cfg_path, data_root=data_root))
    families = parse_model_mode(model_mode or cfg.hawkears.model_mode)
    if (any(family != "hawkears" for family in families) or dry_run) and not db_path:
        raise ValueError("--db is required for external model families and --dry-run")
    if not dry_run and output_path is None:
        raise ValueError("--output is required unless --dry-run is specified")
    overrides = load_weight_overrides(cfg, families)
    source = Path(train_pickle_path)
    if source.is_dir():
        data = read_store(str(source), "training")
    else:
        with source.open("rb") as stream:
            data = pickle.load(stream)
    codes = list(data["class_codes"])
    ids = np.asarray(list(data["spec_segment_ids"]))
    specs = data["spec_values"]
    if not codes or any(
        not isinstance(code, str) or not code.strip() for code in codes
    ):
        raise ValueError("Training class codes must be nonempty strings")
    if len(set(codes)) != len(codes):
        raise ValueError("Training class codes must be unique")
    if classes_path is not None:
        with open(classes_path, newline="", encoding="utf-8-sig") as stream:
            reader = csv.DictReader(stream)
            if "Code" not in (reader.fieldnames or []):
                raise ValueError("Classes CSV requires a Code column")
            selected = [(row["Code"] or "").strip() for row in reader]
        if not selected or not all(selected) or len(set(selected)) != len(selected):
            raise ValueError("Classes CSV requires unique, nonempty class codes")
        unknown = sorted(set(selected) - set(codes))
        if unknown:
            raise ValueError(f"Classes missing from training store: {unknown}")
        codes = selected
    if ids.ndim != 1 or ids.dtype.kind not in "iu" or not len(ids):
        raise ValueError("Training data requires nonempty integer segment IDs")
    if len(np.unique(ids)) != len(ids) or len(specs) != len(ids):
        raise ValueError(
            "Training segment IDs must be unique and match spectrogram count"
        )
    recording_ids = data.get("spec_recording_ids")
    if recording_ids is not None and len(recording_ids) != len(ids):
        raise ValueError("Training recording IDs must match segment count")
    if db_path:
        logging.info("Checking audio availability for %d training segments", len(ids))
    groups = (
        _resolve_audio(
            db_path,
            ids,
            recording_ids,
            labels=data.get("spec_class_indexes"),
            codes=data["class_codes"],
        )
        if db_path
        else {}
    )
    if dry_run:
        logging.info(
            "Audio availability check passed: %d segments, %d recordings",
            len(ids),
            len(groups),
        )
        return
    assert output_path is not None
    # Reserve a fresh output before expensive model loading; publish only on success.
    from britekit.core.convert_pickles import _destination

    with _destination(Path(output_path)) as directory, ExitStack() as resources:
        _generate(
            data,
            source,
            directory,
            resources,
            ids,
            codes,
            groups,
            cfg,
            families,
            overrides,
            checkpoint_path,
            batch_size,
            device or util.get_device(),
            hard,
            lse_temp,
            db_path,
            clip,
        )


def _generate(
    data,
    source,
    directory,
    resources,
    ids,
    codes,
    groups,
    cfg,
    families,
    overrides,
    checkpoint_path,
    batch_size,
    device,
    hard,
    lse_temp,
    db_path,
    clip,
):
    import numpy as np
    from britekit.commands._teacher_targets import _source_fingerprint
    from britekit.core.teacher_target_stats import TeacherTargetStats
    from britekit.core.audio import decode_audio
    from britekit.core.convert_pickles import _manifest, _save
    from hawkears.core.model_modes import (
        calibration,
        combine_scores,
        family_weights,
        ensemble_metadata,
        load_birdcode,
        load_birdnet,
        prepare_birdnet,
        scale_scores,
    )

    parameters = {family: calibration(cfg, family) for family in families}
    hawk = None
    artifacts = []
    if "hawkears" in families:
        hawk = _HawkTeacher(cfg, checkpoint_path or cfg.misc.ckpt_folder, codes, device)
        cfg.audio = deepcopy(hawk.audio)
        cfg.train.sed_fps = hawk.fps
        artifacts.extend(hawk.paths)
    external = {}
    mappings = {}
    if "birdcode" in families:
        external["birdcode"], mappings["birdcode"] = load_birdcode(
            cfg, codes, device=device
        )
        root = Path(cfg.hawkears.birdcode_checkpoint)
        artifacts.extend(
            root / name
            for name in (
                "config.json",
                "checkpoint/best_model.pt",
                "checkpoint/labels.txt",
            )
        )
    if "birdnet" in families:
        snapshot = prepare_birdnet(cfg)
        external["birdnet"], mappings["birdnet"] = load_birdnet(
            cfg, codes, snapshot, device=device
        )
        artifacts.extend(
            [
                snapshot[0],
                Path(cfg.hawkears.birdnet_checkpoint)
                / mappings["birdnet"]["birdnet"]["labels_file"],
            ]
        )
    weights = family_weights(families, codes, overrides)
    duration, fps = cfg.audio.spec_duration, cfg.train.sed_fps
    frame_count = round(duration * fps)
    if frame_count < 1:
        raise ValueError("Target grid must have at least one frame")

    def mapped(name, shape, dtype):
        array = np.lib.format.open_memmap(
            directory / f"{name}.npy", mode="w+", dtype=dtype, shape=shape
        )
        resources.callback(array._mmap.close)
        resources.callback(array.flush)
        return array

    segments = mapped("probabilities", (len(ids), len(codes)), np.float32)
    frames = mapped(
        "frame_probabilities", (len(ids), len(codes), frame_count), np.float16
    )
    # Grouping avoids repeated decoding while writing rows in the original store order.
    jobs = groups.items() if external else [(None, [(i, 0) for i in range(len(ids))])]
    labels = data.get("spec_class_indexes")
    stats_labels = labels
    training_codes = list(data["class_codes"])
    if labels is not None and training_codes != codes:
        stats_labels = _SelectedLabels(labels, [training_codes.index(c) for c in codes])
    stats = TeacherTargetStats(codes, stats_labels, len(ids))
    seen_classes = set()
    completed = 0
    for path, rows in jobs:
        decoded = decode_audio(path) if external else None
        for start in range(0, len(rows), batch_size):
            chunk = rows[start : start + batch_size]
            indexes = [row for row, _ in chunk]
            for position, row in enumerate(indexes, completed + 1):
                _log_species(
                    "Generating targets",
                    labels,
                    training_codes,
                    seen_classes,
                    row,
                    position,
                    len(ids),
                )
            hawk_frames = (
                hawk.predict([data["spec_values"][row] for row in indexes])
                if hawk
                else None
            )
            combined = []
            for local, (row, offset) in enumerate(chunk):
                maps = []
                if hawk is not None:
                    maps.append(
                        (
                            scale_scores(hawk_frames[local].T, parameters["hawkears"]),
                            np.ones(frame_count, dtype=bool),
                            hawk.coverage,
                        )
                    )
                for family, backend in external.items():
                    samples, rate = decoded
                    audio_clip = _segment_audio(samples, rate, offset, duration)
                    result = backend.get_frame_map(
                        path,
                        decoded_audio=(audio_clip, rate),
                        recording_duration_sec=duration,
                    )
                    _validate_scores(result.scores)
                    if result.scores.shape != (frame_count, len(codes)):
                        raise ValueError(
                            f"{family} frame output does not match target grid"
                        )
                    maps.append(
                        (
                            scale_scores(result.scores, parameters[family]),
                            result.frame_coverage,
                            result.class_coverage,
                        )
                    )
                scores, available = combine_scores(maps, weights=weights)
                if not available.all():
                    missing = [codes[i] for i in np.flatnonzero(~available.all(axis=0))]
                    raise ValueError(
                        f"Segment {ids[row]} has missing teacher coverage: {missing}"
                    )
                _validate_scores(scores)
                combined.append(scores.T)
            values = np.stack(combined)
            pooled = _pool_segment(values, lse_temp)
            segment_batch = (pooled >= hard if hard is not None else pooled).astype(
                np.float32, copy=False
            )
            frame_batch = (values >= hard if hard is not None else values).astype(
                np.float16, copy=False
            )
            if clip:
                segment_batch[segment_batch <= clip] = 0
                frame_batch[frame_batch <= clip] = 0
            segments[indexes] = segment_batch
            frames[indexes] = frame_batch
            stats.update(indexes, segment_batch, frame_batch)
            completed += len(chunk)
            logging.info("Teacher targets: %d/%d segments", completed, len(ids))
    _save(directory, "segment_ids", ids)
    metadata = {
        "format_version": 2,
        "class_codes": codes,
        "source": _source_fingerprint(source),
        "teacher": {
            "model_mode": "+".join(families),
            "positive_target_stats": stats.summary(),
            **ensemble_metadata(families, codes, overrides),
            "calibration": parameters,
            "mappings": mappings,
            "checkpoints": _fingerprints(artifacts),
            "segment_pooling": "logsumexp",
            "lse_temp": lse_temp,
            "logit_epsilon": 1e-7,
            "frame_rate": fps,
            "segment_duration": duration,
            "hard_labels": hard is not None,
            "hard_threshold": hard,
            "clip_threshold": clip,
            "database": str(Path(db_path).resolve()) if db_path else None,
        },
    }
    if hawk is not None:
        from britekit.core.util import cfg_to_pure

        metadata["teacher"]["hawkears_checkpoint_calibration"] = {
            "slope": cfg_to_pure(cfg.infer.scaling_coefficient),
            "intercept": cfg_to_pure(cfg.infer.scaling_intercept),
        }
    _manifest(directory, "teacher-targets", source, len(ids), metadata)


@click.command(name="teacher-targets", help=teacher_targets.__doc__)
@click.argument("train_pickle_path", type=click.Path(exists=True))
@click.option(
    "--db",
    "db_path",
    type=click.Path(exists=True, dir_okay=False),
    help="BriteKit training database supplying segment audio paths and offsets.",
)
@click.option(
    "--checkpoints",
    "checkpoint_path",
    type=click.Path(exists=True),
    help="HawkEars checkpoint or ensemble directory (default: configured path).",
)
@click.option(
    "-o",
    "--output",
    "output_path",
    type=click.Path(file_okay=False),
    help="New indexed teacher-target store; required except with --dry-run.",
)
@click.option(
    "--classes",
    "classes_path",
    type=click.Path(exists=True, dir_okay=False),
    help="CSV with a Code column selecting teacher outputs.",
)
@click.option("--model-mode", help="Model families, e.g. hawkears+birdcode (he+bc).")
@click.option("-c", "--cfg", "cfg_path", type=click.Path(exists=True, dir_okay=False))
@click.option(
    "--data-root", type=click.Path(file_okay=False), help="HawkEars data root."
)
@click.option(
    "--batch-size", type=click.IntRange(min=1), default=256, show_default=True
)
@click.option("--device", type=click.Choice(["cpu", "cuda", "mps"]))
@click.option(
    "--clip",
    type=click.FloatRange(0, 1),
    default=0.3,
    show_default=True,
    help="Zero final segment and frame scores at or below this value after any --hard conversion. Use 0 to disable.",
)
@click.option(
    "--hard", type=click.FloatRange(0, 1), help="Threshold segment/frame targets."
)
@click.option(
    "--lse-temp",
    type=click.FloatRange(min=0, min_open=True),
    default=0.5,
    show_default=True,
    help="Temperature for normalized LSE segment pooling.",
)
@click.option(
    "--dry-run", is_flag=True, help="Check database links and audio availability only."
)
def _teacher_targets_cmd(**kwargs):
    from britekit.core import util

    util.set_logging()
    try:
        teacher_targets(**kwargs)
    except (ValueError, OSError, sqlite3.Error) as exc:
        raise click.ClickException(str(exc)) from exc
