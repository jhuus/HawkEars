#!/usr/bin/env python3

from concurrent.futures import FIRST_EXCEPTION, ThreadPoolExecutor, wait
from contextlib import nullcontext
import importlib
import logging
import os
from pathlib import Path
import threading
from time import perf_counter
from typing import Callable, Collection, Mapping, Optional, Sequence

import numpy as np
import polars as pl
import pandas as pd

from britekit import util
from britekit.core.exceptions import InferenceError
from britekit.core.frame_grid import frame_count

from hawkears.core.frame_cache import CACHE_DIRECTORY, FrameData
from hawkears.core.inference_cache import create_cache
from hawkears.core.config import HawkEarsBaseConfig
from hawkears.core.class_manager import ClassManager, checkpoint_class_rows
from hawkears.core.analysis_result import (
    AnalysisProgress,
    AnalysisRecordingResult,
    AnalysisResult,
    InferenceDetection,
)
from hawkears.core.occurrence_manager import OccurrenceManager
from hawkears.core.preview import decode_window
from hawkears.core.raven import write_raven_selection_table
from hawkears.core.worker_models import Predictor, WorkerModelCache, main_model_options
from hawkears.heuristics.base import HeuristicsManager
from hawkears.core.model_modes import (
    BIRDNET_OVERLAP_POOLING,
    calibration,
    combine_scores,
    family_weights,
    ensemble_metadata,
    load_weight_overrides,
    load_birdcode,
    load_birdnet,
    parse_model_mode,
    prepare_birdnet,
    regional_class_rows,
    regional_birdcode_mapping,
    scale_scores,
    supported_codes,
)
from hawkears.core.window_calibration import WindowScoreLabeler, window_calibration

logger = logging.getLogger(__name__)


def _show_top_scores(labeler, window: np.ndarray) -> None:
    """Rank the first window by peak score, excluding missing evidence (-1)."""
    if not len(window):
        return

    peaks = window.max(axis=0)
    names = labeler._get_names()
    for index in np.argsort(-peaks, kind="stable")[:10]:
        if peaks[index] >= 0:
            logging.info("%s: %.4f", names[index], peaks[index])


def output_recording_names(paths: Sequence[str], input_root: Path) -> dict[str, str]:
    """Keep legacy stems unless a run needs paths to distinguish recordings."""
    stems = [Path(path).stem.casefold() for path in paths]
    if len(stems) == len(set(stems)):
        return {path: Path(path).stem for path in paths}
    root = input_root.expanduser().resolve()
    resolved = [Path(path).expanduser().resolve() for path in paths]
    if any(not path.is_relative_to(root) for path in resolved):
        root = Path(os.path.commonpath([str(root), *(str(p.parent) for p in resolved)]))
    return {
        path: full.relative_to(root).as_posix() for path, full in zip(paths, resolved)
    }


def find_recording_paths(input_path: str, recurse: bool = False) -> list[str]:
    """Return the audio files HawkEars would analyze for an input path."""
    if os.path.isfile(input_path):
        return [input_path]
    recording_paths = util.get_audio_files(input_path)
    if recurse:
        for subdir in next(os.walk(input_path))[1]:
            if subdir == CACHE_DIRECTORY:
                continue
            recording_paths.extend(
                find_recording_paths(os.path.join(input_path, subdir), recurse=True)
            )
    elif not recording_paths:
        logging.error(f'No audio recordings found in "{input_path}"')
    return recording_paths


class Analyzer:
    """
    Basic inference logic using Predictor class, with multi-threading and multi-recording support.
    """

    song_cache = None
    songs_only_root: Path | None = None
    frame_cache = None
    recording_date: str | None = None
    do_frames = False
    global_catalog = None
    model_mode = "hawkears"
    model_families = ("hawkears",)
    _window_platt = None
    _hawk_platt = (1.0, 0.0, 1e-7)
    inference_started_at: float | None = None
    inference_finished_at: float | None = None
    audio_seconds = 0.0

    def __init__(
        self,
        cfg: HawkEarsBaseConfig,
        include_names: Collection[str] | None = None,
        *,
        scope="canada",
    ):
        self.cfg = cfg
        self.dataframes: list = []
        self.rarities_dataframes: list = []
        self.result_dataframes: list[tuple[Path, pd.DataFrame]] = []
        self._dataframes_lock = threading.Lock()
        self._progress_lock = threading.Lock()
        self.model_mode = cfg.hawkears.model_mode
        self.model_families = parse_model_mode(self.model_mode)
        self._window_platt = window_calibration(cfg, self.model_families, scope)
        self._weight_overrides = load_weight_overrides(
            cfg, self.model_families, scope=scope
        )
        if scope == "global":
            from hawkears.core.global_scope import GlobalCatalog, full_checkpoint

            self.global_catalog = GlobalCatalog()
            if "birdcode" in self.model_families:
                self._birdcode_mapping = self.global_catalog.mapping("birdcode")
                cfg.hawkears.birdcode_checkpoint = str(
                    full_checkpoint(
                        cfg.hawkears.birdcode_checkpoint,
                        self._birdcode_mapping["birdcode"]["labels_sha256"],
                    )
                )
        elif "birdcode" in self.model_families:
            self._birdcode_mapping = regional_birdcode_mapping(cfg)
        if "hawkears" in self.model_families:
            self._hawk_platt = calibration(cfg, "hawkears")
        if self.global_catalog:
            self.class_mgr = ClassManager(
                self.global_catalog.label_config(cfg),
                include_names,
                apply_taxonomy=False,
                class_rows=self.global_catalog.rows,
                casefold_common_names=True,
            )
        elif "hawkears" in self.model_families:
            self.class_mgr = ClassManager(cfg, include_names)
        else:
            self.class_mgr = ClassManager(
                cfg, include_names, class_rows=regional_class_rows(cfg)
            )
        self._external_platt = {
            family: calibration(cfg, family)
            for family in self.model_families
            if family != "hawkears"
        }
        if "birdnet" in self.model_families:
            self._birdnet_snapshot = (
                prepare_birdnet(cfg, self.global_catalog.birdnet_mapping())
                if self.global_catalog
                else prepare_birdnet(cfg)
            )

        self._validate_selection(scope)

    def _validate_selection(self, scope):
        """Reject explicitly requested labels without a positive-weight source."""
        manager = self.class_mgr
        if not manager.include_set:
            return
        families = self.model_families
        hawkears_codes = manager.explicit_codes
        if self.global_catalog and "hawkears" in families:
            hawkears_codes = [row[1] for row in checkpoint_class_rows(self.cfg)]
        supported = supported_codes(
            families,
            manager.explicit_codes,
            self._weight_overrides,
            hawkears_codes=hawkears_codes,
            birdcode_mapping=self._birdcode_mapping if "birdcode" in families else None,
            birdnet_codes=(
                self._birdnet_snapshot[3].keys() if "birdnet" in families else ()
            ),
            global_catalog=self.global_catalog,
        )

        problems = []
        unsupported = manager.explicit_codes - supported
        if unsupported:
            labels = sorted(
                f"{info.name} ({info.model_code})"
                for info in manager.all_classes()
                if info.model_code in unsupported
            )
            problems.append(
                "No selected model with positive weight supports " + ", ".join(labels)
            )
        if manager.unknown_labels:
            problems.append(
                "Unknown include labels: " + ", ".join(sorted(manager.unknown_labels))
            )
        if problems:
            raise InferenceError(
                f"Invalid selection for scope {scope}, model mode {self.model_mode}. "
                + ". ".join(problems)
            )

    def _load_heuristics_manager(self, audio):
        """
        Load a HeuristicsManager subclass, if one was specified.
        """
        class_path = self.cfg.hawkears.heuristics_manager
        if (
            class_path is None
            or self.global_catalog is not None
            or "hawkears" not in self.model_families
        ):
            return None

        module_path, class_name = class_path.rsplit(".", 1)

        module = importlib.import_module(module_path)
        cls = getattr(module, class_name)

        if not issubclass(cls, HeuristicsManager):
            raise TypeError(f"{class_path} must subclass HeuristicsManager")

        from hawkears.heuristics.canada.main import CanadaHeuristicsManager

        if cls is CanadaHeuristicsManager:
            cached = self.frame_cache is not None
            return cls(
                self.cfg,
                self.class_mgr,
                self.occur_mgr,
                None if cached else audio,
                cache=cached,
                recording_date=self.recording_date,
            )
        return cls(self.cfg, self.class_mgr, self.occur_mgr, audio)

    @staticmethod
    def _split_list(input_list, n):
        """
        Split the input list into `n` lists based on index modulo `n`.

        Args:
        - input_list (list): The input list to split.
        - n (int): Number of resulting groups.

        Returns:
            List[List]: A list of `n` lists, where each sublist contains elements
                        whose indices mod n are equal.
        """
        result = [[] for _ in range(n)]
        for i, item in enumerate(input_list):
            result[i % n].append(item)
        return result

    def _start_inference(self) -> None:
        # Wait for asynchronous model transfers before releasing the workers.
        device = util.get_device()
        if device.startswith("cuda"):
            import torch

            torch.cuda.synchronize(device)
        elif device == "mps":
            import torch

            torch.mps.synchronize()
        self.inference_started_at = perf_counter()

    def _score_labeler(self, classes):
        return WindowScoreLabeler(
            self.class_mgr.cfg,
            [entry.name for entry in classes],
            [entry.code for entry in classes],
            [entry.alt_name for entry in classes],
            [entry.alt_code for entry in classes],
            window_platt=self._window_platt,
        )

    def _process_recordings(
        self,
        recording_paths,
        output_path,
        start_seconds,
        thread_num,
        top=False,
        progress=None,
        task_id=None,
        file_sizes=None,
        progress_callback=None,
        cancellation_callback=None,
        *,
        skip_unreadable=False,
        worker_models: WorkerModelCache | None = None,
    ):
        """
        This runs on its own thread and processes all recordings in the given list.

        Args:
        - recording_paths (list): Individual recording paths.
        - output_path (str): Where to write the output.
        - start_seconds (float): Where to start processing each recording, in seconds from start.
        - thread_num (int): Thread number
        - top (bool): Show the highest peak scores in the first window.
        - progress (rich.progress.Progress, optional): Progress bar instance for status updates.
        - task_id: Task ID for the progress bar.
        - file_sizes (dict, optional): Mapping of recording_path to file size in bytes.
        """
        frames_only = self.do_frames and not (
            self.do_audacity
            or self.do_csv
            or self.do_raven
            or self.return_results
            or self.recording_callback is not None
        )
        song_filter = None
        if self.songs_only_root is not None and not frames_only:
            from hawkears.core.songs_only import SongFilter

            song_filter = SongFilter(
                self.songs_only_root, self.cfg, self.class_mgr, self.song_cache
            )
        cache = self.frame_cache
        # Preview inference uses a clip-local grid. Restore the source offset
        # only when writing labels or returning detections.
        offset = start_seconds if top else 0.0
        if top:
            start_seconds = 0.0
        first_frame = (
            frame_count(start_seconds, self.cfg.train.sed_fps) if start_seconds else 0
        )
        predictor = labeler = projection = weights = None
        external = {}
        mappings = {}
        decode_errors = ()
        codes = []
        initialized = False

        def initialize_predictors():
            nonlocal predictor, labeler, projection, weights
            nonlocal external, mappings, decode_errors, codes, initialized
            predictor = (
                Predictor(
                    self.cfg.misc.ckpt_folder,
                    cfg=self.cfg,
                    **main_model_options(self.cfg),
                )
                if "hawkears" in self.model_families
                else None
            )
            labeler = predictor
            if (
                predictor is not None
                and self._window_platt is not None
                and not frames_only
            ):
                labeler = self._score_labeler(self.class_mgr.all_classes())
            if self.global_catalog or self.model_families != ("hawkears",):
                classes = self.class_mgr.all_classes()
                codes = [entry.model_code for entry in classes]
                if self.global_catalog and predictor is not None:
                    projection = self.global_catalog.projection(predictor.class_codes)
                    labeler = None
                elif predictor is not None and predictor.class_codes != codes:
                    raise InferenceError("HawkEars checkpoint class order disagrees")
                if "birdcode" in self.model_families:
                    from britekit.core.birdcode import BirdCodeDecodeError

                    external["birdcode"], mappings["birdcode"] = load_birdcode(
                        self.cfg,
                        codes,
                        mapping=self._birdcode_mapping,
                        full_head=self.global_catalog is not None,
                    )
                    decode_errors += (BirdCodeDecodeError,)
                if "birdnet" in self.model_families:
                    from britekit.core.birdnet import BirdNetDecodeError

                    external["birdnet"], mappings["birdnet"] = load_birdnet(
                        self.cfg, codes, self._birdnet_snapshot
                    )
                    decode_errors += (BirdNetDecodeError,)
                weights = family_weights(
                    self.model_families, codes, self._weight_overrides
                )
                if labeler is None:
                    labeler = self._score_labeler(classes)
            initialized = True

        # Cold workers retain the coordinated CUDA startup. A worker starting
        # with a hit defers its predictors until its first missing or bad entry.
        with worker_models.startup() if worker_models is not None else nullcontext():
            if cache is None or not cache.contains(
                cache.snapshot(Path(recording_paths[0]).resolve())
            ):
                initialize_predictors()
            else:
                classes = self.class_mgr.all_classes()
                codes = [entry.model_code for entry in classes]
                labeler = self._score_labeler(classes)
                if "birdnet" in self.model_families:
                    mappings["birdnet"] = self._birdnet_snapshot[1]
                if "birdcode" in self.model_families:
                    mappings["birdcode"] = self._birdcode_mapping
            heuristics_manager = (
                self._load_heuristics_manager(
                    predictor.audio if predictor is not None else None
                )
                if not frames_only
                else None
            )

        if worker_models is None:
            self._start_inference()

        # Initial_start_times is a list of seed values for the spectrogram start times.
        # For example, suppose initial_start_times = [0, 1.0, 2.0] with 3 models.
        # Then model 1 uses [0, 3, 6, ...], model 2 uses [-2.0, 1.0, 4.0, ...], and
        # model 3 uses [-1.0, 2.0, 5.0, ...].
        end_offset = start_seconds + self.cfg.audio.spec_duration - 0.5

        if "hawkears" not in self.model_families:
            initial_start_times = []
        elif top:
            # Every HawkEars model scores the same single window.
            initial_start_times = [0.0]
        elif self.cfg.infer.max_models == 12:
            # models will be paired up, 6 per segment at 1/2-second intervals
            initial_start_times = util.get_range(start_seconds, end_offset, 0.5)
        elif self.cfg.infer.max_models == 9:
            # 6 at 1/2-second intervals, then 3 overlapping at 1-second intervals
            initial_start_times = util.get_range(start_seconds, end_offset, 0.5)
            initial_start_times.extend(
                [start_seconds, start_seconds + 1, start_seconds + 2]
            )
        elif self.cfg.infer.max_models == 6:
            # # 3 at 1-second intervals, then overlap the next 3 with the first 3
            initial_start_times = [start_seconds, start_seconds + 1, start_seconds + 2]
        elif self.cfg.infer.max_models == 5:
            # Cover all five half-second phases of the default 2.5-second hop.
            initial_start_times = [
                start_seconds,
                start_seconds + 1,
                start_seconds + 2,
                start_seconds + 0.5,
                start_seconds + 1.5,
            ]
        elif self.cfg.infer.max_models == 4:
            # Stagger the four models across the default 2.5-second hop.
            initial_start_times = [
                start_seconds,
                start_seconds + 0.5,
                start_seconds + 2,
                start_seconds + 1.5,
            ]
        elif self.cfg.infer.max_models == 3:
            # 3 at 1-second intervals
            initial_start_times = [start_seconds, start_seconds + 1, start_seconds + 2]
        elif self.cfg.infer.max_models == 2:
            # 2 at 1.5-second intervals
            initial_start_times = [start_seconds, start_seconds + 1.5]
        elif self.cfg.infer.max_models == 1:
            # 1 at 3-second intervals
            initial_start_times = [start_seconds]
        else:
            raise Exception(f"Invalid max_models value={self.cfg.infer.max_models}")

        logging.debug(
            f"[Thread {thread_num}] Initial start times={initial_start_times}"
        )

        # Remove any that go past end of recording
        for i in range(1, len(initial_start_times), 1):
            if initial_start_times[i] > end_offset:
                initial_start_times = initial_start_times[:i]
                break

        for recording_path in recording_paths:
            if cancellation_callback is not None and cancellation_callback():
                break
            if progress is None and not self.quiet:
                logging.info(f"[Thread {thread_num}] Processing {recording_path}")

            recording = (
                cache.snapshot(Path(recording_path).resolve()) if cache else None
            )
            data = cache.load(recording) if cache else None
            if cache:
                with self._progress_lock:
                    if data is None:
                        self.cache_misses += 1
                    else:
                        self.cache_hits += 1
            decode_options = {}
            cache_miss = data is None
            if data is not None:
                frame_map, coverage, available = (
                    data.scores,
                    data.frame_coverage,
                    data.coverage,
                )
                audio_seconds = data.audio_seconds
                recording_duration = start_seconds + audio_seconds
            else:
                if not initialized:
                    initialize_predictors()
                coverage = available = None
                if top or len(self.model_families) > 1:
                    from britekit.core.audio import decode_audio

                    try:
                        decode_options["decoded_audio"] = (
                            decode_window(
                                recording_path, offset, self.cfg.audio.spec_duration
                            )
                            if top
                            else decode_audio(recording_path)
                        )
                    except (OSError, RuntimeError, ValueError) as exc:
                        if not skip_unreadable:
                            raise InferenceError(
                                f'Could not load recording "{recording_path}": {exc}'
                            ) from exc
                        logger.warning(
                            "Skipping unreadable recording %s: %s", recording_path, exc
                        )
                        if progress is not None:
                            progress.advance(task_id, file_sizes.get(recording_path, 0))
                        continue
                recording_duration = None
                if predictor is None:
                    frame_map = None
                elif (
                    top
                    or self.do_frames
                    or cache is not None
                    or external
                    or projection
                    or self._hawk_platt[:2] != (1, 0)
                ):
                    scored = predictor.get_overlapping_scores(
                        recording_path,
                        initial_start_times,
                        return_coverage=True,
                        **decode_options,
                    )
                    frame_map, coverage = (None, None) if scored is None else scored
                else:
                    frame_map = predictor.get_overlapping_scores(
                        recording_path, initial_start_times
                    )

                hawk_decode_error = (
                    getattr(predictor.audio, "load_error", None)
                    if frame_map is None and predictor is not None
                    else None
                )
                if (
                    external or (projection and frame_map is not None)
                ) and hawk_decode_error is None:
                    maps = []
                    duration = None
                    if frame_map is not None:
                        duration = predictor.audio.seconds()
                        hawk_scores = scale_scores(frame_map, self._hawk_platt)
                        if projection:
                            maps.append(
                                (
                                    projection.apply(hawk_scores),
                                    coverage,
                                    projection.coverage,
                                )
                            )
                        else:
                            maps.append(
                                (hawk_scores, coverage, np.ones(len(codes), dtype=bool))
                            )
                    try:
                        for family, backend in external.items():
                            result = backend.get_frame_map(
                                recording_path,
                                start_seconds=start_seconds,
                                recording_duration_sec=duration,
                                **decode_options,
                            )
                            if (
                                predictor is None
                                and "decoded_audio" not in decode_options
                            ):
                                recording_duration = result.duration_seconds
                            maps.append(
                                (
                                    scale_scores(
                                        result.scores, self._external_platt[family]
                                    ),
                                    result.frame_coverage,
                                    result.class_coverage,
                                )
                            )
                    except decode_errors as exc:
                        if not skip_unreadable:
                            raise
                        logger.warning("Skipping unreadable recording: %s", exc)
                        if progress is not None:
                            progress.advance(task_id, file_sizes.get(recording_path, 0))
                        continue
                    frame_map, available = combine_scores(
                        maps,
                        weights=weights[-len(maps) :] if weights else None,
                        first_frame=first_frame,
                    )
                    coverage = available.any(axis=1)

                if frame_map is None:
                    audio_error = hawk_decode_error
                    logger.warning(
                        "No predictions generated for %s (length=%.2f seconds, "
                        "audio_error=%s)",
                        recording_path,
                        predictor.audio.seconds(),
                        audio_error,
                    )
                    if audio_error is not None and not skip_unreadable:
                        raise InferenceError(
                            f'Could not load recording "{recording_path}": '
                            f"{audio_error or 'unknown audio decoding error'}"
                        )
                    if progress is not None:
                        progress.advance(task_id, file_sizes.get(recording_path, 0))
                    if audio_error is not None:
                        logger.warning(
                            "Skipping unreadable recording %s", recording_path
                        )
                        continue
                    if progress is None and not self.quiet:
                        logging.info(
                            f"No predictions generated for {recording_path} (length = {predictor.audio.seconds():.2f} seconds)"
                        )
                    if self.recording_callback is not None:
                        self.recording_callback(
                            AnalysisRecordingResult(Path(recording_path), ())
                        )
                    self._recording_finished(recording_path, progress_callback)
                    continue

                # Frame rows use a rounded grid. Retain the decoded boundary
                # before heuristics resample the signal or a cache hit skips I/O.
                if "decoded_audio" in decode_options:
                    recording_duration = (
                        decode_options["decoded_audio"][0].shape[-1]
                        / decode_options["decoded_audio"][1]
                    )
                elif predictor is not None:
                    recording_duration = getattr(
                        predictor.audio, "source_duration", None
                    )
                    if recording_duration is None:
                        recording_duration = predictor.audio.seconds()
                if recording_duration is None:
                    raise InferenceError("Missing decoded recording duration.")
                audio_seconds = max(0.0, recording_duration - start_seconds)

                if (
                    not external
                    and not projection
                    and self._hawk_platt[:2] != (1.0, 0.0)
                ):
                    frame_map = scale_scores(frame_map, self._hawk_platt)
                    if coverage is not None:
                        frame_map[~coverage] = 0

                if cache:
                    data = FrameData(frame_map, audio_seconds, coverage, available)

            cached_heuristics = False
            if cache:
                from hawkears.heuristics.canada.main import CanadaHeuristicsManager

                cached_heuristics = isinstance(
                    heuristics_manager, CanadaHeuristicsManager
                )
                added_low_band = False
                if cached_heuristics and len(frame_map):
                    added_low_band = heuristics_manager.populate_low_band(
                        data,
                        recording_path,
                        start_seconds,
                        (
                            predictor.audio
                            if cache_miss and predictor is not None
                            else None
                        ),
                        "hawkears" in self.model_families,
                    )
                # Persist calibrated evidence before applying any reporting policy.
                if cache_miss or added_low_band:
                    cache.save(recording, data)

            recording_stem = getattr(self, "_output_names", {}).get(
                recording_path, Path(recording_path).stem
            )
            if self.do_frames:
                path = Path(output_path) / f"{recording_stem}_frames.npz"
                path.parent.mkdir(parents=True, exist_ok=True)
                masks = {} if available is None else {"coverage": available}
                np.savez(
                    path,
                    scores=frame_map,
                    frame_coverage=coverage,
                    class_codes=np.asarray(
                        (
                            codes
                            if external or projection or not initialized
                            else predictor.class_codes
                        ),
                        dtype=str,
                    ),
                    frame_rate=labeler.cfg.train.sed_fps,
                    **masks,
                )
                if frames_only:
                    if progress is not None:
                        progress.advance(task_id, file_sizes.get(recording_path, 0))
                    self._recording_finished(
                        recording_path,
                        progress_callback,
                        audio_seconds,
                        cached=not cache_miss,
                    )
                    continue

            if heuristics_manager is not None and len(frame_map):
                try:
                    if cached_heuristics:
                        frame_map = heuristics_manager.process_cached(
                            recording_path, data, start_seconds
                        )
                    else:
                        frame_map = heuristics_manager.adjusted_scores(
                            recording_path, frame_map, start_seconds, available
                        )
                finally:
                    if predictor is not None:
                        predictor.audio.set_config(self.cfg, resample=False)

            if available is not None:
                # Keep missing evidence below even a zero detection threshold.
                frame_map[~available] = -1
            if top:
                _show_top_scores(labeler, frame_map)

            # update scores before output
            rarities_frame_map = self._update_frame_map(frame_map, recording_path)
            if song_filter is not None:
                song_filter.apply(
                    recording_path,
                    frame_map,
                    rarities_frame_map,
                    recording=recording,
                    **decode_options,
                )

            if self.do_audacity:
                file_path = str(Path(output_path) / f"{recording_stem}_scores.txt")
                Path(file_path).parent.mkdir(parents=True, exist_ok=True)
                self._save_audacity_labels(
                    labeler,
                    frame_map,
                    file_path,
                    offset=offset,
                    recording_duration=recording_duration,
                )

                if rarities_frame_map is not None:
                    rarities_dir = str(Path(output_path) / "rarities")
                    os.makedirs(rarities_dir, exist_ok=True)

                    file_path = str(Path(rarities_dir) / f"{recording_stem}_scores.txt")
                    Path(file_path).parent.mkdir(parents=True, exist_ok=True)
                    self._save_audacity_labels(
                        labeler,
                        rarities_frame_map,
                        file_path,
                        False,
                        offset=offset,
                        recording_duration=recording_duration,
                    )

            dataframe = None
            if (
                self.do_csv
                or self.do_raven
                or self.return_results
                or self.recording_callback is not None
            ):
                dataframe = labeler.get_dataframe(
                    None,
                    frame_map,
                    None,
                    recording_stem,
                    recording_duration=recording_duration,
                )
                dataframe = self._filter_output_dataframe(dataframe, offset)
                dataframe = self._split_long_dataframe_labels(dataframe)
                dataframe = self._filter_short_dataframe_labels(dataframe)

            if self.recording_callback is not None:
                self.recording_callback(
                    AnalysisRecordingResult(
                        Path(recording_path),
                        self._dataframe_detections(Path(recording_path), dataframe),
                    )
                )

            if self.do_csv:
                rarities_df = (
                    labeler.get_dataframe(
                        None,
                        rarities_frame_map,
                        None,
                        recording_stem,
                        recording_duration=recording_duration,
                    )
                    if rarities_frame_map is not None
                    else None
                )
                if rarities_df is not None:
                    rarities_df = self._filter_output_dataframe(rarities_df, offset)
                    rarities_df = self._split_long_dataframe_labels(rarities_df)
                    rarities_df = self._filter_short_dataframe_labels(rarities_df)
                with self._dataframes_lock:
                    self.dataframes.append(dataframe)
                    if rarities_df is not None:
                        self.rarities_dataframes.append(rarities_df)

            if self.return_results:
                with self._dataframes_lock:
                    self.result_dataframes.append((Path(recording_path), dataframe))

            if self.do_raven:
                file_path = str(
                    Path(output_path) / f"{recording_stem}.HawkEars.selection.table.txt"
                )
                Path(file_path).parent.mkdir(parents=True, exist_ok=True)
                self._save_raven_table(dataframe, file_path, Path(recording_path))

            if progress is not None:
                progress.advance(task_id, file_sizes.get(recording_path, 0))
            self._recording_finished(
                recording_path, progress_callback, audio_seconds, cached=not cache_miss
            )

        if thread_num == 1:
            if (
                initialized
                and not external
                and not projection
                and (frames_only or self._window_platt is None)
            ):
                predictor.save_manifest(output_path)
            else:
                self._save_external_manifest(
                    output_path, predictor, mappings, frames_only=frames_only
                )

    def _save_external_manifest(
        self, output_path, predictor, mappings, *, frames_only=False
    ):
        from britekit.core.util import cfg_to_pure

        metadata = {
            "model_mode": self.model_mode,
            **ensemble_metadata(
                self.model_families,
                [entry.model_code for entry in self.class_mgr.all_classes()],
                self._weight_overrides,
            ),
        }
        if self._window_platt is not None and not frames_only:
            metadata["window_platt"] = dict(
                zip(("slope", "intercept", "epsilon"), self._window_platt)
            )
        if self.global_catalog:
            metadata["scope"] = "global"
            metadata["classes"] = [
                {"name": entry.name, "code": entry.model_code}
                for entry in self.class_mgr.all_classes()
            ]
            if "hawkears" in self.model_families:
                metadata["hawkears_mapping_version"] = self.global_catalog.hawkears[
                    "mapping_version"
                ]
        for family, mapping in mappings.items():
            metadata[family] = {
                "checkpoint": getattr(self.cfg.hawkears, f"{family}_checkpoint"),
                "decoder": "britekit",
                "region": mapping["region"],
                "mapping_version": mapping["mapping_version"],
                "source": mapping[family],
                "platt": dict(
                    zip(("slope", "intercept", "epsilon"), self._external_platt[family])
                ),
            }
        if predictor is None and "hawkears" in self.model_families and self.frame_cache:
            metadata["hawkears_checkpoints"] = self.frame_cache.config.checkpoints[
                "hawkears"
            ]
            metadata["audio"] = cfg_to_pure(self.cfg.audio)
        if "hawkears" in self.model_families:
            metadata["hawkears_preprocessing"] = main_model_options(self.cfg)
            metadata["hawkears_platt"] = dict(
                zip(("slope", "intercept", "epsilon"), self._hawk_platt)
            )
        if "birdnet" in mappings:
            metadata["birdnet"].update(
                segment_seconds=3.0,
                overlap_seconds=self.cfg.hawkears.birdnet_overlap_seconds,
                overlap_pooling=BIRDNET_OVERLAP_POOLING,
            )
        if predictor is not None:
            predictor.save_manifest(output_path, metadata=metadata)
        else:
            import yaml

            metadata["classes"] = [
                {"name": entry.name, "code": entry.model_code}
                for entry in self.class_mgr.all_classes()
            ]
            metadata["inference"] = cfg_to_pure(self.cfg.infer)
            manifest = Path(output_path) / "manifest.yaml"
            manifest.write_text(
                yaml.safe_dump(metadata, sort_keys=False), encoding="utf-8"
            )

    def _recording_finished(
        self, recording_path, progress_callback, audio_seconds=0.0, *, cached=False
    ) -> None:
        with self._progress_lock:
            self.audio_seconds += audio_seconds
            self.inference_finished_at = perf_counter()
            self._completed_recordings += 1
            if progress_callback is None:
                return
            progress_callback(
                AnalysisProgress(
                    completed=self._completed_recordings,
                    total=self._total_recordings,
                    recording_path=Path(recording_path),
                    cached=cached,
                )
            )

    @staticmethod
    def _dataframe_detections(
        recording_path: Path, dataframe: pd.DataFrame
    ) -> tuple[InferenceDetection, ...]:
        return tuple(
            InferenceDetection(
                recording_path=recording_path,
                species=str(row["name"]),
                start_time=float(row["start_time"]),
                end_time=float(row["end_time"]),
                score=float(row["score"]),
            )
            for row in dataframe.to_dict("records")
        )

    def _update_frame_map(self, frame_map, recording_path):
        """Apply selection and occurrence once, after acoustic processing.

        A rarity keeps the original species and its pre-location scores.
        Missing geographic coverage cannot exclude a species.
        """
        import numpy as np

        num_classes = frame_map.shape[1]  # num_frames = frame_map.shape[0]
        # A zero cannot represent an excluded score when the configured cutoff is
        # also zero: Predictor treats scores equal to the cutoff as detections.
        # Model confidence scores are non-negative, so use a negative sentinel in
        # that case while retaining the usual zeroed frame map at other cutoffs.
        filtered_score = -1.0 if self.cfg.infer.min_score <= 0 else 0.0
        save_rarities = self.cfg.hawkears.save_rarities
        min_occurrence = (
            self.cfg.hawkears.min_occurrence if self.check_occurrence else None
        )
        if self.check_occurrence and save_rarities:
            # scores for low-occurrence classes
            rarities_frame_map = np.full_like(frame_map, filtered_score)
        else:
            rarities_frame_map = None

        for class_index in range(num_classes):
            info = self.class_mgr.class_info_by_index(class_index)
            if not info.include:
                frame_map[:, class_index] = filtered_score
            elif (
                self.check_occurrence
                and info.model_name in self.occur_mgr.class_name_set
            ):
                occurrence = self.occur_mgr.get_value(recording_path, info.model_name)
                if min_occurrence is not None and occurrence < min_occurrence:
                    if logger.isEnabledFor(logging.DEBUG) and np.any(
                        frame_map[:, class_index] >= self.cfg.infer.min_score
                    ):
                        logger.debug(
                            "%s occurrence %s %.6f below %.6f, save_rarities=%s",
                            recording_path,
                            info.model_code,
                            occurrence,
                            min_occurrence,
                            save_rarities,
                        )
                    if save_rarities:
                        rarities_frame_map[:, class_index] = frame_map[:, class_index]

                    frame_map[:, class_index] = filtered_score

        return rarities_frame_map

    def _save_audacity_labels(
        self,
        predictor: Predictor,
        frame_map,
        file_path: str,
        write_empty_file: bool = True,
        *,
        offset: float = 0.0,
        recording_duration: float | None = None,
    ) -> None:
        """
        Convert frame-level scores to Audacity labels and write to file_path.
        Skips writing if write_empty_file is False and there are no detections.
        """
        try:
            labels = self._split_long_labels(
                predictor.get_frame_labels(
                    frame_map, recording_duration=recording_duration
                )
            )
            labels = self._filter_short_labels(labels)
            keep_all_scores = self.cfg.infer.min_score > 0
            labels = {
                self.class_mgr.effective_label(name): [
                    label
                    for label in class_labels
                    if keep_all_scores or label.score > 0
                ]
                for name, class_labels in labels.items()
                if self._is_included_output_label(name)
            }

            # Check if there is any output
            if not write_empty_file:
                has_output = False
                for name in sorted(labels):
                    if labels[name]:
                        has_output = True
                        break
                if not has_output:
                    return

            with open(file_path, "w") as out_file:
                for name in sorted(labels):
                    for label in labels[name]:
                        end_time = label.end_time + offset
                        end = f"{end_time:.2f}"
                        if float(end) != end_time:
                            end = str(end_time)
                        text = f"{label.start_time + offset:.2f}\t{end}\t{name};{label.score:.3f}\n"
                        out_file.write(text)
        except (IOError, OSError) as e:
            raise Exception(f"Failed to write Audacity labels to {file_path}: {str(e)}")

    def _filter_output_dataframe(self, dataframe, offset=0.0):
        """Remove labels excluded from output, including zero-threshold padding."""
        if dataframe.empty:
            return dataframe
        included = dataframe["name"].map(self._is_included_output_label)
        if self.cfg.infer.min_score <= 0:
            included &= dataframe["score"] > 0
        filtered = dataframe.loc[included].copy()
        if offset:
            filtered[["start_time", "end_time"]] += offset
        filtered["name"] = filtered["name"].map(self.class_mgr.effective_label)
        return filtered.reset_index(drop=True)

    def _is_included_output_label(self, label: str) -> bool:
        info = self.class_mgr.class_info_by_label_field(label)
        return info is not None and info.include

    def _split_long_labels(self, labels):
        """Split oversized variable labels while retaining their full coverage."""
        maximum = self.cfg.hawkears.max_label_length
        if self.cfg.infer.segment_len is not None or maximum is None:
            return labels
        merge_threshold = self.cfg.hawkears.max_label_length_merge_threshold
        split = {}
        for name, class_labels in labels.items():
            split[name] = []
            for label in class_labels:
                for start, end in self._split_label_range(
                    label.start_time,
                    label.end_time,
                    maximum=maximum,
                    merge_threshold=merge_threshold,
                ):
                    split[name].append(type(label)(label.score, start, end))
        return split

    def _filter_short_labels(self, labels):
        """Omit variable labels shorter than the configured minimum."""
        minimum = self.cfg.hawkears.min_label_length
        if self.cfg.infer.segment_len is not None or minimum is None:
            return labels
        tolerance = 1e-9
        return {
            name: [
                label
                for label in class_labels
                if label.end_time - label.start_time >= minimum - tolerance
            ]
            for name, class_labels in labels.items()
        }

    def _split_label_range(
        self,
        start: float,
        end: float,
        *,
        maximum: float | None = None,
        merge_threshold: float | None = None,
    ) -> list[tuple[float, float]]:
        """Split one range, absorbing a configured short trailing remainder."""
        if maximum is None:
            maximum = self.cfg.hawkears.max_label_length
        if maximum is None or end - start <= maximum:
            return [(start, end)]
        duration = end - start
        full_count = int(duration // maximum)
        remainder = duration - full_count * maximum
        if merge_threshold is None:
            merge_threshold = self.cfg.hawkears.max_label_length_merge_threshold
        if 0 < remainder <= merge_threshold and full_count > 0:
            piece_length = duration / full_count
            return [
                (
                    start + index * piece_length,
                    (
                        end
                        if index == full_count - 1
                        else start + (index + 1) * piece_length
                    ),
                )
                for index in range(full_count)
            ]
        ranges = [
            (start + index * maximum, start + (index + 1) * maximum)
            for index in range(full_count)
        ]
        if remainder > 0:
            ranges.append((start + full_count * maximum, end))
        return ranges

    def _split_long_dataframe_labels(self, dataframe):
        """Apply the variable-label limit to a predictor dataframe."""
        maximum = self.cfg.hawkears.max_label_length
        if self.cfg.infer.segment_len is not None or maximum is None or dataframe.empty:
            return dataframe
        merge_threshold = self.cfg.hawkears.max_label_length_merge_threshold
        rows = []
        for _, row in dataframe.iterrows():
            for start, end in self._split_label_range(
                float(row["start_time"]),
                float(row["end_time"]),
                maximum=maximum,
                merge_threshold=merge_threshold,
            ):
                piece = row.copy()
                piece["start_time"] = start
                piece["end_time"] = end
                rows.append(piece)
        import pandas as pd

        return pd.DataFrame(rows, columns=dataframe.columns).reset_index(drop=True)

    def _filter_short_dataframe_labels(self, dataframe):
        """Apply the variable-label minimum to a predictor dataframe."""
        minimum = self.cfg.hawkears.min_label_length
        if self.cfg.infer.segment_len is not None or minimum is None or dataframe.empty:
            return dataframe
        durations = dataframe["end_time"] - dataframe["start_time"]
        return dataframe.loc[durations >= minimum - 1e-9].reset_index(drop=True)

    def _save_raven_table(
        self, dataframe, file_path: str, recording_path: Path
    ) -> None:
        """
        Save detection results in Raven selection table format (tab-delimited).

        Args:
        - dataframe: Pandas DataFrame with columns ['recording', 'name', 'start_time', 'end_time', 'score'].
        - file_path (str): Output path for the Raven selection table.
        - recording_path (Path): Path of the source audio file.
        """

        def species_metadata(
            label: str,
        ) -> tuple[str, str | None, str | None, str | None]:
            info = self.class_mgr.class_info_by_label_field(label)
            if info is None:
                return label, None, None, None
            return info.name, info.alt_name, info.code, info.alt_code

        write_raven_selection_table(
            dataframe,
            Path(file_path),
            recording_path,
            low_frequency=self.cfg.audio.min_freq,
            high_frequency=self.cfg.audio.max_freq,
            species_metadata=species_metadata,
        )

    def _get_recording_paths(self, input_path, recurse):
        return find_recording_paths(input_path, recurse)

    def run(
        self,
        input_path: str,
        output_path: str,
        rtypes: list[str] = ["audacity"],
        date: Optional[str] = None,
        start_seconds: float = 0,
        recurse: bool = False,
        top: bool = False,
        quiet: bool = False,
        *,
        return_results: bool = False,
        progress_callback: Optional[Callable[[AnalysisProgress], None]] = None,
        recording_callback: Optional[Callable[[AnalysisRecordingResult], None]] = None,
        cancellation_callback: Optional[Callable[[], bool]] = None,
        recording_paths_override: Optional[Sequence[Path]] = None,
        occurrence_metadata: Optional[Mapping[str, Mapping[str, object]]] = None,
        skip_unreadable: bool = False,
        pause_callback: Optional[Callable[[], bool]] = None,
        cache: bool = False,
        songs_only_root: Path | None = None,
    ) -> AnalysisResult | None:
        """
        Run inference.

        Args:
        - input_path (str): Recording or directory containing recordings.
        - output_path (str): Output directory.
        - rtypes (list[str]): List of output formats. Valid values are "audacity", "csv",
          "raven", and "frames". Label formats may be abbreviated to their first three letters.
        - date (str): If specified, recording date or "file" to get dates from filenames.
        - start_seconds (float): Where to start processing each recording, in seconds.
        - recurse (bool): If specified, process sub-directories of the input directory.
        - top (bool): Analyze one window of the first recording and report up to 10 peak scores.
        - return_results (bool): Return detections directly instead of relying on output files.
        - progress_callback: Called initially and whenever a recording finishes.
        - recording_callback: Called with detections after each recording completes.
        - cancellation_callback: Checked before starting each recording. Returning true
          stops scheduling further work after active recordings finish.
        - pause_callback: While it returns true, wait before starting the next recording.
        - recording_paths_override: Explicit recordings to process instead of
          discovering them from input_path.
        - occurrence_metadata: Immutable location and date values keyed by recording
          path. When supplied, these values take precedence over a configured file list.
        - skip_unreadable: Log and skip recordings that fail to decode.
        - songs_only_root: Application data root for optional Canadian song filtering.
        - cache: Reuse unfiltered frame scores in the recording directory, except for top previews.

        If recording stems collide, output files follow the input directory layout
        and retain audio extensions (e.g. site/bird.wav_scores.txt). CSV recording
        values then contain relative paths including extensions. Otherwise output
        retains the historical flat stem-based names.
        """

        if songs_only_root is not None and (self.global_catalog is not None or top):
            raise ValueError("Songs-only filtering requires Canadian label output.")
        self.recording_date = date
        self.songs_only_root = songs_only_root
        self.quiet = quiet
        self.return_results = return_results
        self.recording_callback = recording_callback
        recording_paths = (
            [str(Path(path)) for path in recording_paths_override]
            if recording_paths_override is not None
            else self._get_recording_paths(input_path, recurse)
        )

        cfg = self.cfg.hawkears
        input_root = Path(input_path)
        if input_root.is_file():
            input_root = input_root.parent
        self.cache_hits = self.cache_misses = 0
        self.frame_cache = None
        self.song_cache = None
        if cache and not top:
            try:
                self.frame_cache = create_cache(self, input_root, start_seconds)
                if songs_only_root is not None:
                    from hawkears.core.inference_cache import create_song_cache

                    self.song_cache = create_song_cache(
                        self.frame_cache, songs_only_root, self.cfg
                    )
            except (OSError, ValueError, TypeError) as exc:
                logger.warning("Frame cache unavailable: %s", exc)
        self.check_occurrence = False
        self.occur_mgr: Optional[OccurrenceManager] = None

        self.do_csv = False
        self.do_audacity = False
        self.do_raven = False
        self.do_frames = "frames" in rtypes
        if top and self.do_frames:
            raise ValueError("--top cannot be combined with frame output.")
        for val in rtypes:
            if val.startswith("aud"):
                self.do_audacity = True
            elif val.startswith("csv"):
                self.do_csv = True
            elif val.startswith("rav"):
                self.do_raven = True

        if occurrence_metadata is not None:
            self.check_occurrence = True
            self.occur_mgr = OccurrenceManager(
                self.cfg,
                self.class_mgr,
                recording_paths,
                recording_metadata=occurrence_metadata,
            )
            recording_paths = [
                path for path in recording_paths if self.occur_mgr.has_recording(path)
            ]
        elif cfg.filelist is not None:
            self.check_occurrence = True
            self.occur_mgr = OccurrenceManager(
                self.cfg,
                self.class_mgr,
                recording_paths,
                recording_root=input_root,
            )
            assert self.occur_mgr.file_info is not None

            # filter recordings to the ones in the filelist
            temp_paths = []
            for recording_path in recording_paths:
                if self.occur_mgr.has_recording(recording_path):
                    temp_paths.append(recording_path)

            recording_paths = temp_paths
        elif cfg.region is not None or (
            cfg.latitude is not None and cfg.longitude is not None
        ):
            self.check_occurrence = True
            self.occur_mgr = OccurrenceManager(
                self.cfg, self.class_mgr, recording_paths, date
            )

        if top:
            recording_paths = recording_paths[:1]
        self._output_names = output_recording_names(recording_paths, input_root)
        self.dataframes = []
        self.rarities_dataframes = []
        self.result_dataframes = []
        self.inference_started_at = None
        self.inference_finished_at = None
        self.audio_seconds = 0.0
        self._completed_recordings = 0
        self._total_recordings = len(recording_paths)
        if progress_callback is not None:
            progress_callback(AnalysisProgress(0, self._total_recordings))
        num_threads = min(self.cfg.infer.num_threads, len(recording_paths))

        if (
            not top
            and not self.quiet
            and not logging.getLogger().isEnabledFor(logging.DEBUG)
        ):
            from hawkears.core.analysis_progress import AnalysisDisplay

            from rich.progress import (
                BarColumn,
                TextColumn,
                TimeElapsedColumn,
                TimeRemainingColumn,
            )

            file_sizes = {path: os.path.getsize(path) for path in recording_paths}
            total_size = sum(file_sizes.values())
            progress = AnalysisDisplay(
                TextColumn("[progress.description]{task.description}"),
                BarColumn(),
                TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
                TimeElapsedColumn(),
                TimeRemainingColumn(),
            )
            task_id = progress.add_task(
                f"Analyzing {len(recording_paths)} recording(s)...", total=total_size
            )
        else:
            file_sizes = {}
            progress = None
            task_id = None

        stop_workers = threading.Event()

        def stop_before_recording() -> bool:
            while not stop_workers.is_set():
                if cancellation_callback is not None and cancellation_callback():
                    return True
                if pause_callback is None or not pause_callback():
                    return False
                stop_workers.wait(0.25)
            return True

        boundary_callback = (
            cancellation_callback if pause_callback is None else stop_before_recording
        )
        futures = []
        with progress.displaying() if progress is not None else nullcontext():
            if num_threads == 1:
                self._process_recordings(
                    recording_paths,
                    output_path,
                    start_seconds,
                    1,
                    top,
                    progress,
                    task_id,
                    file_sizes,
                    progress_callback,
                    boundary_callback,
                    skip_unreadable=skip_unreadable,
                )
            elif num_threads > 1:
                recordings_per_thread = self._split_list(recording_paths, num_threads)
                # All devices share the same start boundary. Model cloning
                # remains CUDA-only inside Predictor._load_models.
                worker_models = WorkerModelCache(num_threads, self._start_inference)
                with ThreadPoolExecutor(max_workers=num_threads) as executor:
                    try:
                        futures = [
                            executor.submit(
                                self._process_recordings,
                                recordings_per_thread[i],
                                output_path,
                                start_seconds,
                                i + 1,
                                top,
                                progress,
                                task_id,
                                file_sizes,
                                progress_callback,
                                boundary_callback,
                                skip_unreadable=skip_unreadable,
                                worker_models=worker_models,
                            )
                            for i in range(num_threads)
                        ]
                        if pause_callback is not None:
                            # Release workers waiting for cooling if a peer fails.
                            wait(futures, return_when=FIRST_EXCEPTION)
                            stop_workers.set()
                        elif cancellation_callback is not None:
                            # A blocking executor join can defer Python's SIGINT
                            # handler until all recordings finish. Give the main
                            # thread a chance to handle Ctrl+C between waits.
                            pending = set(futures)
                            while pending:
                                _, pending = wait(pending, timeout=0.1)
                    except BaseException as error:
                        stop_workers.set()
                        worker_models.abort(error)
                        raise

        for future in futures:
            future.result()

        if self.do_csv and self.dataframes is not None and len(self.dataframes) > 0:
            # create combined dataframe from all threads
            df = pl.concat(
                [pl.from_pandas(d) for d in self.dataframes], how="vertical_relaxed"
            )
            df = df.sort(["recording", "name", "start_time"])
            file_path = os.path.join(output_path, "scores.csv")
            # Keep the decoded end time even when it lies between milliseconds.
            df.with_columns(pl.col("end_time").cast(pl.String)).write_csv(
                file_path, float_precision=3
            )

        if len(self.rarities_dataframes) > 0:
            file_path = os.path.join(output_path, "rarities.csv")
            df = pl.concat(
                [pl.from_pandas(d) for d in self.rarities_dataframes],
                how="vertical_relaxed",
            )
            df = df.sort(["recording", "name", "start_time"])
            df.with_columns(pl.col("end_time").cast(pl.String)).write_csv(
                file_path, float_precision=3
            )

        if not return_results:
            return None

        detections = []
        for recording_path, dataframe in self.result_dataframes:
            for row in dataframe.to_dict("records"):
                detections.append(
                    InferenceDetection(
                        recording_path=recording_path,
                        species=str(row["name"]),
                        start_time=float(row["start_time"]),
                        end_time=float(row["end_time"]),
                        score=float(row["score"]),
                    )
                )
        detections.sort(
            key=lambda detection: (
                str(detection.recording_path),
                detection.species,
                detection.start_time,
            )
        )
        return AnalysisResult(tuple(detections), len(recording_paths))
