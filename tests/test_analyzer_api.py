from contextlib import nullcontext
from pathlib import Path
from collections import namedtuple
from types import MethodType, SimpleNamespace
import _thread
import signal
import threading

import pandas as pd
import numpy as np
import pytest
from britekit.core.exceptions import InferenceError

from hawkears.core.analysis_result import (
    AnalysisProgress,
    AnalysisRecordingResult,
)
from hawkears.core.analyzer import Analyzer


@pytest.mark.parametrize("skip_unreadable", [False, True])
def test_audio_load_failure_does_not_report_recording_as_completed(
    tmp_path: Path, monkeypatch, skip_unreadable
):
    recording = tmp_path / "corrupt.wav"
    recording.write_bytes(b"not audio")
    audio = SimpleNamespace(
        load_error="Could not decode audio",
        seconds=lambda: 0.0,
    )
    predictor = SimpleNamespace(
        audio=audio,
        get_overlapping_scores=lambda path, start_times: None,
        save_manifest=lambda output_path: None,
    )
    monkeypatch.setattr(
        "hawkears.core.analyzer.Predictor", lambda *args, **kwargs: predictor
    )
    analyzer = Analyzer.__new__(Analyzer)
    analyzer.cfg = SimpleNamespace(
        misc=SimpleNamespace(ckpt_folder=tmp_path),
        audio=SimpleNamespace(spec_duration=3.0, top_db=60, choose_channel=True),
        infer=SimpleNamespace(max_models=1),
    )
    analyzer.quiet = True
    analyzer.recording_callback = lambda result: pytest.fail(
        "A failed recording must not be reported as completed"
    )
    analyzer._load_heuristics_manager = lambda audio: None
    analyzer._progress_lock = threading.Lock()
    analyzer._completed_recordings = 0
    analyzer._total_recordings = 1
    progress: list[AnalysisProgress] = []

    expected = (
        nullcontext()
        if skip_unreadable
        else pytest.raises(InferenceError, match="Could not decode audio")
    )
    with expected:
        analyzer._process_recordings(
            [str(recording)],
            str(tmp_path),
            0,
            1,
            progress_callback=progress.append,
            skip_unreadable=skip_unreadable,
        )

    assert progress == []


def test_valid_recording_without_predictions_reports_empty_completion(
    tmp_path: Path, monkeypatch
):
    recording = tmp_path / "short.wav"
    recording.touch()
    predictor = SimpleNamespace(
        audio=SimpleNamespace(load_error=None, seconds=lambda: 0.1),
        get_overlapping_scores=lambda path, start_times: None,
        save_manifest=lambda output_path: None,
    )
    monkeypatch.setattr(
        "hawkears.core.analyzer.Predictor", lambda *args, **kwargs: predictor
    )
    analyzer = Analyzer.__new__(Analyzer)
    analyzer.cfg = SimpleNamespace(
        misc=SimpleNamespace(ckpt_folder=tmp_path),
        audio=SimpleNamespace(spec_duration=3.0, top_db=60, choose_channel=True),
        infer=SimpleNamespace(max_models=1),
    )
    analyzer.quiet = True
    completed: list[AnalysisRecordingResult] = []
    analyzer.recording_callback = completed.append
    analyzer._load_heuristics_manager = lambda audio: None
    analyzer._progress_lock = threading.Lock()
    analyzer._completed_recordings = 0
    analyzer._total_recordings = 1
    progress: list[AnalysisProgress] = []

    analyzer._process_recordings(
        [str(recording)],
        str(tmp_path),
        0,
        1,
        progress_callback=progress.append,
    )

    assert completed == [AnalysisRecordingResult(recording, ())]
    assert progress == [AnalysisProgress(1, 1, recording)]


def test_analyzer_resolves_relative_filelist_paths_for_cli_and_api(
    tmp_path: Path, monkeypatch
):
    root = tmp_path / "recordings"
    recordings = [
        root / "site-a" / "recording.wav",
        root / "site-b" / "recording.wav",
    ]
    for recording in recordings:
        recording.parent.mkdir(parents=True, exist_ok=True)
        recording.touch()
    filelist = tmp_path / "filelist.csv"
    filelist.write_text(
        "filename,region,recording_date\n"
        "site-a/recording.wav,CA-ON-OT,2026-05-18\n"
        "site-b/recording.wav,CA-QC-MR,2026-05-19\n",
        encoding="utf-8",
    )

    class Provider:
        class_names: set[str] = set()

        def __init__(self, path):
            pass

    monkeypatch.setattr(
        "hawkears.core.occurrence_manager.OccurrencePickleProvider", Provider
    )
    analyzer = Analyzer.__new__(Analyzer)
    analyzer.cfg = SimpleNamespace(
        hawkears=SimpleNamespace(
            filelist=str(filelist),
            occurrence_pickle="unused.pkl",
            region=None,
            latitude=None,
            longitude=None,
            date=None,
        ),
        infer=SimpleNamespace(num_threads=1),
    )
    analyzer.class_mgr = SimpleNamespace()
    captured_paths = []

    def process(
        self,
        recording_paths,
        output_path,
        start_seconds,
        thread_num,
        top,
        progress,
        task_id,
        file_sizes,
        progress_callback,
        cancellation_callback,
        *,
        skip_unreadable=False,
    ):
        captured_paths.extend(recording_paths)

    analyzer._process_recordings = MethodType(process, analyzer)

    analyzer.run(
        str(root),
        str(tmp_path / "output"),
        [],
        quiet=True,
        recording_paths_override=recordings,
    )

    assert captured_paths == [str(path) for path in recordings]
    assert analyzer.occur_mgr.file_info == {
        str(recordings[0].resolve()): ("CA-ON-OT", 18),
        str(recordings[1].resolve()): ("CA-QC-MR", 18),
    }


def test_excluded_classes_stay_below_a_zero_score_threshold():
    analyzer = Analyzer.__new__(Analyzer)
    analyzer.cfg = SimpleNamespace(
        hawkears=SimpleNamespace(save_rarities=False),
        infer=SimpleNamespace(min_score=0.0),
    )
    analyzer.check_occurrence = False
    analyzer.class_mgr = SimpleNamespace(
        class_info_by_index=lambda index: SimpleNamespace(include=index == 0)
    )
    frame_map = np.array([[0.8, 0.4], [0.7, 0.2]], dtype=np.float32)

    analyzer._update_frame_map(frame_map, "recording.wav")

    assert np.all(frame_map[:, 0] >= 0.0)
    assert np.all(frame_map[:, 1] < 0.0)


def test_output_filter_removes_excluded_classes_and_zero_padding():
    analyzer = Analyzer.__new__(Analyzer)
    analyzer.cfg = SimpleNamespace(infer=SimpleNamespace(min_score=0.0))
    classes = {
        "Common Nighthawk": SimpleNamespace(include=True),
        "Acadian Flycatcher": SimpleNamespace(include=False),
        "Canine": SimpleNamespace(include=False),
    }
    analyzer.class_mgr = SimpleNamespace(
        class_info_by_label_field=lambda label: classes.get(label),
        effective_label=lambda label: label,
    )
    dataframe = pd.DataFrame(
        [
            {"name": "Common Nighthawk", "score": 0.72},
            {"name": "Common Nighthawk", "score": 0.0},
            {"name": "Acadian Flycatcher", "score": 0.0},
            {"name": "Canine", "score": 0.4},
        ]
    )

    filtered = analyzer._filter_output_dataframe(dataframe)

    assert filtered.to_dict("records") == [{"name": "Common Nighthawk", "score": 0.72}]


def test_audacity_output_reads_min_score_once(tmp_path: Path):
    class InferConfig:
        reads = 0
        segment_len = None

        @property
        def min_score(self):
            self.reads += 1
            return 0.0

    infer = InferConfig()
    analyzer = Analyzer.__new__(Analyzer)
    analyzer.cfg = SimpleNamespace(
        hawkears=SimpleNamespace(min_label_length=None), infer=infer
    )
    analyzer.class_mgr = SimpleNamespace(
        effective_label=lambda label: label,
    )
    analyzer._split_long_labels = lambda labels: labels
    analyzer._is_included_output_label = lambda label: True
    labels = {
        "Common Nighthawk": [
            SimpleNamespace(start_time=0.0, end_time=3.0, score=0.0),
            SimpleNamespace(start_time=3.0, end_time=6.0, score=0.8),
        ]
    }
    predictor = SimpleNamespace(get_frame_labels=lambda frame_map, **kwargs: labels)
    output_path = tmp_path / "labels.txt"

    analyzer._save_audacity_labels(predictor, None, str(output_path))

    assert infer.reads == 1
    assert output_path.read_text() == "3.00\t6.00\tCommon Nighthawk;0.800\n"


def test_analysis_progress_reports_percentage():
    assert AnalysisProgress(1, 4).percent_complete == 25.0
    assert AnalysisProgress(0, 0).percent_complete == 100.0


def test_ctrl_c_reaches_main_thread_while_workers_are_busy(tmp_path):
    analyzer = Analyzer.__new__(Analyzer)
    analyzer.cfg = SimpleNamespace(
        hawkears=SimpleNamespace(filelist=None, region=None, latitude=None),
        infer=SimpleNamespace(num_threads=2),
    )
    cancelled = threading.Event()
    ready = threading.Barrier(2, timeout=5)

    def process(paths, output, start, thread_num, *args, **kwargs):
        ready.wait()
        if thread_num == 1:
            # Queue SIGINT for Python without waking the main thread's OS wait.
            # This simulates a native library thread receiving terminal Ctrl+C.
            if not cancelled.wait(0.2):
                _thread.interrupt_main()
        assert cancelled.wait(2), "SIGINT was deferred until worker shutdown"

    analyzer._process_recordings = process
    previous = signal.signal(signal.SIGINT, lambda *_: cancelled.set())
    try:
        analyzer.run(
            str(tmp_path),
            str(tmp_path),
            [],
            quiet=True,
            recording_paths_override=[tmp_path / "a.wav", tmp_path / "b.wav"],
            cancellation_callback=cancelled.is_set,
        )
    finally:
        signal.signal(signal.SIGINT, previous)


def test_analyzer_returns_structured_results_and_progress(tmp_path: Path):
    paths = [tmp_path / "second.wav", tmp_path / "first.wav"]
    analyzer = Analyzer.__new__(Analyzer)
    analyzer.cfg = SimpleNamespace(
        hawkears=SimpleNamespace(
            filelist=None,
            region=None,
            latitude=None,
            longitude=None,
            save_rarities=False,
        ),
        infer=SimpleNamespace(num_threads=2),
    )
    analyzer.dataframes = []
    analyzer.rarities_dataframes = []
    analyzer.result_dataframes = []
    analyzer._dataframes_lock = threading.Lock()
    analyzer._progress_lock = threading.Lock()
    analyzer._get_recording_paths = lambda input_path, recurse: paths

    def process(
        self,
        recording_paths,
        output_path,
        start_seconds,
        thread_num,
        top,
        progress,
        task_id,
        file_sizes,
        progress_callback,
        cancellation_callback,
        *,
        skip_unreadable=False,
        worker_models=None,
    ):
        for recording_path in recording_paths:
            if cancellation_callback is not None and cancellation_callback():
                break
            dataframe = pd.DataFrame(
                [
                    {
                        "recording": recording_path.stem,
                        "name": "Marsh Wren",
                        "start_time": 2.5,
                        "end_time": 5.5,
                        "score": 0.87,
                    }
                ]
            )
            with self._dataframes_lock:
                self.result_dataframes.append((recording_path, dataframe))
            if self.recording_callback is not None:
                self.recording_callback(
                    AnalysisRecordingResult(
                        recording_path,
                        self._dataframe_detections(recording_path, dataframe),
                    )
                )
            self._recording_finished(recording_path, progress_callback)

    analyzer._process_recordings = MethodType(process, analyzer)
    progress: list[AnalysisProgress] = []
    recording_results: list[AnalysisRecordingResult] = []

    result = analyzer.run(
        str(tmp_path),
        str(tmp_path),
        [],
        quiet=True,
        return_results=True,
        progress_callback=progress.append,
        recording_callback=recording_results.append,
    )

    assert result is not None
    assert result.recording_count == 2
    assert [item.recording_path.name for item in result.detections] == [
        "first.wav",
        "second.wav",
    ]
    assert result.detections[0].species == "Marsh Wren"
    assert result.detections[0].start_time == 2.5
    assert [item.percent_complete for item in progress] == [0.0, 50.0, 100.0]
    assert sorted(item.recording_path.name for item in recording_results) == [
        "first.wav",
        "second.wav",
    ]
    assert recording_results[0].detections[0].species == "Marsh Wren"


def test_variable_labels_are_split_without_losing_coverage():
    analyzer = Analyzer.__new__(Analyzer)
    analyzer.cfg = SimpleNamespace(
        hawkears=SimpleNamespace(
            max_label_length=3.0, max_label_length_merge_threshold=0.5
        ),
        infer=SimpleNamespace(segment_len=None),
    )
    dataframe = pd.DataFrame(
        [
            {
                "recording": "night",
                "name": "Eastern Whip-poor-will",
                "start_time": 1.0,
                "end_time": 10.5,
                "score": 0.9,
            }
        ]
    )

    split = analyzer._split_long_dataframe_labels(dataframe)

    assert list(zip(split.start_time, split.end_time)) == [
        (1.0, 1.0 + 9.5 / 3),
        (1.0 + 9.5 / 3, 1.0 + 19.0 / 3),
        (1.0 + 19.0 / 3, 10.5),
    ]
    assert set(split.score) == {0.9}


def test_variable_label_merge_threshold_can_be_overridden():
    analyzer = Analyzer.__new__(Analyzer)
    analyzer.cfg = SimpleNamespace(
        hawkears=SimpleNamespace(
            max_label_length=3.0, max_label_length_merge_threshold=0.25
        ),
        infer=SimpleNamespace(segment_len=None),
    )
    dataframe = pd.DataFrame([{"start_time": 1.0, "end_time": 10.5, "score": 0.9}])

    split = analyzer._split_long_dataframe_labels(dataframe)

    assert list(zip(split.start_time, split.end_time)) == [
        (1.0, 4.0),
        (4.0, 7.0),
        (7.0, 10.0),
        (10.0, 10.5),
    ]


def test_short_variable_labels_are_filtered_after_splitting():
    analyzer = Analyzer.__new__(Analyzer)
    analyzer.cfg = SimpleNamespace(
        hawkears=SimpleNamespace(min_label_length=0.5),
        infer=SimpleNamespace(segment_len=None),
    )
    dataframe = pd.DataFrame(
        [
            {"start_time": 0.0, "end_time": 0.25, "score": 0.8},
            {"start_time": 1.0, "end_time": 1.5 - 1e-12, "score": 0.9},
            {"start_time": 2.0, "end_time": 2.75, "score": 0.7},
        ]
    )

    filtered = analyzer._filter_short_dataframe_labels(dataframe)

    assert list(zip(filtered.start_time, filtered.end_time)) == [
        (1.0, 1.5 - 1e-12),
        (2.0, 2.75),
    ]


def test_short_audacity_labels_are_filtered():
    analyzer = Analyzer.__new__(Analyzer)
    analyzer.cfg = SimpleNamespace(
        hawkears=SimpleNamespace(min_label_length=0.5),
        infer=SimpleNamespace(segment_len=None),
    )
    Label = namedtuple("Label", "score start_time end_time")
    labels = {
        "Marsh Wren": [
            Label(0.8, 0.0, 0.25),
            Label(0.9, 1.0, 1.5),
        ]
    }

    filtered = analyzer._filter_short_labels(labels)

    assert filtered == {"Marsh Wren": [Label(0.9, 1.0, 1.5)]}


def test_minimum_label_length_does_not_filter_fixed_labels():
    analyzer = Analyzer.__new__(Analyzer)
    analyzer.cfg = SimpleNamespace(
        hawkears=SimpleNamespace(min_label_length=0.5),
        infer=SimpleNamespace(segment_len=0.25),
    )
    dataframe = pd.DataFrame([{"start_time": 0.0, "end_time": 0.25, "score": 0.8}])

    assert analyzer._filter_short_dataframe_labels(dataframe) is dataframe


@pytest.mark.parametrize(
    "scope, mode, label, expected",
    [
        ("global", "bn", None, "codes"),
        ("global", "bc", None, "codes"),
        ("global", "bc+bn", None, "codes"),
        ("global", "he", None, "codes"),
        ("global", "bn", "names", "names"),
        ("global", "bn", "alt_codes", "alt_codes"),
        ("global", "bn", "alt_names", "alt_names"),
        ("global", "bc", "alt_names", "alt_names"),
        ("global", "bc", "alt-names", "alt_names"),
        ("canada", "bn", None, "codes"),
    ],
)
def test_scope_label_defaults(tmp_path, scope, mode, label, expected):
    from unittest.mock import patch

    from hawkears.commands import _analyze

    (tmp_path / "data" / "ckpt").mkdir(parents=True)
    with patch("hawkears.core.analyzer.Analyzer") as analyzer:
        _analyze.analyze(
            input_path=str(tmp_path),
            data_root=tmp_path,
            scope=scope,
            model_mode=mode,
            label_field=label,
            quiet=True,
            raise_errors=True,
        )
        assert analyzer.call_args.args[0].infer.label_field == expected


@pytest.mark.parametrize("device, expected", [("cuda", 4), ("cpu", 2), ("mps", 2)])
def test_default_ensemble_size(tmp_path, monkeypatch, device, expected):
    monkeypatch.setattr("hawkears.core.config_loader.find_spec", lambda name: object())
    from unittest.mock import patch

    from hawkears.commands import _analyze

    monkeypatch.setattr(_analyze.util, "get_device", lambda: device)
    folder = tmp_path / "data" / "ckpt"
    folder.mkdir(parents=True)
    for i in range(5):
        (folder / f"{i}.ckpt").touch()
        (folder / f"{i}.onnx").touch()

    with patch("hawkears.core.analyzer.Analyzer") as analyzer:
        _analyze.analyze(
            input_path=str(tmp_path), data_root=tmp_path, quiet=True, raise_errors=True
        )
        infer = analyzer.call_args.args[0].infer
        assert infer.max_models == expected
        assert infer.coreml is (device == "mps")


@pytest.mark.parametrize("workers", [1, 2])
def test_timing_starts_after_workers_load_and_counts_each_recording_once(
    tmp_path, monkeypatch, workers
):
    from hawkears.core import analyzer as module
    from hawkears.core.config import HawkEarsBaseConfig

    loaded = []
    ticks = iter([10.0, 11.0, 12.5])
    monkeypatch.setattr(module, "perf_counter", lambda: next(ticks))
    monkeypatch.setattr(module.util, "get_device", lambda: "cpu")

    class FakePredictor:
        def __init__(self, *args, **kwargs):
            self.audio = SimpleNamespace(load_error=None, seconds=lambda: 600.0)
            self.class_codes = ["RUGR"]
            self.cfg = cfg
            loaded.append(self)

        def get_overlapping_scores(self, path, starts, **kwargs):
            assert len(loaded) == workers
            assert analyzer.inference_started_at == 10.0
            return np.zeros((4, 1)), np.ones(4, dtype=bool)

        def save_manifest(self, path):
            pass

    monkeypatch.setattr(module, "Predictor", FakePredictor)
    cfg = HawkEarsBaseConfig()
    cfg.infer.max_models = 1
    cfg.infer.num_threads = workers
    analyzer = Analyzer.__new__(Analyzer)
    analyzer.cfg = cfg
    analyzer._progress_lock = threading.Lock()
    analyzer.run(
        str(tmp_path),
        str(tmp_path),
        ["frames"],
        quiet=True,
        recording_paths_override=[tmp_path / "a.flac", tmp_path / "b.flac"],
        start_seconds=10,
    )
    assert analyzer.audio_seconds == 1180
    assert analyzer.inference_finished_at == 12.5
    assert analyzer._completed_recordings == 2
    analyzer.run(
        str(tmp_path), str(tmp_path), [], quiet=True, recording_paths_override=[]
    )
    assert analyzer.inference_started_at is None
    assert analyzer.inference_finished_at is None
    assert analyzer.audio_seconds == 0


def test_timing_log_uses_inference_wall_time(tmp_path, monkeypatch, caplog):
    from unittest.mock import patch
    from hawkears.commands import _analyze

    (tmp_path / "data" / "ckpt").mkdir(parents=True)
    ticks = iter([100.0, 135.75])
    monkeypatch.setattr(_analyze, "perf_counter", lambda: next(ticks))
    with (
        patch("hawkears.core.analyzer.Analyzer") as constructor,
        caplog.at_level("INFO"),
    ):
        analyzer = constructor.return_value
        analyzer.inference_started_at = 105.25
        analyzer.inference_finished_at = 135.25
        analyzer.audio_seconds = 60000
        _analyze.analyze(
            input_path=str(tmp_path),
            data_root=tmp_path,
            raise_errors=True,
            max_models=1,
        )
    assert "Initialization time = 5.25 seconds" in caplog.text
    assert "Inference time = 30.00 seconds" in caplog.text
    assert (
        "Processing speed = 2000.00x real time (60000.00 seconds of audio)"
        in caplog.text
    )
    assert "Elapsed time = 35.75 seconds" in caplog.text


def test_quiet_timing_callback_matches_cli_without_collecting_results(
    tmp_path, monkeypatch
):
    from unittest.mock import patch
    from hawkears.commands import _analyze
    from hawkears.core.analysis_result import AnalysisTiming

    (tmp_path / "data" / "ckpt").mkdir(parents=True)
    monkeypatch.setattr(_analyze, "perf_counter", lambda: 100.0)
    timings = []
    with patch("hawkears.core.analyzer.Analyzer") as constructor:
        analyzer = constructor.return_value
        analyzer.inference_started_at = 105.25
        analyzer.inference_finished_at = 135.25
        analyzer.audio_seconds = 60000
        _analyze.analyze(
            input_path=str(tmp_path),
            data_root=tmp_path,
            max_models=1,
            quiet=True,
            timing_callback=timings.append,
            raise_errors=True,
        )
    assert timings == [AnalysisTiming(5.25, 30, 60000)]
    assert timings[0].speed == 2000
    assert AnalysisTiming(1, 0, 10).speed is None


@pytest.mark.parametrize(
    "mode,enabled",
    [
        ("he", True),
        ("he+bn", True),
        ("combined", True),
        ("bc+he+bn", True),
        ("bn", False),
        ("bc", False),
        ("bc+bn", False),
    ],
)
def test_canada_model_mode_controls_heuristics_and_low_band(tmp_path, mode, enabled):
    from unittest.mock import patch

    from hawkears.commands import _analyze

    (tmp_path / "data" / "ckpt").mkdir(parents=True)
    with patch("hawkears.core.analyzer.Analyzer") as analyzer:
        _analyze.analyze(
            input_path=str(tmp_path),
            data_root=tmp_path,
            scope="canada",
            model_mode=mode,
            low_band=True,
            quiet=True,
            raise_errors=True,
        )
        settings = analyzer.call_args.args[0].hawkears
        assert (settings.heuristics_manager is not None) is enabled
        assert settings.low_band_classifier is enabled


def test_heuristics_loader_respects_scope_mode_and_explicit_null():
    from hawkears.core.config import HawkEarsBaseConfig

    worker = Analyzer.__new__(Analyzer)
    worker.cfg = HawkEarsBaseConfig()
    worker.cfg.hawkears.heuristics_manager = "unused.no_such_manager"
    worker.model_families = ("birdcode", "birdnet")
    assert worker._load_heuristics_manager(None) is None
    worker.model_families = ("hawkears", "birdnet")
    worker.global_catalog = object()
    assert worker._load_heuristics_manager(None) is None
    worker.global_catalog = None
    worker.cfg.hawkears.heuristics_manager = None
    assert worker._load_heuristics_manager(None) is None


def test_top_scores_use_only_available_peaks_in_first_window(caplog):
    from hawkears.core.analyzer import _show_top_scores

    labeler = SimpleNamespace(_get_names=lambda: ["A", "B", "C", "D"])
    scores = np.array([[0.4, 0.2, -1, 0], [0.1, 0.7, -1, 0]])
    with caplog.at_level("INFO"):
        _show_top_scores(labeler, scores)
        _show_top_scores(labeler, scores[:0])
    assert caplog.messages == ["B: 0.7000", "A: 0.4000", "D: 0.0000"]


@pytest.mark.parametrize(
    "mode", ["HE", "BN", "BC", "HE+BN", "HE+BC", "BN+BC", "HE+BN+BC"]
)
def test_top_preview_for_each_model_mode(tmp_path, monkeypatch, caplog, mode):
    from hawkears.core import analyzer as module
    from hawkears.core.config import HawkEarsBaseConfig

    cfg = HawkEarsBaseConfig()
    cfg.infer.max_models = 1
    cfg.infer.num_threads = 2
    cfg.infer.label_field = "codes"
    cfg.train.sed_fps = 4
    cfg.audio.spec_duration = 3
    worker = Analyzer.__new__(Analyzer)
    worker.cfg = cfg
    worker._progress_lock = threading.Lock()
    worker.model_families = module.parse_model_mode(mode)
    worker._weight_overrides = {}
    worker._birdnet_snapshot = worker._birdcode_mapping = None
    worker._external_platt = {family: (1, 0, 1e-7) for family in worker.model_families}
    entry = SimpleNamespace(
        name="Bird", code="A", model_code="A", alt_name=None, alt_code=None
    )
    worker.class_mgr = SimpleNamespace(cfg=cfg, all_classes=lambda: [entry])
    worker._load_heuristics_manager = lambda *args: None
    worker._update_frame_map = lambda *args: None
    worker._save_external_manifest = lambda *args, **kwargs: None
    monkeypatch.setattr(module.util, "get_device", lambda: "cpu")
    clip = (np.zeros((2, 24000), dtype=np.float32), 8000)
    reads = []

    def read_window(path, start, duration):
        reads.append((path, start, duration))
        return clip

    monkeypatch.setattr(module, "decode_window", read_window)

    def hawk_scores(path, starts, *, decoded_audio, return_coverage):
        assert starts == [0.0] and decoded_audio is clip and return_coverage
        return hawk, coverage

    coverage = np.ones(12, dtype=bool)
    hawk = np.full((12, 1), 0.2)
    predictor = SimpleNamespace(
        cfg=cfg,
        class_codes=["A"],
        _get_names=lambda: ["A"],
        audio=SimpleNamespace(load_error=None, seconds=lambda: 3),
        get_overlapping_scores=hawk_scores,
        save_manifest=lambda path: None,
    )
    monkeypatch.setattr(module, "Predictor", lambda *args, **kwargs: predictor)

    def backend(score):
        result = SimpleNamespace(
            scores=np.full((12, 1), score),
            frame_coverage=coverage,
            class_coverage=np.ones(1, dtype=bool),
        )

        def get_frame_map(
            path, *, decoded_audio, start_seconds, recording_duration_sec
        ):
            assert decoded_audio is clip and start_seconds == 0
            return result

        return SimpleNamespace(get_frame_map=get_frame_map), {}

    monkeypatch.setattr(module, "load_birdnet", lambda *args, **kwargs: backend(0.5))
    monkeypatch.setattr(module, "load_birdcode", lambda *args, **kwargs: backend(0.8))
    with caplog.at_level("INFO"):
        worker.run(
            str(tmp_path),
            str(tmp_path),
            [],
            top=True,
            start_seconds=3600.5,
            quiet=True,
            recording_paths_override=[tmp_path / "a.wav", tmp_path / "b.wav"],
        )
    assert reads == [(str(tmp_path / "a.wav"), 3600.5, 3)]
    assert worker.audio_seconds == 3
    values = {"HE": 0.2, "BN": 0.5, "BC": 0.8}
    expected = np.mean([values[key] for key in mode.split("+")])
    assert caplog.messages.count(f"A: {expected:.4f}") == 1
    assert worker._completed_recordings == 1
