#!/usr/bin/env python3

# File name starts with _ to keep it out of typeahead for API users.
# Defer some imports to improve --help performance.
import glob
from copy import deepcopy
import logging
import math
import os
from pathlib import Path
import signal
import threading
from time import perf_counter
from typing import Callable, Collection, Mapping, Optional, Sequence

import click

from britekit.core.exceptions import InferenceError
from britekit.core import util
from britekit.core.util import cli_help_from_doc

from hawkears.core.config import BN_OVERLAPS
from hawkears.core.config_loader import get_config
from hawkears.core.analysis_result import (
    AnalysisProgress,
    AnalysisRecordingResult,
    AnalysisResult,
    AnalysisTiming,
)

_BIRDCODE_STARTUP_LOGGERS = {"gcsfs", "avex.io", "avex.models.utils.registry"}


def _validate_bn_overlap(ctx, param, value):
    if value is not None and value not in BN_OVERLAPS:
        raise click.BadParameter("Choose 0, 0.5, 1.0 or 1.5 seconds.")
    return value


def _validate_model_mode(ctx, param, value):
    if value is not None:
        from hawkears.core.model_modes import parse_model_mode

        try:
            parse_model_mode(value)
        except ValueError as exc:
            raise click.BadParameter(str(exc), ctx=ctx, param=param) from exc
    return value


def _validate_label_length_limits(cfg) -> None:
    maximum = cfg.hawkears.max_label_length
    minimum = cfg.hawkears.min_label_length
    if maximum is not None and maximum <= 0:
        raise ValueError("max_label_length must be greater than zero.")
    if cfg.hawkears.max_label_length_merge_threshold < 0:
        raise ValueError("max_label_length_merge_threshold cannot be negative.")
    if minimum is not None and minimum <= 0:
        raise ValueError("min_label_length must be greater than zero.")
    if minimum is not None and not math.isclose(
        minimum * 4, round(minimum * 4), rel_tol=0.0, abs_tol=1e-9
    ):
        raise ValueError("min_label_length must be a multiple of 0.25 seconds.")
    if cfg.infer.segment_len is not None and maximum is not None:
        raise ValueError(
            "max_label_length can only be used with variable-length labels."
        )
    if cfg.infer.segment_len is not None and minimum is not None:
        raise ValueError(
            "min_label_length can only be used with variable-length labels."
        )
    if minimum is not None and maximum is not None and minimum > maximum:
        raise ValueError("min_label_length cannot exceed max_label_length.")


def analyze(
    cfg_path: Optional[str] = None,
    input_path: str = "",
    output_path: str = "",
    rtype: Optional[str] = "audacity",
    date: Optional[str] = None,
    region: Optional[str] = None,
    lat: Optional[float] = None,
    lon: Optional[float] = None,
    filelist: Optional[str] = None,
    include: Optional[str] = None,
    exclude: Optional[str] = None,
    start_seconds: float = 0,
    min_score: Optional[float] = None,
    num_threads: Optional[int] = None,
    segment_len: Optional[float] = None,
    max_models: Optional[int] = None,
    label_field: Optional[str] = None,
    recurse: bool = False,
    top: bool = False,
    low_band: Optional[bool] = None,
    quiet: bool = False,
    *,
    max_label_length: Optional[float] = None,
    min_label_length: Optional[float] = None,
    model_mode: Optional[str] = None,
    bn_overlap: Optional[float] = None,
    scope: str = "canada",
    return_results: bool = False,
    progress_callback: Optional[Callable[[AnalysisProgress], None]] = None,
    recording_callback: Optional[Callable[[AnalysisRecordingResult], None]] = None,
    cancellation_callback: Optional[Callable[[], bool]] = None,
    recording_paths: Optional[Sequence[Path]] = None,
    occurrence_metadata: Optional[Mapping[str, Mapping[str, object]]] = None,
    include_names: Optional[Collection[str]] = None,
    raise_errors: bool = False,
    data_root: Path | str | None = None,
    skip_unreadable: bool = False,
    timing_callback: Optional[Callable[[AnalysisTiming], None]] = None,
    pause_callback: Optional[Callable[[], bool]] = None,
    cache: bool = False,
    songs_only: bool = False,
) -> AnalysisResult | None:
    """
    Run inference on audio recordings to detect and classify sounds.

    This command processes audio files or directories and generates predictions
    using a trained model or ensemble. The output can be saved as Audacity labels,
    CSV files, or Raven selection tables.

    Args:
    - cfg_path (str, optional): Path to YAML configuration file defining model and inference settings.
    - input_path (str): Path to input audio file or directory containing audio files.
    - output_path (str): Path to output directory where results will be saved.
    - rtype (str, optional): Output format type. Use "audacity", "csv", "raven", or "frames", or combine
      with "+" (e.g., "audacity+csv"). Only first three characters needed. Default="audacity".
    - date (str, optional): Date as yyyymmdd, mmdd, or 'file'. Specifying 'file' extracts the date from the file name.
    - region (str, optional): eBird region code, e.g. 'CA-AB' for Alberta. Use as an alternative to latitude/longitude.
    - lat (float, optional): Latitude.
    - lon (float, optional): Longitude.
    - filelist (str, optional): Path to CSV file containing input file names or paths,
      latitudes and longitudes (or region codes), and recording dates. Paths may be
      absolute or relative to input_path. Basenames must be unique within the input.
      Use './filename' to select a file at the input root when its basename is ambiguous.
    - include (str, optional): Path to text file listing species to include. If specified,
      exclude all other species. Defaults to value in config file.
    - exclude (str, optional): Path to text file listing species to exclude.
      Defaults to value in config file.
    - start_seconds (float, optional): Where to start processing each recording, in seconds. Default=0.
    - min_score (float, optional): Confidence threshold. Predictions below this value are excluded.
    - num_threads (int, optional): Number of threads to use for processing.
    - segment_len (float, optional): Fixed segment length in seconds. If specified, labels are
      fixed-length. Otherwise they are variable-length. Supported Canadian four-second
      configurations calibrate pooled scores before applying min_score.
    - label_field (str, optional): Use "names" for common names or "alt_names" for scientific names.
      In global scope, "codes" (default) uses eBird codes when available and "alt_codes" uses BirdNET IDs.
      In Canada, "codes" uses species codes and "alt_codes" uses eBird codes where available,
      otherwise species codes.
    - recurse (bool, optional): If true, process sub-directories of the input directory.
    - top (bool, optional): If true, show the top scores for the first spectrogram, then stop.
    - low_band (bool, optional): If specified, override the default setting to enable or disable the low-band classifier.
    - quiet (bool): If true, suppress most console messages.
    - return_results (bool): If true, return structured detections directly.
    - max_label_length: Maximum length in seconds for variable-duration labels.
      Longer labels are split into consecutive labels.
    - min_label_length: Minimum length in seconds for variable-duration labels.
      Shorter labels, including pieces created by max_label_length, are omitted.
      Must be a multiple of 0.25 seconds.
    - timing_callback: Receive CLI timing statistics when recordings finish, even in quiet mode.
    - progress_callback: Optional callback receiving progress notifications.
    - recording_callback: Optional callback receiving detections as each recording
      completes. The callback finishes before completion progress is reported.
    - cancellation_callback: Optional callback checked between recordings. Return true
      to stop the analysis after recordings already in progress finish.
    - pause_callback: Optional callback that delays starting recordings while true.
    - recording_paths: Optional explicit recordings to process instead of discovering
      every supported recording beneath input_path.
    - occurrence_metadata: Optional immutable location and date values keyed by
      recording path. These take precedence over filelist when provided.
    - include_names: Optional authoritative collection of model class names to include,
      avoiding an include-list file and the configured default exclusion list.
    - songs_only: Filter supported Canadian species to song detections.
    - cache: Reuse pre-heuristic frame scores across runs on the same recordings.
    - raise_errors: Re-raise inference and validation errors for application callers.
    - data_root: Explicit HawkEars data directory. If omitted, legacy
      current-directory discovery is retained.
    - skip_unreadable: Log and skip recordings that fail to decode.
    - scope: Use the Canadian catalog or the full global BirdNET catalog.
    - bn_overlap: Override the BirdNET input overlap in seconds.
    - model_mode: Select HawkEars, BirdCODE, BirdNET, or a combination of model families.
    """

    # defer slow imports to improve --help performance
    from hawkears.core.analyzer import Analyzer
    from hawkears.core.model_modes import parse_model_mode

    try:
        # API calls must not leak overrides into later runs through the cached config.
        # Preserve the historical CLI contract: without an explicit application
        # data root, configuration and models are resolved from the shell's cwd.
        effective_data_root = Path.cwd() if data_root is None else data_root
        cfg = deepcopy(get_config(cfg_path, data_root=effective_data_root))
        if songs_only and scope != "canada":
            raise ValueError("--songs-only requires Canada scope.")
        if songs_only and top:
            raise ValueError("--songs-only cannot filter raw --top previews.")
        if model_mode is not None:
            cfg.hawkears.model_mode = model_mode
        if bn_overlap is not None:
            cfg.hawkears.birdnet_overlap_seconds = bn_overlap
        families = parse_model_mode(cfg.hawkears.model_mode)
        uses_hawkears = "hawkears" in families

        import importlib.util

        device = util.get_device()
        if device == "cpu":
            if not quiet and importlib.util.find_spec("openvino") is None:
                logging.info(
                    "*** Install OpenVINO for better performance with CPU-based inference ***"
                )

        # Check in case they forgot to run "hawkears init" after install
        if uses_hawkears and not os.path.exists(cfg.misc.ckpt_folder):
            message = (
                "Model checkpoint files not found. Run 'hawkears init' to "
                "initialize environment."
            )
            if raise_errors:
                raise InferenceError(message)
            logging.error(message)
            return None

        # Process parameters
        rtypes = rtype.split("+") if rtype else []
        for val in rtypes:
            if not (
                val.startswith("aud")
                or val.startswith("csv")
                or val.startswith("rav")
                or val == "frames"
            ):
                logging.error(f"Error. invalid rtype value: {val}")
                return None
        if top and ("frames" in rtypes or families != ("hawkears",)):
            raise ValueError(
                "--top requires HawkEars-only mode and a label output format."
            )

        valid_labels = {"codes", "names", "alt_codes", "alt_names"}
        label_map = {
            "code": "codes",
            "name": "names",
            "alt_code": "alt_codes",
            "alt_name": "alt_names",
            "alt-code": "alt_codes",
            "alt-name": "alt_names",
            "alt-codes": "alt_codes",
            "alt-names": "alt_names",
        }

        if label_field is not None:
            if label_field in label_map:
                label_field = label_map[label_field]
            if label_field in valid_labels:
                cfg.infer.label_field = label_field
            else:
                logging.error(f"Error. invalid label field: {label_field}")
                return None

        if output_path:
            os.makedirs(output_path, exist_ok=True)
        else:
            if os.path.isdir(input_path):
                output_path = input_path
            else:
                output_path = str(Path(input_path).parent)

        if region is not None:
            cfg.hawkears.region = region

        if lat is not None:
            cfg.hawkears.latitude = lat

        if lon is not None:
            cfg.hawkears.longitude = lon

        if filelist is not None:
            cfg.hawkears.filelist = filelist

        if include is not None:
            cfg.hawkears.include_list = include

        if exclude is not None:
            cfg.hawkears.exclude_list = exclude

        if min_score is not None:
            cfg.infer.min_score = min_score

        if num_threads is not None:
            cfg.infer.num_threads = num_threads

        if segment_len is not None:
            cfg.infer.segment_len = segment_len

        if max_label_length is not None:
            cfg.hawkears.max_label_length = max_label_length
        if min_label_length is not None:
            cfg.hawkears.min_label_length = min_label_length

        _validate_label_length_limits(cfg)

        if max_models is not None:
            cfg.infer.max_models = max_models

        if low_band is not None:
            cfg.hawkears.low_band_classifier = low_band

        if scope not in ("canada", "global"):
            raise ValueError("scope must be canada or global")
        if scope == "global":
            if any(
                x is not None
                for x in (
                    cfg.hawkears.region,
                    cfg.hawkears.latitude,
                    cfg.hawkears.longitude,
                    cfg.hawkears.filelist,
                    occurrence_metadata,
                )
            ):
                raise ValueError(
                    "Global scope has no regional occurrence data. Omit location and filelist options."
                )
            if low_band:
                raise ValueError("--low-band is only available for Canada")
        elif not uses_hawkears and low_band and not quiet:
            logging.info("Skipping --low-band because the mode excludes HawkEars.")
        if scope == "global" or not uses_hawkears:
            cfg.hawkears.low_band_classifier = False
            cfg.hawkears.heuristics_manager = None

        # Run inference
        if not uses_hawkears:
            available_models = 0
        elif device == "cpu" and importlib.util.find_spec("openvino") is not None:
            available_models = len(
                glob.glob(os.path.join(cfg.misc.ckpt_folder, "*.onnx"))
            )
        else:
            available_models = len(
                glob.glob(os.path.join(cfg.misc.ckpt_folder, "*.ckpt"))
            )

        if uses_hawkears and cfg.infer.max_models is None:
            cfg.infer.max_models = min(4, available_models)

        start_time = perf_counter()
        analyzer = (
            Analyzer(cfg, include_names, scope=scope)
            if scope == "global"
            else Analyzer(cfg, include_names)
        )
        if not quiet and (scope == "global" or families != ("hawkears",)):
            names = {
                "hawkears": f"HawkEars ({cfg.infer.max_models} models)",
                "birdcode": "BirdCODE",
                "birdnet": "BirdNET",
            }
            models = " + ".join(names[family] for family in families)
            logging.info(
                f"Using {device.upper()} with {models}, up to {cfg.infer.num_threads} workers."
            )
        elif not quiet:
            logging.info(
                f"Using {device.upper()} with {cfg.infer.max_models}-model ensemble and {cfg.infer.num_threads} threads."
            )
            if max_models is None and cfg.infer.max_models == available_models:
                logging.info(
                    "For faster performance with lower accuracy, use the --models option to reduce ensemble size (e.g. --models 2)."
                )

        if not quiet and cfg.hawkears.heuristics_manager is not None:
            from hawkears.heuristics.canada.low_band import selected_grouse

            if not selected_grouse(analyzer.class_mgr):
                logging.info(
                    "Skipping low-band classifier because neither grouse species is selected."
                )
            elif cfg.hawkears.low_band_classifier:
                logging.info(
                    "Low-band classifier for Ruffed/Spruce Grouse detection is enabled."
                )
                if low_band is None:
                    logging.info(
                        "For faster performance with lower detection, disable the low-band classifier with --no-low-band."
                    )
            else:
                logging.info(
                    "Low-band classifier for Ruffed/Spruce Grouse detection is disabled."
                )

                if low_band is None:
                    logging.info(
                        "For better but slower grouse detection, enable the low-band classifier with --low-band ."
                    )

            logging.info("")  # blank line before progress bar

        result = analyzer.run(
            input_path,
            output_path,
            rtypes,
            date,
            start_seconds,
            recurse,
            top,
            quiet,
            return_results=return_results,
            progress_callback=progress_callback,
            recording_callback=recording_callback,
            cancellation_callback=cancellation_callback,
            recording_paths_override=recording_paths,
            occurrence_metadata=occurrence_metadata,
            skip_unreadable=skip_unreadable,
            pause_callback=pause_callback,
            cache=cache,
            songs_only_root=Path(effective_data_root) if songs_only else None,
        )

        if cache and not quiet and analyzer.frame_cache is not None:
            logging.info(
                "Frame cache hits: %d, misses: %d",
                analyzer.cache_hits,
                analyzer.cache_misses,
            )
        if not quiet or timing_callback is not None:
            elapsed = perf_counter() - start_time
            started = analyzer.inference_started_at
            finished = analyzer.inference_finished_at
            if started is not None and finished is not None:
                timing = AnalysisTiming(
                    started - start_time, finished - started, analyzer.audio_seconds
                )
                if timing_callback is not None:
                    timing_callback(timing)
                if not quiet:
                    logging.info(
                        "\nInitialization time = %.2f seconds",
                        timing.initialization_seconds,
                    )
                    logging.info(
                        "Inference time = %.2f seconds", timing.inference_seconds
                    )
                    if timing.speed is not None:
                        logging.info(
                            "Processing speed = %.2fx real time (%.2f seconds of audio)",
                            timing.speed,
                            timing.audio_seconds,
                        )
            if not quiet:
                logging.info("Elapsed time = %.2f seconds", elapsed)
        return result
    except (InferenceError, ValueError) as e:
        if raise_errors:
            raise
        logging.error(e)
        return None


@click.command(
    name="analyze",
    short_help="Run inference on audio recordings.",
    help=cli_help_from_doc(analyze.__doc__),
)
@click.argument(
    "input_arg",
    required=False,
    default=None,
    type=click.Path(exists=True, file_okay=True, dir_okay=True),
    metavar="[INPUT_PATH]",
)
@click.option(
    "-c",
    "--cfg",
    "cfg_path",
    type=click.Path(exists=True),
    required=False,
    help="Path to YAML file defining config overrides.",
)
@click.option(
    "-i",
    "--input",
    "input_path",
    type=click.Path(exists=True, file_okay=True, dir_okay=True),
    help="Path to input directory or recording (alternative to positional INPUT_PATH).",
)
@click.option(
    "-o",
    "--output",
    "output_path",
    type=click.Path(file_okay=False, dir_okay=True),
    help="Path to output directory (optional, defaults to input directory).",
)
@click.option(
    "-r",
    "--rtype",
    type=str,
    default="audacity",
    help='Output format type. Options are "audacity", "csv", "raven", or "frames". Default="audacity". '
    'To get multiple output formats, specify "audacity+csv" for example. Only the first three characters '
    'are needed for label formats. Use "frames" to export unthresholded ensemble scores as NPZ before '
    "heuristics and filtering.",
)
@click.option(
    "--date",
    "date",
    type=str,
    help="Date as yyyymmdd, mmdd, or 'file'. Specifying 'file' extracts the date from the file name.",
)
@click.option(
    "--region",
    type=str,
    help="eBird region code, e.g. 'CA-AB' for Alberta. Use as an alternative to latitude/longitude.",
)
@click.option(
    "--lat",
    type=float,
    help="Latitude.",
)
@click.option(
    "--lon",
    type=float,
    help="Longitude.",
)
@click.option(
    "--filelist",
    type=click.Path(file_okay=True, dir_okay=False, exists=True),
    help="Path to CSV file containing input file names or paths, locations, and "
    "recording dates. Paths may be absolute or relative to the input directory.",
)
@click.option(
    "--include",
    type=click.Path(file_okay=True, dir_okay=False, exists=True),
    help="Path to a file listing class names or codes. Each must be supported by a selected model with positive weight. "
    "Defaults to value in config file.",
)
@click.option(
    "--exclude",
    type=click.Path(file_okay=True, dir_okay=False, exists=True),
    help="Path to text file listing common names of species to exclude. "
    "Defaults to value in config file.",
)
@click.option(
    "--start",
    "start_seconds_str",
    type=str,
    help="Where to start processing each recording, in seconds. For example, '71' and '1:11' have the same meaning, and cause the first 71 seconds to be ignored. Default = 0.",
)
@click.option(
    "-m",
    "--min_score",
    "min_score",
    type=float,
    help="Threshold, so predictions lower than this value are excluded.",
)
@click.option(
    "--threads",
    "num_threads",
    type=click.IntRange(min=1),
    help="Maximum concurrent recording workers in any model mode (default = 3).",
)
@click.option(
    "--seg",
    "segment_len",
    type=float,
    help="Fixed label length in seconds. Defaults to variable length. Supported Canadian four-second windows are calibrated before thresholding.",
)
@click.option(
    "--max-label-length",
    type=click.FloatRange(min=0.0, min_open=True),
    help="Maximum variable label length in seconds. Longer labels are split without gaps.",
)
@click.option(
    "--min-label-length",
    type=click.FloatRange(min=0.0, min_open=True),
    help="Minimum variable label length in seconds. Must be a multiple of 0.25; shorter labels are omitted.",
)
@click.option(
    "--models",
    "max_models",
    type=click.IntRange(1, 4),
    help="Number of HawkEars models. Defaults to 4 on CUDA and 2 on CPU or MPS.",
)
@click.option(
    "--scope",
    type=click.Choice(["canada", "global"]),
    default="canada",
    show_default=True,
    help="Select the Canadian catalog or the full BirdNET catalog independently of model mode.",
)
@click.option(
    "--bn-overlap",
    type=float,
    metavar="[0|0.5|1.0|1.5]",
    callback=_validate_bn_overlap,
    help="Overlap between three-second BirdNET inputs in seconds (default 1.0).",
)
@click.option(
    "--model-mode",
    callback=_validate_model_mode,
    help=(
        "Use hawkears or he (default), birdcode or bc, and birdnet or bn. "
        "Join names or abbreviations with + in any order. The combined alias means he+bc. "
        "BirdCODE is by Earth Species "
        "Project (https://doi.org/10.64898/2026.07.31.742086). "
        "BirdNET Preview 3.1 citation: https://doi.org/10.5281/zenodo.20703646."
    ),
)
@click.option(
    "--label",
    "label_field",
    type=str,
    help='Use "names" for common names or "alt_names" for scientific names. '
    'Globally, "codes" (default) uses eBird codes where available and "alt_codes" uses BirdNET IDs. '
    'In Canada, "codes" uses species codes (default) and "alt_codes" uses eBird codes where available, otherwise species codes.',
)
@click.option(
    "--recurse",
    "recurse",
    is_flag=True,
    help="If specified, process sub-directories of the input directory.",
)
@click.option(
    "--top",
    "top",
    is_flag=True,
    help="If specified, show the top scores for the first spectrogram, then stop.",
)
@click.option(
    "--debug",
    "debug",
    is_flag=True,
    help="If specified, turn on debug logging.",
)
@click.option(
    "--low-band/--no-low-band",
    "low_band",
    default=None,
    help="Enable or disable the low-band classifier in Canada modes that include HawkEars.",
)
@click.option(
    "--songs-only",
    is_flag=True,
    help="Filter supported birds to songs in Canada scope. Other species and raw frames are unchanged. Use --cache to reuse song scores.",
)
@click.option(
    "--cache",
    is_flag=True,
    help="Reuse and save frame scores in HawkEars-cache beside the recordings. Ignored with --top.",
)
@click.option("--quiet", "quiet", is_flag=True, help="Suppress most console output.")
def _analyze_cmd(
    input_arg: Optional[str],
    cfg_path: str,
    input_path: str,
    output_path: str,
    rtype: str,
    date: Optional[str],
    region: Optional[str],
    lat: Optional[float],
    lon: Optional[float],
    filelist: Optional[str],
    include: Optional[str],
    exclude: Optional[str],
    start_seconds_str: Optional[str],
    min_score: Optional[float],
    num_threads: Optional[int],
    segment_len: Optional[float],
    max_label_length: Optional[float],
    min_label_length: Optional[float],
    max_models: Optional[int],
    model_mode: Optional[str],
    bn_overlap: Optional[float],
    scope: str,
    label_field: Optional[str],
    recurse: bool,
    top: bool,
    debug: bool,
    low_band: Optional[bool],
    cache: bool,
    songs_only: bool,
    quiet: bool,
):
    if input_arg is not None and input_path is not None:
        raise click.UsageError(
            "INPUT_PATH cannot be specified as both a positional argument and --input."
        )
    input_path = input_arg or input_path

    if debug:
        util.set_logging(level=logging.DEBUG, timestamp=True)
        logging.getLogger("torio._extension.utils").setLevel(logging.WARNING)
    else:
        util.set_logging(level=logging.INFO, timestamp=False)
        for handler in logging.getLogger().handlers:
            handler.addFilter(
                lambda record: (
                    record.levelno != logging.INFO
                    or record.name not in _BIRDCODE_STARTUP_LOGGERS
                )
            )

    if start_seconds_str:
        start_seconds = util.get_seconds_from_time_string(start_seconds_str)
    else:
        start_seconds = 0

    cancel_requested = threading.Event()
    previous_sigint_handler = signal.getsignal(signal.SIGINT)

    def request_cancel(signum, frame):
        if cancel_requested.is_set():
            raise KeyboardInterrupt
        cancel_requested.set()
        click.echo(
            "\nCancellation requested; finishing active recordings. "
            "Press Ctrl-C again to stop immediately.",
            err=True,
        )

    signal.signal(signal.SIGINT, request_cancel)
    try:
        analyze(
            cfg_path,
            input_path,
            output_path,
            rtype,
            date,
            region,
            lat,
            lon,
            filelist,
            include,
            exclude,
            start_seconds,
            min_score,
            num_threads,
            segment_len,
            max_models,
            label_field,
            recurse,
            top,
            low_band,
            quiet,
            max_label_length=max_label_length,
            min_label_length=min_label_length,
            model_mode=model_mode,
            bn_overlap=bn_overlap,
            scope=scope,
            songs_only=songs_only,
            cache=cache,
            raise_errors=True,
            cancellation_callback=cancel_requested.is_set,
            skip_unreadable=os.path.isdir(input_path) and not top,
        )
    except (InferenceError, ValueError) as exc:
        message = str(exc)
        if "sound-event-detection" in message:
            message += (
                "\nUse Python 3.12+ and download the patched loader wheel from "
                "the HawkEars release. From its directory run:\n"
                'python -m pip install "hawkears[birdcode]" '
                "./sound_event_detection-0.1.0+hawkears.1-py3-none-any.whl"
            )
        raise click.ClickException(message) from exc
    finally:
        signal.signal(signal.SIGINT, previous_sigint_handler)

    if cancel_requested.is_set():
        raise click.Abort
