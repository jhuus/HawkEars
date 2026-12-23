"""Exercise Canadian song filtering on temporary copies of local recordings.

Example: python tools/verify_songs_only.py . recordings/*.mp3 --threads 2
Use an idle machine for timings. GPU memory is peak live PyTorch allocation.
Process RSS is sampled at recording boundaries and includes retained allocations.
"""

import argparse
import gc
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch

import psutil
import torch

from hawkears.commands._analyze import analyze
from hawkears.core.frame_cache import CACHE_DIRECTORY
from hawkears.core.songs_only import SongDetector, song_thresholds


def verify(root, recordings, threads, models):
    with TemporaryDirectory() as directory:
        source = Path(directory)
        for i, recording in enumerate(recordings):
            copyfile(recording, source / f"{i}{recording.suffix}")

        def run(name, *, songs, cache, threshold=0.7, selection=None, hits=False):
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
            timings = []
            progress = []
            predicted = []
            loads = []
            init = SongDetector.__init__
            predict = SongDetector.predict
            process = psutil.Process()
            memory = []

            def sample(event):
                progress.append(event)
                memory.append(process.memory_info().rss)

            def track_init(detector, *args, **kwargs):
                loads.append(True)
                init(detector, *args, **kwargs)

            def track(detector, path, **kwargs):
                predicted.append(path)
                return predict(detector, path, **kwargs)

            started = perf_counter()
            with (
                patch.object(SongDetector, "__init__", track_init),
                patch.object(SongDetector, "predict", track),
            ):
                result = analyze(
                    input_path=str(source),
                    output_path=str(source / "output"),
                    data_root=root,
                    model_mode="he",
                    max_models=models,
                    num_threads=threads,
                    low_band=False,
                    cache=cache,
                    songs_only=songs,
                    min_score=threshold,
                    include_names=selection,
                    label_field="codes",
                    rtype=None,
                    return_results=True,
                    progress_callback=sample,
                    timing_callback=timings.append,
                    quiet=True,
                    raise_errors=True,
                )
            wall = perf_counter() - started
            if result is None or result.recording_count != len(recordings):
                raise RuntimeError(f"{name}: missing recordings")
            if sum(p.cached for p in progress) != (len(recordings) if hits else 0):
                raise RuntimeError(f"{name}: unexpected main cache hits")
            if len(set(predicted)) != len(predicted) or (not songs and predicted):
                raise RuntimeError(f"{name}: unexpected song predictions")
            if bool(loads) != bool(predicted) or len(loads) > threads:
                raise RuntimeError(f"{name}: unexpected song model loads")
            peak = (
                torch.cuda.max_memory_allocated() / 2**20
                if torch.cuda.is_available()
                else 0
            )
            print(
                f"{name}: {wall:.2f}s wall, {timings[0].inference_seconds:.2f}s inference, "
                f"{peak:.0f} MiB CUDA, {max(memory)/2**20:.0f} MiB RSS, "
                f"{len(loads)} song loads, {len(predicted)} song predictions, "
                f"{len(result.detections)} detections",
                flush=True,
            )
            return result, set(predicted)

        # Prime imports, audio decoders and the device before comparing runs.
        baseline, _ = run("populate main", songs=False, cache=True)
        normal, _ = run("fresh main", songs=False, cache=False)
        filtered, fresh_paths = run("fresh songs", songs=True, cache=False)
        added, added_paths = run("add songs", songs=True, cache=True, hits=True)
        warm, warm_paths = run("warm songs", songs=True, cache=True, hits=True)
        restored, _ = run("warm main", songs=False, cache=True, hits=True)
        if not baseline == normal == restored or not filtered == added == warm:
            raise ValueError("Cached and fresh detections differ")
        if not fresh_paths:
            raise ValueError(
                "No song candidates. Include recordings of supported birds."
            )
        if added_paths != fresh_paths or warm_paths:
            raise ValueError("Unexpected incremental song inference")
        selected = sorted(song_thresholds())
        changed = dict(songs=True, selection=selected, threshold=0.5)
        updated, new_paths = run("reselect", cache=True, hits=True, **changed)
        reference, all_paths = run("fresh reselect", cache=False, **changed)
        if updated != reference or new_paths != all_paths - fresh_paths:
            raise ValueError(
                "Selection or threshold change did not reuse scores correctly"
            )
        files = list((source / CACHE_DIRECTORY).rglob("*.songs.npz"))
        if len(files) != len(fresh_paths | all_paths):
            raise ValueError("Unexpected song cache entry count")
        print(
            f"Verified {len(recordings)} recordings, {sum(p.stat().st_size for p in files):,} song cache bytes"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_root", type=Path)
    parser.add_argument("recordings", type=Path, nargs="+")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--models", type=int, default=4)
    args = parser.parse_args()
    verify(args.data_root.resolve(), args.recordings, args.threads, args.models)
