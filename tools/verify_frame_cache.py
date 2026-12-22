"""Compare cached and fresh inference using temporary copies of local audio."""

import argparse
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from hawkears.commands._analyze import analyze
from hawkears.core.frame_cache import CACHE_DIRECTORY


def verify(root, recording, scope, mode, models):
    with TemporaryDirectory() as directory:
        source = Path(directory)
        copyfile(recording, source / recording.name)

        def run(name, cache, threshold):
            progress = []
            started = perf_counter()
            result = analyze(
                input_path=str(source),
                output_path=str(source / name),
                data_root=root,
                scope=scope,
                model_mode=mode,
                max_models=models,
                num_threads=1,
                cache=cache,
                min_score=threshold,
                rtype="frames",
                return_results=True,
                progress_callback=progress.append,
                quiet=True,
                raise_errors=True,
            )
            elapsed = perf_counter() - started
            if not result or result.recording_count != 1 or len(progress) != 2:
                raise RuntimeError(f"{scope}/{mode}: recording not processed")
            if progress[-1].cached != (name == "warm"):
                raise RuntimeError(f"{scope}/{mode}: unexpected cache status on {name}")
            return result, elapsed

        _, cold = run("cold", True, 0.7)
        cached, warm = run("warm", True, 0.1)
        fresh, baseline = run("fresh", False, 0.1)
        if cached != fresh:
            raise ValueError(f"{scope}/{mode}: detection mismatch")
        archive = recording.stem + "_frames.npz"
        with (
            np.load(source / "warm" / archive) as actual,
            np.load(source / "fresh" / archive) as expected,
        ):
            if set(actual.files) != set(expected.files):
                raise ValueError(f"{scope}/{mode}: frame export fields differ")
            for key in actual.files:
                np.testing.assert_array_equal(actual[key], expected[key], strict=True)
        size = sum(
            p.stat().st_size
            for p in (source / CACHE_DIRECTORY).rglob("*")
            if p.is_file()
        )
        print(
            f"{scope} {mode}: cold {cold:.2f}s, warm {warm:.2f}s, "
            f"uncached {baseline:.2f}s, {size:,} cache bytes, "
            f"{len(fresh.detections)} matching detections",
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_root", type=Path)
    parser.add_argument(
        "--recording",
        type=Path,
        default=Path(__file__).resolve().parents[1]
        / "recordings/CommonYellowthroat.mp3",
    )
    parser.add_argument("--scope", choices=["canada", "global"], action="append")
    parser.add_argument(
        "--mode", action="append", help="Repeat to test multiple model combinations."
    )
    parser.add_argument("--models", type=int, default=1)
    args = parser.parse_args()
    for scope in args.scope or ["canada", "global"]:
        for mode in args.mode or [
            "he",
            "bc",
            "bn",
            "he+bc",
            "he+bn",
            "bc+bn",
            "he+bc+bn",
        ]:
            verify(args.data_root.resolve(), args.recording, scope, mode, args.models)
