"""Bounded audio input for first-window previews."""

import numpy as np


def decode_window(path: str, start: float, duration: float) -> tuple[np.ndarray, int]:
    """Seek once and return unpadded, channel-first PCM at the source rate."""
    import soundfile as sf

    if start < 0:
        raise ValueError("Preview start must be non-negative")
    try:
        with sf.SoundFile(path) as source:
            rate = source.samplerate
            source.seek(min(round(start * rate), len(source)))
            samples = source.read(
                round(duration * rate), dtype="float32", always_2d=True
            ).T
    except sf.SoundFileError:
        # Container formats such as M4A require FFmpeg.
        samples, rate = _decode_av_window(path, start, duration)
    if not samples.size:
        raise ValueError(f"No audio at {start:g} seconds")
    return np.ascontiguousarray(samples), rate


def _decode_av_window(
    path: str, start: float, duration: float
) -> tuple[np.ndarray, int]:
    import av

    with av.open(path, metadata_errors="replace") as container:
        stream = next(iter(container.streams.audio), None)
        if stream is None:
            raise ValueError("No audio stream")
        rate = stream.codec_context.sample_rate
        origin = stream.start_time or 0
        first = round(start * rate)
        stop = first + round(duration * rate)
        if first:
            container.seek(origin + int(start / stream.time_base), stream=stream)
        converter = av.AudioResampler(format="fltp")
        chunks = []
        position = 0
        for frame in container.decode(stream):
            if frame.pts is not None:
                position = round((frame.pts - origin) * stream.time_base * rate)
            elif not chunks and first and not position:
                raise ValueError("Cannot seek audio without timestamps")
            end = position + frame.samples
            if position >= stop:
                break
            if end > first:
                samples = converter.resample(frame)[0].to_ndarray()
                chunks.append(samples[:, max(0, first - position) : stop - position])
            if end >= stop:
                break
            position = end
        if not chunks:
            raise ValueError(f"No audio at {start:g} seconds")
        return np.concatenate(chunks, axis=1), rate
