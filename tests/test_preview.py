import numpy as np
import pytest
import soundfile as sf

from hawkears.core.preview import decode_window


@pytest.mark.parametrize("fallback", [False, True])
def test_window_preserves_channels_and_exact_sample_range(
    tmp_path, monkeypatch, fallback
):
    path = tmp_path / "stereo.wav"
    rate = 8000
    pcm = np.random.default_rng(0).uniform(-1, 1, (rate * 20, 2)).astype("float32")
    sf.write(path, pcm, rate, subtype="FLOAT")
    if fallback:

        def unsupported(*args):
            raise sf.SoundFileError("Unsupported format")

        monkeypatch.setattr(sf, "SoundFile", unsupported)
    else:
        read = sf.SoundFile.read

        def bounded_read(file, frames, **kwargs):
            assert frames == 3 * rate
            return read(file, frames, **kwargs)

        monkeypatch.setattr(sf.SoundFile, "read", bounded_read)

    for start in (0, 12.25, 19.5):
        samples, source_rate = decode_window(str(path), start, 3)
        assert source_rate == rate
        first = round(start * rate)
        np.testing.assert_array_equal(samples, pcm[first : first + 3 * rate].T)
    with pytest.raises(ValueError, match="No audio"):
        decode_window(str(path), 21, 3)
