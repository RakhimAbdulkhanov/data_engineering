import json
import math
import sys
import wave
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from data_engineering.lab10.main import (
    add_noise,
    apply_gain,
    compute_fft,
    compute_stft,
    load_wav,
    run_analysis,
    save_wav,
)


@pytest.fixture
def real_wav_path():
    path = Path(__file__).resolve().parent.parent / "task" / "speech.wav"
    assert path.exists(), f"Real speech wav not found at {path}"
    return path


@pytest.fixture
def synthetic_stereo_wav(tmp_path):
    path = tmp_path / "stereo_test.wav"
    sr = 16000
    duration = 0.5
    n_frames = int(sr * duration)
    t = np.linspace(0, duration, n_frames, endpoint=False)
    ch1 = (0.5 * np.sin(2 * np.pi * 440 * t) * 32767).astype(np.int16)
    ch2 = (0.3 * np.sin(2 * np.pi * 880 * t) * 32767).astype(np.int16)
    interleaved = np.empty((n_frames * 2,), dtype=np.int16)
    interleaved[0::2] = ch1
    interleaved[1::2] = ch2

    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(interleaved.tobytes())

    return path


def test_load_wav_metadata_mono(real_wav_path):
    data = load_wav(real_wav_path)

    assert data["num_channels"] == 1
    assert data["bits_per_sample"] == 16
    assert data["sample_rate"] == 16000
    assert data["num_frames"] == 54400
    assert data["total_channel_samples"] == 54400
    assert math.isclose(data["duration"], 3.4, rel_tol=1e-4)
    assert data["byte_rate"] == 32000
    assert data["bit_rate"] == 256000
    assert isinstance(data["signal"], np.ndarray)
    assert data["signal"].ndim == 1
    assert len(data["signal"]) == 54400
    assert np.all(data["signal"] >= -1.0) and np.all(data["signal"] <= 1.0)


def test_load_wav_metadata_stereo_synthetic(synthetic_stereo_wav):
    data = load_wav(synthetic_stereo_wav)

    assert data["num_channels"] == 2
    assert data["bits_per_sample"] == 16
    assert data["sample_rate"] == 16000
    assert data["num_frames"] == 8000
    assert data["total_channel_samples"] == 16000
    assert math.isclose(data["duration"], 0.5, rel_tol=1e-4)
    assert data["signal"].shape == (8000, 2)


def test_modify_gain_properties(real_wav_path):
    data = load_wav(real_wav_path)
    orig_sig = data["signal"].copy()
    factor = 0.25

    gain_result = apply_gain(data["signal"], factor=factor, first_half=True)
    gain_sig = gain_result["signal"]

    # length preserved
    assert len(gain_sig) == len(orig_sig)

    # original signal untouched
    assert np.array_equal(data["signal"], orig_sig)

    half = len(orig_sig) // 2
    # opposite half preserved exactly
    assert np.array_equal(gain_sig[half:], orig_sig[half:])

    # first half rms decreases by factor
    orig_rms = float(np.sqrt(np.mean(orig_sig[:half] ** 2)))
    gain_rms = gain_result["first_half_metrics"]["rms"]
    assert math.isclose(gain_rms / orig_rms, factor, rel_tol=1e-3)

    # first half peak decreases
    orig_result_peak = float(np.max(np.abs(orig_sig[:half])))
    assert gain_result["first_half_metrics"]["peak"] <= orig_result_peak


def test_modify_noise_properties(real_wav_path):
    data = load_wav(real_wav_path)
    orig_sig = data["signal"].copy()

    # deterministic seed check
    res1 = add_noise(orig_sig, std_fs=0.08, seed=42, first_half=True)
    res2 = add_noise(orig_sig, std_fs=0.08, seed=42, first_half=True)
    assert np.array_equal(res1["signal"], res2["signal"])

    # different seed check
    res3 = add_noise(orig_sig, std_fs=0.08, seed=123, first_half=True)
    assert not np.array_equal(res1["signal"], res3["signal"])

    # original untouched
    assert np.array_equal(data["signal"], orig_sig)

    half = len(orig_sig) // 2
    # opposite half preserved exactly
    assert np.array_equal(res1["signal"][half:], orig_sig[half:])

    # first half rms increases with noise
    orig_rms = float(np.sqrt(np.mean(orig_sig[:half] ** 2)))
    assert res1["first_half_metrics"]["rms"] > orig_rms

    # bounds preserved within [-1.0, 1.0]
    assert np.all(res1["signal"] >= -1.0)
    assert np.all(res1["signal"] <= 1.0)


def test_safe_int16_overflow_and_clip_bounds(tmp_path):
    # test extreme values to ensure safe clipping without overflow
    extreme_signal = np.array([2.5, -3.0, 0.0, 1.2, -1.5], dtype=np.float64)
    save_path = tmp_path / "clipped.wav"
    save_wav(save_path, extreme_signal, sample_rate=16000)

    # reload and check integer values within valid int16 limits
    with wave.open(str(save_path), "rb") as wf:
        raw_bytes = wf.readframes(wf.getnframes())
        raw_int16 = np.frombuffer(raw_bytes, dtype=np.int16)

    assert raw_int16.max() == 32767
    assert raw_int16.min() == -32768
    # verify no wrap-around: 2.5 clamped to 32767, -3.0 clamped to -32768
    assert raw_int16[0] == 32767
    assert raw_int16[1] == -32768


def test_fft_properties(real_wav_path):
    data = load_wav(real_wav_path)
    sig = data["signal"]
    sr = data["sample_rate"]

    freqs, mag_db = compute_fft(sig, sr)

    assert freqs.ndim == 1
    assert mag_db.ndim == 1
    assert len(freqs) == len(mag_db)
    assert len(freqs) == len(sig) // 2 + 1
    assert freqs[0] == 0.0
    assert freqs[-1] == sr / 2.0
    assert np.all(np.isfinite(mag_db))
    assert np.all(np.isfinite(freqs))


def test_stft_properties(real_wav_path):
    data = load_wav(real_wav_path)
    sig = data["signal"]
    sr = data["sample_rate"]

    freqs, times, mag_db = compute_stft(sig, sr, nperseg=512, hop=128)

    assert freqs.ndim == 1
    assert times.ndim == 1
    assert mag_db.ndim == 2
    assert mag_db.shape == (len(freqs), len(times))
    assert np.all(np.isfinite(mag_db))
    assert np.all(np.isfinite(freqs))
    assert np.all(np.isfinite(times))


def test_analysis_headless_writes_summary_and_wavs(tmp_path, real_wav_path):
    out_dir = tmp_path / "processed"
    run_analysis(
        wav_path=real_wav_path,
        output_dir=out_dir,
        gain_factor=0.25,
        noise_std=0.08,
        seed=42,
    )

    summary_file = out_dir / "summary.json"
    assert summary_file.exists()

    with open(summary_file, "r", encoding="utf-8") as f:
        loaded = json.load(f)

    assert loaded["audio_metadata"]["num_channels"] == 1
    assert loaded["audio_metadata"]["sample_rate"] == 16000
    assert loaded["gain_modification"]["second_half_preserved"] is True
    assert loaded["noise_modification"]["second_half_preserved"] is True

    gain_wav = out_dir / "speech_gain.wav"
    noise_wav = out_dir / "speech_noise.wav"
    assert gain_wav.exists()
    assert noise_wav.exists()

    # ensure saved wavs are valid wav files and preserve the 2nd half
    orig_raw = load_wav(real_wav_path)["raw_signal"]
    half = len(orig_raw) // 2
    gain_data = load_wav(gain_wav)
    noise_data = load_wav(noise_wav)
    assert gain_data["num_frames"] == loaded["audio_metadata"]["num_frames"]
    assert noise_data["num_frames"] == loaded["audio_metadata"]["num_frames"]
    assert np.array_equal(gain_data["raw_signal"][half:], orig_raw[half:])
    assert np.array_equal(noise_data["raw_signal"][half:], orig_raw[half:])
