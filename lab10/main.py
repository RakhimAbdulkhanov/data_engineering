import argparse
import json
import wave
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy import signal as sp_signal


def load_wav(path):
    # відкриваєм wav і витягуєм параметри заголовка
    path_obj = Path(path)
    with wave.open(str(path_obj), "rb") as wf:
        num_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        sample_rate = wf.getframerate()
        num_frames = wf.getnframes()
        raw_bytes = wf.readframes(num_frames)

    bits_per_sample = sampwidth * 8
    total_channel_samples = num_frames * num_channels
    byte_rate = sample_rate * num_channels * sampwidth
    bit_rate = byte_rate * 8
    duration = num_frames / float(sample_rate) if sample_rate > 0 else 0.0

    # перетворюєм байти в масив цілих чисел
    if sampwidth == 2:
        raw_int = np.frombuffer(raw_bytes, dtype=np.int16)
        signal_float = raw_int.astype(np.float64) / 32768.0
    elif sampwidth == 1:
        raw_int = np.frombuffer(raw_bytes, dtype=np.uint8)
        signal_float = (raw_int.astype(np.float64) - 128.0) / 128.0
    elif sampwidth == 4:
        raw_int = np.frombuffer(raw_bytes, dtype=np.int32)
        signal_float = raw_int.astype(np.float64) / 2147483648.0
    else:
        raise ValueError(f"unsupported sample width: {sampwidth}")

    if num_channels > 1:
        signal_float = signal_float.reshape(-1, num_channels)
        raw_int = raw_int.reshape(-1, num_channels)

    return {
        "path": str(path_obj),
        "sample_rate": sample_rate,
        "num_channels": num_channels,
        "bits_per_sample": bits_per_sample,
        "num_frames": num_frames,
        "total_channel_samples": total_channel_samples,
        "byte_rate": byte_rate,
        "bit_rate": bit_rate,
        "duration": duration,
        "signal": signal_float,
        "raw_signal": raw_int,
    }


def save_wav(path, signal, sample_rate, num_channels=None, bits_per_sample=16):
    # кліпаєм сигнал і записуєм pcm16 без переповнення
    path_obj = Path(path)
    path_obj.parent.mkdir(parents=True, exist_ok=True)

    sig_array = np.asarray(signal, dtype=np.float64)
    if num_channels is None:
        num_channels = 1 if sig_array.ndim == 1 else sig_array.shape[1]

    # перевіряєм вихід за межі і кліпаєм
    clipped_float = np.clip(sig_array, -1.0, 1.0 - 1.0 / 32768.0)
    int16_data = np.round(clipped_float * 32768.0).astype(np.int16)

    with wave.open(str(path_obj), "wb") as wf:
        wf.setnchannels(num_channels)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(int16_data.tobytes())


def compute_segment_metrics(segment):
    # рахуєм rms пік і кількість виходів за межі
    if len(segment) == 0:
        return {"rms": 0.0, "peak": 0.0, "out_of_range": 0}
    rms = float(np.sqrt(np.mean(segment**2)))
    peak = float(np.max(np.abs(segment)))
    out_of_range = int(np.sum((segment < -1.0) | (segment > 32767 / 32768)))
    return {
        "rms": rms,
        "peak": peak,
        "out_of_range": out_of_range,
    }


def apply_gain(signal, factor=0.25, first_half=True):
    # масштабуєм амплітуду вибраної половини
    modified = signal.copy()
    half = len(signal) // 2

    if first_half:
        modified[:half] = modified[:half] * factor
    else:
        modified[half:] = modified[half:] * factor

    clipped = np.clip(modified, -1.0, 32767 / 32768)
    clipped_count = int(np.sum((modified < -1.0) | (modified > 32767 / 32768)))
    first_part, second_part = clipped[:half], clipped[half:]

    return {
        "signal": clipped,
        "factor": factor,
        "first_half_metrics": compute_segment_metrics(first_part),
        "second_half_metrics": compute_segment_metrics(second_part),
        "total_metrics": {
            "rms": float(np.sqrt(np.mean(clipped**2))),
            "peak": float(np.max(np.abs(clipped))),
        },
        "clipped_count": clipped_count,
    }


def add_noise(signal, std_fs=0.08, seed=42, first_half=True):
    # генеруєм шум з фіксованим сідом і додаєм до сигналу
    modified = signal.copy()
    half = len(signal) // 2
    rng = np.random.default_rng(seed)

    target = slice(None, half) if first_half else slice(half, None)
    noise = rng.normal(0.0, std_fs, size=modified[target].shape)
    unclipped_part = modified[target] + noise
    out_of_range = int(
        np.sum((unclipped_part < -1.0) | (unclipped_part > 32767 / 32768))
    )
    modified[target] = np.clip(unclipped_part, -1.0, 32767 / 32768)

    modified_metrics = {
        "rms": float(np.sqrt(np.mean(modified[target] ** 2))),
        "peak": float(np.max(np.abs(modified[target]))),
        "out_of_range": out_of_range,
    }
    first_metrics = modified_metrics if first_half else compute_segment_metrics(modified[:half])
    second_metrics = compute_segment_metrics(modified[half:]) if first_half else modified_metrics

    return {
        "signal": modified,
        "std_fs": std_fs,
        "seed": seed,
        "first_half_metrics": first_metrics,
        "second_half_metrics": second_metrics,
        "total_metrics": {
            "rms": float(np.sqrt(np.mean(modified**2))),
            "peak": float(np.max(np.abs(modified))),
        },
        "clipped_count": out_of_range,
    }


def compute_fft(signal, sample_rate):
    # нормований спектр бпф у децибелах відносно fs
    sig_1d = signal[:, 0] if signal.ndim > 1 else signal
    n = len(sig_1d)
    freqs = np.fft.rfftfreq(n, d=1.0 / sample_rate)
    fft_vals = np.fft.rfft(sig_1d)

    # нормуєм амплітуду щоб енергія відповідала піку синусоїди
    mag = np.abs(fft_vals) / n
    end = None if n % 2 else -1
    if len(mag) > 1:
        mag[1:end] *= 2.0

    mag_db = 20.0 * np.log10(np.maximum(mag, 1e-6))
    return freqs, mag_db


def compute_stft(signal, sample_rate, nperseg=512, hop=128):
    # віконне перетворення фурє з спільним рівнем dbfs
    sig_1d = signal[:, 0] if signal.ndim > 1 else signal
    noverlap = nperseg - hop
    freqs, times, zxx = sp_signal.stft(
        sig_1d,
        fs=sample_rate,
        window="hann",
        nperseg=nperseg,
        noverlap=noverlap,
        boundary="zeros",
        padded=True,
    )
    # подвоюєм додатні частоти щоб пік синусоїди давав 0 dbfs як у бпф
    mag = np.abs(zxx)
    end = None if nperseg % 2 else -1
    if mag.shape[0] > 1:
        mag[1:end, :] *= 2.0
    mag_db = 20.0 * np.log10(np.maximum(mag, 1e-6))
    return freqs, times, mag_db


def make_figures(results, show=False):
    # створюєм три незалежні фігури по 3 панелі в кожній
    meta = results["audio_metadata"]
    sr = meta["sample_rate"]
    duration = meta["duration"]
    gain_factor = results["gain_modification"]["factor"]
    noise_std = results["noise_modification"]["noise_std_fs"]

    signals_to_plot = [
        ("Original Signal", results["original_signal"]),
        (f"Modified Signal (Gain {gain_factor} on First Half)", results["gain_signal"]),
        (f"Modified Signal (Noise std={noise_std} FS on First Half)", results["noise_signal"]),
    ]

    # спільні межі для чесного порівняння
    t_limits = [0.0, duration]
    y_wave_limits = [-1.05, 1.05]
    f_limits = [0.0, sr / 2.0]
    db_limits_spectrum = [-100.0, 0.0]
    db_limits_stft = [-85.0, 0.0]

    figures = []
    for title, sig in signals_to_plot:
        fig, axes = plt.subplots(3, 1, figsize=(10, 8), constrained_layout=True)
        fig.suptitle(title, fontsize=12, fontweight="bold")

        # 1. осцилограма
        time_axis = np.linspace(0.0, duration, len(sig), endpoint=False)
        axes[0].plot(time_axis, sig, color="#1f77b4", linewidth=0.7)
        axes[0].set_title("Waveform (Oscillogram)")
        axes[0].set_xlabel("Time (s)")
        axes[0].set_ylabel("Amplitude")
        axes[0].set_xlim(t_limits)
        axes[0].set_ylim(y_wave_limits)
        axes[0].grid(True, linestyle="--", alpha=0.5)

        # 2. амплітудний спектр бпф
        freqs_fft, mag_fft_db = compute_fft(sig, sr)
        axes[1].plot(freqs_fft, mag_fft_db, color="#2ca02c", linewidth=0.7)
        axes[1].set_title("Magnitude Spectrum (FFT)")
        axes[1].set_xlabel("Frequency (Hz)")
        axes[1].set_ylabel("Magnitude (dBFS)")
        axes[1].set_xlim(f_limits)
        axes[1].set_ylim(db_limits_spectrum)
        axes[1].grid(True, linestyle="--", alpha=0.5)

        # 3. спектрограма
        freqs_stft, times_stft, mag_stft_db = compute_stft(sig, sr)
        pcm = axes[2].pcolormesh(
            times_stft,
            freqs_stft,
            mag_stft_db,
            shading="gouraud",
            cmap="inferno",
            vmin=db_limits_stft[0],
            vmax=db_limits_stft[1],
        )
        axes[2].set_title("Spectrogram (STFT, shared dB reference)")
        axes[2].set_xlabel("Time (s)")
        axes[2].set_ylabel("Frequency (Hz)")
        axes[2].set_xlim(t_limits)
        axes[2].set_ylim(f_limits)
        cbar = fig.colorbar(pcm, ax=axes[2], orientation="vertical", pad=0.02)
        cbar.set_label("Magnitude (dBFS)")

        figures.append(fig)

    if show:
        plt.show()

    return figures


def run_analysis(
    wav_path=None,
    output_dir=None,
    gain_factor=0.25,
    noise_std=0.08,
    seed=42,
):
    base_dir = Path(__file__).resolve().parent
    if wav_path is None:
        wav_path = base_dir / "task" / "speech.wav"
    else:
        wav_path = Path(wav_path)

    if output_dir is None:
        output_dir = base_dir / "processed"
    else:
        output_dir = Path(output_dir)

    output_dir.mkdir(parents=True, exist_ok=True)

    # завантажуєм оригінальний звук
    audio_data = load_wav(wav_path)
    sr = audio_data["sample_rate"]
    sig = audio_data["signal"]
    half = len(sig) // 2

    # рахуєм метрики оригіналу
    orig_first = sig[:half]
    orig_second = sig[half:]
    orig_first_metrics = compute_segment_metrics(orig_first)
    orig_second_metrics = compute_segment_metrics(orig_second)
    orig_total_metrics = {
        "rms": float(np.sqrt(np.mean(sig**2))),
        "peak": float(np.max(np.abs(sig))),
    }

    # модифікація 1 зменшення амплітуди
    gain_res = apply_gain(sig, factor=gain_factor, first_half=True)
    gain_sig = gain_res["signal"]
    gain_wav_path = output_dir / "speech_gain.wav"
    save_wav(gain_wav_path, gain_sig, sr)

    # модифікація 2 накладання шуму
    noise_res = add_noise(sig, std_fs=noise_std, seed=seed, first_half=True)
    noise_sig = noise_res["signal"]
    noise_wav_path = output_dir / "speech_noise.wav"
    save_wav(noise_wav_path, noise_sig, sr)

    second_half_gain_preserved = bool(np.array_equal(gain_sig[half:], orig_second))
    second_half_noise_preserved = bool(np.array_equal(noise_sig[half:], orig_second))

    summary = {
        "audio_metadata": {
            "path": str(wav_path),
            "sample_rate": audio_data["sample_rate"],
            "num_channels": audio_data["num_channels"],
            "bits_per_sample": audio_data["bits_per_sample"],
            "num_frames": audio_data["num_frames"],
            "total_channel_samples": audio_data["total_channel_samples"],
            "byte_rate": audio_data["byte_rate"],
            "bit_rate": audio_data["bit_rate"],
            "duration": round(audio_data["duration"], 4),
        },
        "original_metrics": {
            "first_half": orig_first_metrics,
            "second_half": orig_second_metrics,
            "total": orig_total_metrics,
        },
        "gain_modification": {
            "factor": gain_factor,
            "half_modified": "first",
            "first_half": gain_res["first_half_metrics"],
            "second_half": gain_res["second_half_metrics"],
            "total": gain_res["total_metrics"],
            "clipped_count": gain_res["clipped_count"],
            "second_half_preserved": second_half_gain_preserved,
            "wav_path": str(gain_wav_path),
        },
        "noise_modification": {
            "noise_std_fs": noise_std,
            "seed": seed,
            "half_modified": "first",
            "first_half": noise_res["first_half_metrics"],
            "second_half": noise_res["second_half_metrics"],
            "total": noise_res["total_metrics"],
            "clipped_count": noise_res["clipped_count"],
            "second_half_preserved": second_half_noise_preserved,
            "wav_path": str(noise_wav_path),
        },
        "spectral_params": {
            "fft_n": len(sig),
            "stft_nperseg": 512,
            "stft_hop": 128,
            "stft_window": "hann",
            "db_ref": "full_scale_1.0",
        },
    }

    summary_file = output_dir / "summary.json"
    with open(summary_file, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return {
        "audio_metadata": summary["audio_metadata"],
        "original_metrics": summary["original_metrics"],
        "gain_modification": summary["gain_modification"],
        "noise_modification": summary["noise_modification"],
        "spectral_params": summary["spectral_params"],
        "summary_file": str(summary_file),
        "original_signal": sig,
        "gain_signal": gain_sig,
        "noise_signal": noise_sig,
    }


def main():
    parser = argparse.ArgumentParser(description="Lab 10 Audio Analysis")
    parser.add_argument(
        "--no-show",
        action="store_true",
        help="Run headless without interactive matplotlib window",
    )
    args = parser.parse_args()

    results = run_analysis()
    meta = results["audio_metadata"]
    orig_m = results["original_metrics"]
    gain_m = results["gain_modification"]
    noise_m = results["noise_modification"]

    # виводим обчислені числові показники без зайвих слів
    print(f"sample_rate: {meta['sample_rate']}")
    print(f"num_channels: {meta['num_channels']}")
    print(f"bits_per_sample: {meta['bits_per_sample']}")
    print(f"num_frames: {meta['num_frames']}")
    print(f"total_channel_samples: {meta['total_channel_samples']}")
    print(f"byte_rate: {meta['byte_rate']}")
    print(f"bit_rate: {meta['bit_rate']}")
    print(f"duration: {meta['duration']:.4f}")
    print(f"orig_first_half_rms: {orig_m['first_half']['rms']:.6f}")
    print(f"orig_first_half_peak: {orig_m['first_half']['peak']:.6f}")
    print(f"gain_first_half_rms: {gain_m['first_half']['rms']:.6f}")
    print(f"gain_first_half_peak: {gain_m['first_half']['peak']:.6f}")
    print(f"gain_first_half_ratio: {gain_m['first_half']['rms'] / orig_m['first_half']['rms']:.4f}")
    print(f"gain_second_half_preserved: {gain_m['second_half_preserved']}")
    print(f"noise_first_half_rms: {noise_m['first_half']['rms']:.6f}")
    print(f"noise_first_half_peak: {noise_m['first_half']['peak']:.6f}")
    print(f"noise_clipped_samples: {noise_m['clipped_count']}")
    print(f"noise_second_half_preserved: {noise_m['second_half_preserved']}")
    print(f"summary_json: {results['summary_file']}")

    if not args.no_show:
        make_figures(results, show=True)


if __name__ == "__main__":
    main()
