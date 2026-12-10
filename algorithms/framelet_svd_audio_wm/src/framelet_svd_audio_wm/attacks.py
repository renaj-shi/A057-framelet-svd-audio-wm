"""Signal-processing attacks used in audio watermark robustness tests."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
import shutil
import subprocess
import tempfile
import wave
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from scipy import signal as scipy_signal

FloatArray = NDArray[np.float64]
Attack = Callable[[FloatArray], FloatArray]
SignalType = Literal["music", "speech"]


def _audio_1d(audio: NDArray[np.floating], name: str = "audio") -> FloatArray:
    samples = np.asarray(audio, dtype=np.float64)
    if samples.ndim != 1 or samples.size == 0:
        raise ValueError(f"{name} must be a non-empty mono 1D array.")
    if not np.all(np.isfinite(samples)):
        raise ValueError(f"{name} must contain only finite values.")
    return samples


def add_awgn(
    audio: NDArray[np.floating],
    snr_db: float = 20.0,
    *,
    seed: int | None = None,
) -> FloatArray:
    """Add white Gaussian noise at the requested measured signal-to-noise ratio."""
    samples = _audio_1d(audio)
    if not np.isfinite(snr_db):
        raise ValueError("snr_db must be finite.")
    power = float(np.mean(samples**2))
    if power == 0.0:
        raise ValueError("AWGN cannot derive a noise level from a zero-power signal.")
    noise_power = power / (10.0 ** (snr_db / 10.0))
    rng = np.random.default_rng(seed)
    return samples + rng.normal(0.0, np.sqrt(noise_power), size=samples.shape)


def lowpass_filter(
    audio: NDArray[np.floating],
    sample_rate: int,
    cutoff_hz: float,
    *,
    order: int = 2,
) -> FloatArray:
    """Apply a Butterworth low-pass filter using zero-phase filtering where possible."""
    samples = _audio_1d(audio)
    if sample_rate < 1 or not 0.0 < cutoff_hz < sample_rate / 2.0:
        raise ValueError("cutoff_hz must be positive and strictly below the Nyquist frequency.")
    if order < 1:
        raise ValueError("order must be a positive integer.")
    sos = scipy_signal.butter(order, cutoff_hz, btype="lowpass", fs=sample_rate, output="sos")
    try:
        return scipy_signal.sosfiltfilt(sos, samples)
    except ValueError:
        if samples.size < 2:
            raise ValueError("audio is too short for low-pass filtering.")
        return scipy_signal.sosfilt(sos, samples)


def requantize_16_to_8_to_16(audio: NDArray[np.floating]) -> FloatArray:
    """Simulate 16-bit PCM -> signed 8-bit PCM -> 16-bit PCM quantization."""
    samples = _audio_1d(audio)
    clipped = np.clip(samples, -1.0, 1.0)
    quantized_8 = np.rint(clipped * 127.0).astype(np.int8)
    return quantized_8.astype(np.float64) / 127.0


def mp3_compress(
    audio: NDArray[np.floating],
    sample_rate: int,
    *,
    bitrate: str = "64k",
    ffmpeg_path: str | None = None,
) -> FloatArray:
    """Encode/decode MP3 at a configurable bitrate (paper setting: ``64k``).

    Requires an installed FFmpeg executable. Encoding/decoding uses pipes and
    standard-library WAV support, so pydub is not required. Returned audio is
    cropped/padded to preserve input sample alignment for non-blind extraction.
    """
    samples = _audio_1d(audio)
    if sample_rate < 1:
        raise ValueError("sample_rate must be positive.")
    executable = ffmpeg_path or shutil.which("ffmpeg")
    if executable is None:
        raise RuntimeError("MP3 attack requires FFmpeg; install it or pass ffmpeg_path.")
    pcm16 = np.rint(np.clip(samples, -1.0, 1.0) * 32767.0).astype("<i2")
    with tempfile.TemporaryDirectory(prefix="framelet-mp3-") as temp_dir:
        input_path = Path(temp_dir) / "input.wav"
        mp3_path = Path(temp_dir) / "encoded.mp3"
        output_path = Path(temp_dir) / "decoded.wav"
        with wave.open(str(input_path), "wb") as wav_file:
            wav_file.setnchannels(1)
            wav_file.setsampwidth(2)
            wav_file.setframerate(sample_rate)
            wav_file.writeframes(pcm16.tobytes())

        encode = subprocess.run(
            [
                executable,
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-i",
                str(input_path),
                "-b:a",
                bitrate,
                "-ar",
                str(sample_rate),
                "-ac",
                "1",
                str(mp3_path),
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
        )
        if encode.returncode != 0:
            message = encode.stderr.decode(errors="replace").strip()
            raise RuntimeError(f"FFmpeg MP3 encoding failed: {message}")

        decode = subprocess.run(
            [
                executable,
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-i",
                str(mp3_path),
                "-f",
                "wav",
                "-acodec",
                "pcm_s16le",
                "-ar",
                str(sample_rate),
                "-ac",
                "1",
                str(output_path),
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
        )
        if decode.returncode != 0:
            message = decode.stderr.decode(errors="replace").strip()
            raise RuntimeError(f"FFmpeg MP3 decoding failed: {message}")
        with wave.open(str(output_path), "rb") as wav_file:
            decoded_samples = np.frombuffer(wav_file.readframes(wav_file.getnframes()), dtype="<i2")
    decoded_samples = decoded_samples.astype(np.float64) / 32768.0

    if decoded_samples.size < samples.size:
        decoded_samples = np.pad(decoded_samples, (0, samples.size - decoded_samples.size))
    return decoded_samples[: samples.size]


def resampling_attack(
    audio: NDArray[np.floating],
    *,
    downsample_factor: int = 2,
    upsample_factor: int | None = None,
) -> FloatArray:
    """Downsample then upsample, returning the original number of samples.

    The paper specifies a down/up-sampling attack but does not state a single
    ratio; the default ratio is two and can be changed through the factors.
    """
    samples = _audio_1d(audio)
    if downsample_factor < 2:
        raise ValueError("downsample_factor must be at least 2.")
    if upsample_factor is None:
        upsample_factor = downsample_factor
    if upsample_factor < 1:
        raise ValueError("upsample_factor must be positive.")
    downsampled = scipy_signal.resample_poly(samples, 1, downsample_factor)
    restored = scipy_signal.resample_poly(downsampled, upsample_factor, 1)
    if restored.size < samples.size:
        restored = np.pad(restored, (0, samples.size - restored.size))
    return restored[: samples.size]


def amplitude_scaling(audio: NDArray[np.floating], scale: float = 0.9) -> FloatArray:
    """Scale waveform amplitude; paper setting is 0.9."""
    samples = _audio_1d(audio)
    if not np.isfinite(scale):
        raise ValueError("scale must be finite.")
    return samples * scale


def median_filter_attack(audio: NDArray[np.floating], kernel_size: int = 3) -> FloatArray:
    """Apply a one-dimensional median filter; paper setting is order/kernel 3."""
    samples = _audio_1d(audio)
    if kernel_size < 1 or kernel_size % 2 == 0:
        raise ValueError("kernel_size must be a positive odd integer.")
    return scipy_signal.medfilt(samples, kernel_size=kernel_size)


def crop_and_replace_with_noise(
    audio: NDArray[np.floating],
    *,
    crop_samples: int = 2000,
    crop_count: int = 5,
    seed: int | None = None,
    noise_std: float | None = None,
) -> FloatArray:
    """Replace random contiguous crops with Gaussian noise.

    If a test signal is shorter than ``crop_samples``, one crop spans the whole
    signal. Crop positions are sampled independently and may overlap when
    there are fewer distinct valid starts than requested crops.
    """
    samples = _audio_1d(audio)
    if crop_samples < 1 or crop_count < 1:
        raise ValueError("crop_samples and crop_count must be positive.")
    if noise_std is not None and (not np.isfinite(noise_std) or noise_std < 0.0):
        raise ValueError("noise_std must be finite and non-negative.")
    rng = np.random.default_rng(seed)
    length = min(crop_samples, samples.size)
    starts = rng.integers(0, samples.size - length + 1, size=crop_count)
    scale = float(np.std(samples)) if noise_std is None else noise_std
    if scale == 0.0:
        scale = 1e-8

    attacked = samples.copy()
    for start in starts:
        end = int(start) + length
        attacked[start:end] = rng.normal(0.0, scale, size=length)
    return attacked


def paper_attack_set(
    sample_rate: int,
    signal_type: SignalType,
    *,
    seed: int = 2026,
    include_mp3: bool = True,
) -> dict[str, Attack]:
    """Create the Section 4.3 attack mapping for music or speech.

    Music gets 12 kHz and 20 kHz low-pass attacks; speech gets a 2 kHz
    low-pass attack. MP3 is included by default and requires pydub/FFmpeg when
    actually called. The resampling ratio is configurable in the direct API;
    the paper does not identify one ratio.
    """
    if sample_rate < 1:
        raise ValueError("sample_rate must be positive.")
    if signal_type not in ("music", "speech"):
        raise ValueError("signal_type must be 'music' or 'speech'.")

    attacks: dict[str, Attack] = {
        "awgn_20db": lambda audio: add_awgn(audio, snr_db=20.0, seed=seed),
        "requantize_16_8_16": requantize_16_to_8_to_16,
        "resampling_x2": lambda audio: resampling_attack(audio, downsample_factor=2),
        "amplitude_scale_0.9": lambda audio: amplitude_scaling(audio, scale=0.9),
        "median_filter_3": lambda audio: median_filter_attack(audio, kernel_size=3),
        "crop_5x2000_noise": lambda audio: crop_and_replace_with_noise(
            audio,
            crop_samples=2000,
            crop_count=5,
            seed=seed,
        ),
    }
    cutoffs = (12000.0, 20000.0) if signal_type == "music" else (2000.0,)
    for cutoff in cutoffs:
        if cutoff >= sample_rate / 2.0:
            raise ValueError(
                f"{cutoff:g} Hz low-pass attack is invalid at sample_rate={sample_rate}; "
                "cutoff must be below Nyquist."
            )
        attacks[f"lowpass_{int(cutoff)}hz"] = (
            lambda audio, cutoff_hz=cutoff: lowpass_filter(audio, sample_rate, cutoff_hz)
        )
    if include_mp3:
        attacks["mp3_64kbps"] = lambda audio: mp3_compress(audio, sample_rate, bitrate="64k")
    return attacks
