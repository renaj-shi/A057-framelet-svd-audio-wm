"""DWT-SVD comparison baseline with Al-Haj-style fixed scaling.

This is a reproducible project baseline, not a claim of bit-exact reproduction
of Al-Haj (2014). The accessible paper material does not expose enough method
details to verify the exact subband, block construction, and decision rule.
This implementation uses a multilevel Haar DWT approximation subband, arranged
as the 4x4 block expected by the project embed/extract pipeline, and fixed
alpha=0.05. Confirm the source paper's exact details before reporting it as an
exact Al-Haj reproduction.
"""

from __future__ import annotations

import argparse
import csv
from collections.abc import Sequence
import sys
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.io import wavfile

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.framelet_svd_audio_wm.embed import FRAME_LENGTHS, embed_audio
from src.framelet_svd_audio_wm.extract import extract_watermark
from src.framelet_svd_audio_wm.metrics import bit_error_rate, snr_db

FloatArray = NDArray[np.float64]
BASELINE_ALPHA = 0.05
BASELINE_FRAME_LENGTHS = (256, 512, 1024)


def _validate_frame_length(frame_length: int) -> None:
    if frame_length not in FRAME_LENGTHS:
        raise ValueError(f"frame_length must be one of {FRAME_LENGTHS}; got {frame_length}.")


def dwt_level_for_frame(frame_length: int) -> int:
    """Choose the Haar DWT depth that yields 16 final approximation values."""
    _validate_frame_length(frame_length)
    return int(np.log2(frame_length // 16))


def dwt_analysis(frame: FloatArray, level: int) -> tuple[FloatArray, list[FloatArray]]:
    """Multilevel orthonormal Haar analysis returning lowpass and details."""
    current = np.asarray(frame, dtype=np.float64)
    if current.ndim != 1 or current.size == 0 or not np.all(np.isfinite(current)):
        raise ValueError("frame must be a non-empty finite mono array.")
    if level < 1 or current.size % (2**level) != 0:
        raise ValueError("level must be positive and divide the frame dyadically.")

    details: list[FloatArray] = []
    root_two = np.sqrt(2.0)
    for _ in range(level):
        even = current[0::2]
        odd = current[1::2]
        current, detail = (even + odd) / root_two, (even - odd) / root_two
        details.append(detail)
    return current, details


def dwt_synthesis(lowpass: FloatArray, details: Any, frame_length: int) -> FloatArray:
    """Inverse orthonormal Haar transform using saved detail subbands."""
    current = np.asarray(lowpass, dtype=np.float64)
    if current.ndim != 1 or not np.all(np.isfinite(current)):
        raise ValueError("lowpass must be a finite 1D array.")
    if not isinstance(details, (list, tuple)) or not details:
        raise ValueError("details must contain the DWT detail arrays.")
    root_two = np.sqrt(2.0)
    for detail in reversed(details):
        high = np.asarray(detail, dtype=np.float64)
        if high.shape != current.shape:
            raise ValueError("Haar lowpass and detail arrays must have equal lengths per level.")
        even = (current + high) / root_two
        odd = (current - high) / root_two
        reconstructed = np.empty(even.size * 2, dtype=np.float64)
        reconstructed[0::2] = even
        reconstructed[1::2] = odd
        current = reconstructed
    if current.shape != (frame_length,):
        raise ValueError(f"DWT synthesis returned {current.size} samples; expected {frame_length}.")
    return current


def embed_dwt_svd(
    audio: NDArray[np.floating],
    watermark_bits: NDArray[np.integer],
    *,
    metadata_path: str | Path,
    frame_length: int = 1024,
    alpha: float = BASELINE_ALPHA,
) -> FloatArray:
    """Embed using the project's DWT-SVD baseline and default alpha 0.05."""
    level = dwt_level_for_frame(frame_length)
    return embed_audio(
        audio,
        watermark_bits,
        alpha=alpha,
        metadata_path=metadata_path,
        framelet_analysis=dwt_analysis,
        framelet_synthesis=dwt_synthesis,
        frame_length=frame_length,
        level=level,
    )


def extract_dwt_svd(
    watermarked_audio: NDArray[np.floating],
    *,
    metadata_path: str | Path,
    epsilon: float,
) -> NDArray[np.uint8]:
    """Non-blind extraction using the baseline's saved U1/V1 matrices."""
    return extract_watermark(
        watermarked_audio,
        metadata_path=metadata_path,
        framelet_analysis=lambda frame, level: dwt_analysis(frame, level)[0],
        epsilon=epsilon,
    )


def run_dwt_svd_baselines(
    audio: NDArray[np.floating],
    watermark_bits: NDArray[np.integer],
    *,
    output_dir: str | Path,
    epsilon: float,
    frame_lengths: Sequence[int] = BASELINE_FRAME_LENGTHS,
) -> dict[int, tuple[FloatArray, NDArray[np.uint8]]]:
    """Run baseline embedding/extraction for each requested frame length.

    Returns ``frame_length -> (watermarked_audio, recovered_bits)`` and writes
    one NPZ non-blind extraction metadata file per frame size.
    """
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    results: dict[int, tuple[FloatArray, NDArray[np.uint8]]] = {}
    for frame_length in frame_lengths:
        _validate_frame_length(frame_length)
        metadata_path = destination / f"dwt_svd_{frame_length}.npz"
        watermarked = embed_dwt_svd(
            audio,
            watermark_bits,
            metadata_path=metadata_path,
            frame_length=frame_length,
        )
        recovered = extract_dwt_svd(watermarked, metadata_path=metadata_path, epsilon=epsilon)
        results[frame_length] = (watermarked, recovered)
    return results


def _read_wav(path: Path) -> tuple[FloatArray, int, np.dtype[Any]]:
    sample_rate, raw = wavfile.read(path)
    samples = np.asarray(raw)
    original_dtype = samples.dtype
    if samples.ndim == 2:
        samples = samples.astype(np.float64).mean(axis=1)
    elif samples.ndim != 1:
        raise ValueError(f"Expected mono or stereo WAV, got shape {samples.shape}.")
    if np.issubdtype(original_dtype, np.integer):
        limits = np.iinfo(original_dtype)
        samples = samples.astype(np.float64) / float(max(abs(limits.min), abs(limits.max)))
    else:
        samples = samples.astype(np.float64)
        peak = float(np.max(np.abs(samples)))
        if peak > 1.0:
            samples /= peak
    if samples.size == 0 or not np.all(np.isfinite(samples)):
        raise ValueError("WAV input is empty or contains non-finite samples.")
    return samples, int(sample_rate), original_dtype


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path, help="Input WAV file.")
    parser.add_argument("--frame-size", required=True, type=int, choices=BASELINE_FRAME_LENGTHS)
    parser.add_argument("--payload", required=True, type=int, help="Number of bits in the cyclic watermark.")
    parser.add_argument("--epsilon", required=True, type=float, help="Eq. (17) extraction decision threshold.")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--results-dir", type=Path, default=PROJECT_ROOT / "results")
    args = parser.parse_args()

    if not args.dataset.is_file():
        parser.error(f"Dataset file does not exist: {args.dataset}")
    if args.payload < 1:
        parser.error("--payload must be a positive number of bits.")
    audio, sample_rate, _ = _read_wav(args.dataset)
    payload = np.random.default_rng(args.seed).integers(0, 2, size=args.payload, dtype=np.uint8)

    output_dir = args.results_dir / "baseline_dwt_svd"
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = args.dataset.stem
    metadata_path = output_dir / f"{stem}_{args.frame_size}.npz"
    watermarked = embed_dwt_svd(
        audio,
        payload,
        metadata_path=metadata_path,
        frame_length=args.frame_size,
    )
    recovered = extract_dwt_svd(watermarked, metadata_path=metadata_path, epsilon=args.epsilon)
    ber = bit_error_rate(payload, recovered)
    measured_snr = snr_db(audio, watermarked)

    wav_path = output_dir / f"{stem}_{args.frame_size}_watermarked.wav"
    wavfile.write(wav_path, sample_rate, np.rint(np.clip(watermarked, -1.0, 1.0) * 32767).astype(np.int16))
    csv_path = output_dir / f"{stem}_{args.frame_size}_summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8-sig") as csv_file:
        writer = csv.DictWriter(
            csv_file,
            fieldnames=("dataset", "sample_rate", "frame_size", "alpha", "payload_bits", "BER", "SNR_dB"),
        )
        writer.writeheader()
        writer.writerow(
            {
                "dataset": str(args.dataset),
                "sample_rate": sample_rate,
                "frame_size": args.frame_size,
                "alpha": BASELINE_ALPHA,
                "payload_bits": args.payload,
                "BER": ber,
                "SNR_dB": measured_snr,
            }
        )
    print(f"Watermarked WAV: {wav_path}")
    print(f"Metadata NPZ: {metadata_path}")
    print(f"Summary CSV: {csv_path}")


if __name__ == "__main__":
    main()
