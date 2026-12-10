"""Run a Framelet-SVD audio watermark experiment from a WAV input file.

Example:
    python experiments/run_experiment.py --dataset data/raw/example.wav \
        --frame-size 256 --payload 12 --signal-type music --alpha-mode fixed

``--payload`` is the number of bits in one cyclic watermark payload (not bps).
The selected frames must have capacity for at least one complete payload.
"""

from __future__ import annotations

import argparse
import importlib
import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy.io import wavfile

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.optimize_alpha import (
    MockQualityEvaluator,
    find_alpha_range,
    make_awgn_attack,
    make_pesq_evaluator,
    optimize_alpha,
)
from src.framelet_svd_audio_wm.attacks import paper_attack_set
from src.framelet_svd_audio_wm.embed import BITS_PER_FRAME, FRAME_LENGTHS, embed_audio
from src.framelet_svd_audio_wm.extract import extract_watermark
from src.framelet_svd_audio_wm.metrics import evaluate_robustness, odg_score, pesq_score, snr_db

FloatArray = NDArray[np.float64]
BitArray = NDArray[np.uint8]


def load_audio(path: str | Path) -> tuple[FloatArray, int]:
    """Load a WAV file as finite mono float64 samples in approximately [-1, 1]."""
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"Dataset audio file does not exist: {source}")
    try:
        sample_rate, raw = wavfile.read(source)
    except (ValueError, OSError) as error:
        raise ValueError(f"Unable to read WAV audio from {source}: {error}") from error

    samples = np.asarray(raw)
    if samples.ndim == 2:
        samples = np.mean(samples.astype(np.float64), axis=1)
    elif samples.ndim != 1:
        raise ValueError(f"Expected mono or stereo WAV, got array shape {samples.shape}.")

    if np.issubdtype(samples.dtype, np.integer):
        limits = np.iinfo(samples.dtype)
        scale = float(max(abs(limits.min), abs(limits.max)))
        samples = samples.astype(np.float64) / scale
    else:
        samples = samples.astype(np.float64)
        peak = float(np.max(np.abs(samples)))
        if peak > 1.0:
            samples = samples / peak
    if samples.size == 0 or not np.all(np.isfinite(samples)):
        raise ValueError("Dataset audio is empty or contains non-finite values.")
    return samples, int(sample_rate)


def frame_signal(audio: FloatArray, frame_size: int) -> tuple[FloatArray, int]:
    """Return zero-padded non-overlapping frames and original sample count."""
    if frame_size not in FRAME_LENGTHS:
        raise ValueError(f"frame_size must be one of {FRAME_LENGTHS}.")
    frame_count = (audio.size + frame_size - 1) // frame_size
    padded = np.pad(audio, (0, frame_count * frame_size - audio.size))
    return padded.reshape(frame_count, frame_size), audio.size


def classify_voiced_frames(frames: FloatArray) -> NDArray[np.bool_]:
    """Classify voiced frames using paper Eqs. (11)-(14), ZCC and Hamming STE."""
    if frames.ndim != 2 or frames.shape[0] == 0:
        raise ValueError("frames must be a non-empty 2D array.")
    length = frames.shape[1]
    hamming = np.hamming(length)
    zcc = np.empty(frames.shape[0], dtype=np.float64)
    ste = np.empty_like(zcc)
    for index, frame in enumerate(frames):
        signs = np.sign(frame)
        previous = np.concatenate(([signs[0]], signs[:-1]))
        zcc[index] = 0.5 * np.sum(np.abs(signs - previous))
        ste[index] = np.sum((frame * hamming) ** 2)

    zcc_threshold = 1.5 * np.mean(zcc) - 0.3 * np.std(zcc)
    ste_threshold = np.mean(ste) / 2.0
    voiced = (zcc <= zcc_threshold) & (ste >= ste_threshold)
    if not np.any(voiced):
        raise ValueError("ZCC/STE classification found no voiced frames in this speech file.")
    return voiced


def make_payload(payload_bits: int, seed: int) -> BitArray:
    """Generate a reproducible random binary payload of the requested bit count."""
    if payload_bits < 1:
        raise ValueError("payload must be a positive number of bits.")
    return np.random.default_rng(seed).integers(0, 2, size=payload_bits, dtype=np.uint8)


def _load_odg_plugin(specification: str):
    """Load a callable specified as ``package.module:function``."""
    if ":" not in specification:
        raise ValueError("ODG plugin must use the format 'package.module:function'.")
    module_name, function_name = specification.split(":", maxsplit=1)
    evaluator = getattr(importlib.import_module(module_name), function_name)
    if not callable(evaluator):
        raise TypeError(f"ODG plugin {specification!r} is not callable.")
    return evaluator


def _expand_voiced_frames(
    original: FloatArray,
    watermarked_compact: FloatArray,
    voiced_mask: NDArray[np.bool_],
    frame_size: int,
) -> FloatArray:
    frames, original_length = frame_signal(original, frame_size)
    compact_frames = np.asarray(watermarked_compact, dtype=np.float64).reshape(-1, frame_size)
    if compact_frames.shape[0] != int(np.count_nonzero(voiced_mask)):
        raise ValueError("Compact watermarked voiced-frame count does not match the voiced mask.")
    result = frames.copy()
    result[voiced_mask] = compact_frames
    return result.reshape(-1)[:original_length]


def _compact_voiced_frames(
    audio: FloatArray,
    voiced_mask: NDArray[np.bool_],
    frame_size: int,
) -> FloatArray:
    frames, _ = frame_signal(audio, frame_size)
    if frames.shape[0] != voiced_mask.size:
        raise ValueError("Attacked audio frame count changed; cannot preserve speech frame alignment.")
    return frames[voiced_mask].reshape(-1).astype(np.float64, copy=False)


def _atomic_write_csv(table: pd.DataFrame, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    table.to_csv(temporary, index=False, encoding="utf-8-sig")
    temporary.replace(destination)


def run_experiment(args: argparse.Namespace) -> tuple[Path, Path]:
    original, sample_rate = load_audio(args.dataset)
    attack_seed = args.seed if args.attack_seed is None else args.attack_seed
    frames, _ = frame_signal(original, args.frame_size)
    voiced_mask: NDArray[np.bool_] | None = None
    host_for_embedding = original
    if args.signal_type == "speech":
        voiced_mask = classify_voiced_frames(frames)
        host_for_embedding = frames[voiced_mask].reshape(-1)
        if args.frame_size / sample_rate < 0.010 or args.frame_size / sample_rate > 0.020:
            logging.warning(
                "Speech frame duration %.1f ms is outside the paper's 10-20 ms voicing-analysis range.",
                1000.0 * args.frame_size / sample_rate,
            )

    payload_bits = make_payload(args.payload, args.seed)
    effective_frame_count = (host_for_embedding.size + args.frame_size - 1) // args.frame_size
    capacity = effective_frame_count * BITS_PER_FRAME
    if capacity < payload_bits.size:
        raise ValueError(
            f"payload={payload_bits.size} bits exceeds the selected-frame capacity "
            f"({capacity} bits); at least one complete payload is required."
        )

    metric = "odg" if args.signal_type == "music" else "pesq"
    if args.quality_evaluator == "pesq":
        if metric != "pesq":
            raise ValueError("The PESQ evaluator is only valid for speech; music uses ODG.")
        evaluator = make_pesq_evaluator(mode="nb" if sample_rate == 8000 else "wb")
    elif args.quality_evaluator == "odg-plugin":
        if metric != "odg":
            raise ValueError("An ODG plugin is only valid for music; speech uses PESQ.")
        if not args.odg_evaluator:
            raise ValueError("--odg-evaluator package.module:function is required for odg-plugin.")
        evaluator = _load_odg_plugin(args.odg_evaluator)
    else:
        evaluator = MockQualityEvaluator(metric)

    if args.alpha_mode == "adaptive":
        def quality_adapter(reference: FloatArray, candidate: FloatArray, fs: int) -> float:
            if voiced_mask is None:
                ref_full, candidate_full = reference, candidate
            else:
                ref_full = original
                candidate_full = _expand_voiced_frames(original, candidate, voiced_mask, args.frame_size)
            if metric == "odg":
                return odg_score(ref_full, candidate_full, fs, evaluator=evaluator)
            if args.quality_evaluator == "mock":
                return evaluator(ref_full, candidate_full, fs)
            return pesq_score(ref_full, candidate_full, fs)

        alpha_interval = find_alpha_range(
            host_for_embedding,
            payload_bits,
            evaluator=quality_adapter,
            metric=metric,
            sample_rate=sample_rate,
            frame_length=args.frame_size,
        )
        attack_set_for_optimization = paper_attack_set(
            sample_rate,
            args.signal_type,
            seed=args.seed,
            include_mp3=not args.skip_mp3,
        )
        if voiced_mask is not None:
            attack_set_for_optimization = {
                name: (
                    lambda compact, attack=attack: _compact_voiced_frames(
                        attack(_expand_voiced_frames(original, compact, voiced_mask, args.frame_size)),
                        voiced_mask,
                        args.frame_size,
                    )
                )
                for name, attack in attack_set_for_optimization.items()
            }
        optimization = optimize_alpha(
            host_for_embedding,
            payload_bits,
            alpha1=alpha_interval.alpha1,
            alpha2=alpha_interval.alpha2,
            delta=args.alpha_delta,
            attacks=attack_set_for_optimization,
            epsilon=args.epsilon,
            frame_length=args.frame_size,
            quality_evaluator=(
                (lambda candidate: quality_adapter(host_for_embedding, candidate, sample_rate))
                if metric == "pesq" else None
            ),
            quality_bounds=(3.5, 4.5) if metric == "pesq" else None,
        )
        alpha = optimization.alpha_opt
        logging.info(
            "Adaptive alpha selected: alpha1=%.8g alpha2=%.8g alpha_opt=%.8g MBER=%.8g",
            alpha_interval.alpha1,
            alpha_interval.alpha2,
            alpha,
            optimization.minimum_mean_ber,
        )
    else:
        alpha_interval = None
        optimization = None
        alpha = args.alpha

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    stem = Path(args.dataset).stem
    result_root = Path(args.results_dir)
    log_dir = result_root / "logs"
    table_dir = result_root / "tables"
    log_dir.mkdir(parents=True, exist_ok=True)
    table_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"{stem}_{args.signal_type}_{run_id}.log"
    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    file_handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    root_logger = logging.getLogger()
    root_logger.addHandler(file_handler)

    try:
        logging.info("Dataset=%s sample_rate=%d samples=%d", args.dataset, sample_rate, original.size)
        logging.info(
            "Signal type=%s frame_size=%d payload_bits=%d alpha_mode=%s alpha=%.8g",
            args.signal_type,
            args.frame_size,
            args.payload,
            args.alpha_mode,
            alpha,
        )
        logging.info("Quality metric=%s evaluator=%s", metric, args.quality_evaluator)
        logging.info(
            "Seed=%d attack_seed=%d epsilon=%.8g skip_mp3=%s",
            args.seed, attack_seed, args.epsilon, args.skip_mp3,
        )

        metadata_path = log_dir / f"{stem}_{args.signal_type}_{run_id}_metadata.npz"
        watermarked_compact = embed_audio(
            host_for_embedding,
            payload_bits,
            alpha=alpha,
            metadata_path=metadata_path,
            frame_length=args.frame_size,
        )
        if voiced_mask is None:
            watermarked = watermarked_compact
            extraction_metadata_path = metadata_path
            extractor = extract_watermark
        else:
            watermarked = _expand_voiced_frames(
                original,
                watermarked_compact,
                voiced_mask,
                args.frame_size,
            )
            extraction_metadata_path = metadata_path

            def speech_extractor(
                attacked_audio: FloatArray,
                *,
                metadata_path: str | Path,
                epsilon: float,
            ) -> BitArray:
                compact_attacked = _compact_voiced_frames(attacked_audio, voiced_mask, args.frame_size)
                return extract_watermark(
                    compact_attacked,
                    metadata_path=metadata_path,
                    epsilon=epsilon,
                )

            extractor = speech_extractor

        if args.save_watermarked:
            audio_dir = result_root / "audio"
            audio_dir.mkdir(parents=True, exist_ok=True)
            audio_path = audio_dir / f"{stem}_{args.signal_type}_{run_id}_watermarked.wav"
            if np.max(np.abs(watermarked)) > 1.0:
                logging.warning("Watermarked WAV exceeds [-1, 1]; playback may clip.")
            wavfile.write(audio_path, sample_rate, watermarked.astype(np.float32))
            logging.info("Watermarked float32 WAV written: %s", audio_path)
            if voiced_mask is not None:
                selection_path = log_dir / f"{stem}_{args.signal_type}_{run_id}_voiced_frames.npz"
                np.savez_compressed(
                    selection_path,
                    voiced_mask=voiced_mask,
                    frame_size=np.asarray(args.frame_size),
                    original_length=np.asarray(original.size),
                )
                logging.info("Speech frame selection written: %s", selection_path)

        quality_score = (
            odg_score(original, watermarked, sample_rate, evaluator=evaluator)
            if metric == "odg"
            else (
                evaluator(original, watermarked, sample_rate)
                if args.quality_evaluator == "mock"
                else pesq_score(original, watermarked, sample_rate)
            )
        )
        measured_snr = snr_db(original, watermarked)
        logging.info("Quality %s=%.8g SNR_dB=%.8g", metric.upper(), quality_score, measured_snr)

        attacks = paper_attack_set(
            sample_rate,
            args.signal_type,
            seed=attack_seed,
            include_mp3=not args.skip_mp3,
        )
        robustness = evaluate_robustness(
            watermarked,
            payload_bits,
            attacks,
            metadata_path=extraction_metadata_path,
            epsilon=args.epsilon,
            extractor=extractor,
        )
        robustness.insert(0, "Dataset", str(args.dataset))
        robustness.insert(1, "Signal type", args.signal_type)
        robustness.insert(2, "Sample rate", sample_rate)
        robustness.insert(3, "Frame size", args.frame_size)
        robustness.insert(4, "Payload bits", args.payload)
        robustness.insert(5, "Alpha mode", args.alpha_mode)
        robustness.insert(6, "Alpha", alpha)
        robustness.insert(7, "SNR (dB)", measured_snr)
        robustness.insert(8, f"{metric.upper()} (mock={args.quality_evaluator == 'mock'})", quality_score)
        robustness.insert(9, "Evaluator", args.quality_evaluator)

        csv_path = table_dir / f"{stem}_{args.signal_type}_{run_id}.csv"
        _atomic_write_csv(robustness, csv_path)
        logging.info("Robustness CSV written: %s", csv_path)
        logging.info("Result summary:\n%s", robustness.to_string(index=False))
        if alpha_interval is not None and optimization is not None:
            logging.info(
                "Alpha search summary: %s",
                json.dumps(
                    {
                        "alpha1": alpha_interval.alpha1,
                        "alpha2": alpha_interval.alpha2,
                        "alpha_opt": optimization.alpha_opt,
                        "mean_ber": optimization.minimum_mean_ber,
                        "quality_observations": [
                            {"snr_db": item.snr_db, "alpha": item.alpha, "score": item.score}
                            for item in alpha_interval.observations
                        ],
                        "candidates": [
                            {
                                "alpha": item.alpha, "mean_ber": item.mean_ber,
                                "ber_by_attack": item.ber_by_attack,
                                "quality_score": item.quality_score,
                                "quality_eligible": item.quality_eligible,
                            }
                            for item in optimization.candidates
                        ],
                    },
                ),
            )
        return csv_path, log_path
    finally:
        root_logger.removeHandler(file_handler)
        file_handler.close()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path, help="Path to a mono/stereo WAV dataset file.")
    parser.add_argument("--frame-size", required=True, type=int, choices=FRAME_LENGTHS)
    parser.add_argument(
        "--payload",
        required=True,
        type=int,
        help="Number of bits in one cyclic payload (must fit in the selected frame capacity).",
    )
    parser.add_argument("--signal-type", required=True, choices=("music", "speech"))
    parser.add_argument("--alpha-mode", required=True, choices=("fixed", "adaptive"))
    parser.add_argument("--alpha", type=float, default=0.05, help="Fixed mode alpha; default 0.05.")
    parser.add_argument("--alpha-delta", type=float, default=0.03, help="Algorithm 3 alpha search step.")
    parser.add_argument("--epsilon", type=float, required=True, help="Eq. (17) extraction decision threshold.")
    parser.add_argument(
        "--quality-evaluator",
        choices=("mock", "pesq", "odg-plugin"),
        default="mock",
        help="mock validates flow only; PESQ is speech-only; odg-plugin loads a PEAQ wrapper.",
    )
    parser.add_argument("--odg-evaluator", help="ODG plugin callable as package.module:function.")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument(
        "--attack-seed", type=int, default=None,
        help="Seed for final attacks; defaults to --seed. Alpha optimization still uses --seed.",
    )
    parser.add_argument("--save-watermarked", action="store_true", help="Save float32 watermarked WAV.")
    parser.add_argument("--results-dir", type=Path, default=PROJECT_ROOT / "results")
    parser.add_argument("--skip-mp3", action="store_true", help="Omit the FFmpeg-based MP3 attack.")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if not 0.0 < args.alpha <= 1.0:
        parser.error("--alpha must be in (0, 1].")
    if args.quality_evaluator == "pesq" and args.signal_type != "speech":
        parser.error("--quality-evaluator pesq requires --signal-type speech.")
    if args.quality_evaluator == "odg-plugin" and args.signal_type != "music":
        parser.error("--quality-evaluator odg-plugin requires --signal-type music.")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        csv_path, log_path = run_experiment(args)
    except (FileNotFoundError, RuntimeError, ValueError, ImportError) as error:
        parser.exit(2, f"error: {error}\n")
    print(f"CSV: {csv_path}")
    print(f"Log: {log_path}")


if __name__ == "__main__":
    main()
