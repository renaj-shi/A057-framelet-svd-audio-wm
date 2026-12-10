"""Two-stage alpha search for Framelet-SVD audio watermarking.

The default command runs a synthetic end-to-end example with a mock quality
evaluator. Replace the evaluator with a standards-compliant PEAQ/ODG wrapper or
the optional PESQ adapter for real perceptual-quality measurements.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Literal, Protocol

import numpy as np
from numpy.typing import NDArray

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.framelet_svd_audio_wm.embed import BITS_PER_FRAME, embed_audio
from src.framelet_svd_audio_wm.extract import extract_watermark

FloatArray = NDArray[np.float64]
BitArray = NDArray[np.uint8]
QualityMetric = Literal["odg", "pesq"]
Attack = Callable[[FloatArray], FloatArray]


class QualityEvaluator(Protocol):
    """Callable contract for interchangeable ODG/PESQ implementations."""

    def __call__(self, reference: FloatArray, candidate: FloatArray, sample_rate: int) -> float:
        """Return one scalar quality score for a reference/candidate pair."""


@dataclass(frozen=True)
class QualityObservation:
    snr_db: float
    alpha: float
    score: float


@dataclass(frozen=True)
class AlphaRangeResult:
    alpha1: float
    alpha2: float
    observations: tuple[QualityObservation, ...]


@dataclass(frozen=True)
class AlphaCandidateResult:
    alpha: float
    mean_ber: float
    ber_by_attack: dict[str, float]
    quality_score: float | None = None
    quality_eligible: bool = True


@dataclass(frozen=True)
class AlphaOptimizationResult:
    alpha1: float
    alpha2: float
    alpha_opt: float
    minimum_mean_ber: float
    candidates: tuple[AlphaCandidateResult, ...]


@dataclass(frozen=True)
class MockQualityEvaluator:
    """Deterministic mock metric used only to exercise the search workflow.

    It maps measured signal-to-watermark-distortion SNR to an ODG-like or
    PESQ-like scale. It is not a PEAQ/PESQ implementation and must not be used
    to report perceptual-quality results.
    """

    metric: QualityMetric

    def __call__(self, reference: FloatArray, candidate: FloatArray, sample_rate: int) -> float:
        del sample_rate
        ref = np.asarray(reference, dtype=np.float64)
        test = np.asarray(candidate, dtype=np.float64)
        if ref.shape != test.shape:
            raise ValueError("reference and candidate must have the same shape.")
        distortion_energy = float(np.sum((ref - test) ** 2))
        reference_energy = float(np.sum(ref**2))
        if reference_energy <= 0.0:
            raise ValueError("reference signal must have non-zero energy.")
        if distortion_energy <= np.finfo(np.float64).tiny:
            measured_snr = 120.0
        else:
            measured_snr = 10.0 * np.log10(reference_energy / distortion_energy)

        if self.metric == "odg":
            return float(np.clip(-5.0 + 0.25 * measured_snr, -5.0, 0.0))
        return float(np.clip(1.0 + 0.1 * measured_snr, 1.0, 4.5))


def make_pesq_evaluator(mode: Literal["nb", "wb"] = "wb") -> QualityEvaluator:
    """Create an evaluator backed by the optional ``pesq`` package.

    Install the dependency separately (``pip install pesq``). PESQ supports
    8 kHz narrowband and 16 kHz wideband input; callers must pass matching
    sample rates and appropriately prepared speech signals.
    """
    try:
        from pesq import pesq
    except ImportError as error:
        raise RuntimeError("PESQ support requires the optional 'pesq' package.") from error

    def evaluate(reference: FloatArray, candidate: FloatArray, sample_rate: int) -> float:
        if sample_rate not in (8000, 16000):
            raise ValueError("PESQ requires sample_rate=8000 (nb) or 16000 (wb).")
        if mode == "nb" and sample_rate != 8000:
            raise ValueError("PESQ mode 'nb' requires an 8 kHz signal.")
        if mode == "wb" and sample_rate != 16000:
            raise ValueError("PESQ mode 'wb' requires a 16 kHz signal.")
        return float(pesq(sample_rate, reference, candidate, mode))

    return evaluate


def alpha_from_snr(
    signal: NDArray[np.floating],
    snr_db: float,
    repetitions: int,
    watermark_one_count: int,
) -> float:
    """Compute alpha using paper Eq. (30).

    ``repetitions`` is the number of complete watermark repetitions in the
    audio, and ``watermark_one_count`` is K, the number of one bits in one
    watermark. This matches the paper's ``m*K`` disturbance-energy count.
    """
    samples = np.asarray(signal, dtype=np.float64)
    if samples.ndim != 1 or samples.size == 0 or not np.all(np.isfinite(samples)):
        raise ValueError("signal must be a non-empty finite mono array.")
    if not np.isfinite(snr_db):
        raise ValueError("snr_db must be finite.")
    if repetitions < 1 or watermark_one_count < 1:
        raise ValueError("repetitions and watermark_one_count must be positive.")
    energy = float(np.dot(samples, samples))
    if energy <= 0.0:
        raise ValueError("signal energy must be positive.")
    return float(np.sqrt(10.0 ** (-snr_db / 10.0) * energy / (repetitions * watermark_one_count)))


def _as_mono_finite(signal: NDArray[np.floating], name: str) -> FloatArray:
    samples = np.asarray(signal, dtype=np.float64)
    if samples.ndim != 1 or samples.size == 0 or not np.all(np.isfinite(samples)):
        raise ValueError(f"{name} must be a non-empty finite mono array.")
    return samples


def _embedded_one_count(frame_count: int, bits: BitArray) -> int:
    capacity = frame_count * BITS_PER_FRAME
    repetitions, remainder = divmod(capacity, bits.size)
    if repetitions == 0:
        raise ValueError("Audio is too short to embed one complete watermark repetition.")
    return repetitions * int(np.count_nonzero(bits)) + int(np.count_nonzero(bits[:remainder]))


def _evaluate_quality(
    evaluator: QualityEvaluator,
    reference: FloatArray,
    candidate: FloatArray,
    sample_rate: int,
) -> float:
    score = float(evaluator(reference, candidate, sample_rate))
    if not np.isfinite(score):
        raise ValueError("quality evaluator returned a non-finite score.")
    return score


def find_alpha_range(
    signal: NDArray[np.floating],
    watermark_bits: NDArray[np.integer],
    *,
    evaluator: QualityEvaluator,
    metric: QualityMetric,
    sample_rate: int,
    frame_length: int = 1024,
    level: int | None = None,
    start_snr_db: float = 0.0,
    snr_step_db: float = 5.0,
    max_snr_db: float = 100.0,
    max_alpha: float = 1.0,
    quality_tolerance: float = 1e-3,
) -> AlphaRangeResult:
    """Algorithm 2: find the perceptually acceptable ``[alpha1, alpha2]``.

    SNR increases in ``snr_step_db`` increments, so Eq. (30) makes alpha
    decrease. For ODG, ``alpha2`` is the last alpha at ODG <= -1 and ``alpha1``
    is the first alpha with ODG approximately 0. For PESQ, ``alpha2`` is the
    last alpha at PESQ <= 3.5 and ``alpha1`` is the first alpha at PESQ
    approximately 4.5. Values with alpha > max_alpha are skipped because the
    paper constrains alpha to [0, 1].
    """
    host = _as_mono_finite(signal, "signal")
    bits_raw = np.asarray(watermark_bits)
    if bits_raw.ndim != 1 or bits_raw.size == 0 or not np.all((bits_raw == 0) | (bits_raw == 1)):
        raise ValueError("watermark_bits must be a non-empty 1D binary sequence.")
    bits = bits_raw.astype(np.uint8, copy=False)
    one_count = int(np.count_nonzero(bits))
    if one_count == 0:
        raise ValueError("Eq. (30) is undefined when the watermark contains no one bits.")
    if metric not in ("odg", "pesq"):
        raise ValueError("metric must be 'odg' or 'pesq'.")
    if sample_rate < 1:
        raise ValueError("sample_rate must be positive.")
    if snr_step_db <= 0 or max_snr_db <= start_snr_db:
        raise ValueError("Require snr_step_db > 0 and max_snr_db > start_snr_db.")
    if not 0.0 < max_alpha <= 1.0:
        raise ValueError("max_alpha must be in (0, 1].")

    frame_count = (host.size + frame_length - 1) // frame_length
    embedded_ones = _embedded_one_count(frame_count, bits)
    observations: list[QualityObservation] = []
    alpha2: float | None = None
    alpha1: float | None = None
    score = -5.0 if metric == "odg" else 1.0

    snr_db = start_snr_db
    while snr_db < max_snr_db:
        snr_db = min(snr_db + snr_step_db, max_snr_db)
        alpha = alpha_from_snr(host, snr_db, 1, embedded_ones)
        if alpha > max_alpha:
            continue

        with tempfile.TemporaryDirectory(prefix="framelet-alpha-range-") as temp_dir:
            marked = embed_audio(
                host,
                bits,
                alpha=alpha,
                metadata_path=Path(temp_dir) / "metadata.npz",
                frame_length=frame_length,
                level=level,
            )
        score = _evaluate_quality(evaluator, host, marked, sample_rate)
        observations.append(QualityObservation(snr_db=snr_db, alpha=alpha, score=score))

        if metric == "odg":
            if score <= -1.0:
                alpha2 = alpha
            elif score >= -quality_tolerance:
                alpha1 = alpha
                break
        else:
            if score <= 3.5:
                alpha2 = alpha
            if score >= 4.5 - quality_tolerance:
                alpha1 = alpha
                break

    if alpha1 is None or alpha2 is None:
        target = "ODG near 0 after crossing -1" if metric == "odg" else "PESQ 3.5 through 4.5"
        raise RuntimeError(
            f"Could not bracket {target} before max_snr_db={max_snr_db}; "
            f"last score={score:.4g}. Increase max_snr_db or adjust the evaluator."
        )
    if alpha1 > alpha2:
        raise RuntimeError(f"Invalid alpha interval: alpha1={alpha1} > alpha2={alpha2}.")
    return AlphaRangeResult(alpha1=alpha1, alpha2=alpha2, observations=tuple(observations))


def bit_error_rate(reference: BitArray, recovered: NDArray[np.integer]) -> float:
    """Return BER as a fraction in [0, 1]."""
    expected = np.asarray(reference, dtype=np.uint8)
    actual = np.asarray(recovered, dtype=np.uint8)
    if expected.shape != actual.shape:
        raise ValueError("reference and recovered watermark must have the same shape.")
    if expected.size == 0:
        raise ValueError("watermark must not be empty.")
    return float(np.mean(expected != actual))


def optimize_alpha(
    signal: NDArray[np.floating],
    watermark_bits: NDArray[np.integer],
    *,
    alpha1: float,
    alpha2: float,
    delta: float,
    attacks: dict[str, Attack],
    epsilon: float,
    frame_length: int = 1024,
    level: int | None = None,
    quality_evaluator: Callable[[FloatArray], float] | None = None,
    quality_bounds: tuple[float, float] | None = None,
) -> AlphaOptimizationResult:
    """Algorithm 3: choose alpha minimizing mean BER over all attack functions.

    Each attack callable receives one watermarked audio array and must return a
    finite mono array with the same length and frame alignment. If supplied,
    quality_evaluator and quality_bounds restrict selection to candidates whose
    measured score lies within the inclusive bounds.
    """
    host = _as_mono_finite(signal, "signal")
    bits_raw = np.asarray(watermark_bits)
    if bits_raw.ndim != 1 or bits_raw.size == 0 or not np.all((bits_raw == 0) | (bits_raw == 1)):
        raise ValueError("watermark_bits must be a non-empty 1D binary sequence.")
    bits = bits_raw.astype(np.uint8, copy=False)
    if not (np.isfinite(alpha1) and np.isfinite(alpha2) and 0.0 < alpha1 <= alpha2 <= 1.0):
        raise ValueError("Require finite 0 < alpha1 <= alpha2 <= 1.")
    if not np.isfinite(delta) or delta <= 0.0:
        raise ValueError("delta must be finite and positive.")
    if not attacks:
        raise ValueError("At least one named attack function is required.")
    if (quality_evaluator is None) != (quality_bounds is None):
        raise ValueError("Provide both quality_evaluator and quality_bounds, or neither.")
    if quality_bounds is not None and not (
        np.isfinite(quality_bounds[0]) and np.isfinite(quality_bounds[1])
        and quality_bounds[0] <= quality_bounds[1]
    ):
        raise ValueError("quality_bounds must be finite and ordered.")

    candidates = list(np.arange(alpha1, alpha2, delta, dtype=np.float64))
    if not candidates or not np.isclose(candidates[0], alpha1):
        candidates.insert(0, alpha1)
    if not np.isclose(candidates[-1], alpha2):
        candidates.append(alpha2)

    results: list[AlphaCandidateResult] = []
    with tempfile.TemporaryDirectory(prefix="framelet-alpha-opt-") as temp_dir:
        metadata_path = Path(temp_dir) / "metadata.npz"
        for alpha in candidates:
            marked = embed_audio(
                host,
                bits,
                alpha=float(alpha),
                metadata_path=metadata_path,
                frame_length=frame_length,
                level=level,
            )
            quality_score = None if quality_evaluator is None else float(quality_evaluator(marked))
            if quality_score is not None and not np.isfinite(quality_score):
                raise ValueError("quality evaluator returned a non-finite score.")
            quality_eligible = (
                quality_bounds is None
                or (quality_score is not None and quality_bounds[0] <= quality_score <= quality_bounds[1])
            )
            attack_bers: dict[str, float] = {}
            for attack_name, attack in attacks.items():
                attacked = _as_mono_finite(attack(marked.copy()), f"attack '{attack_name}' output")
                if attacked.shape != host.shape:
                    raise ValueError(f"Attack '{attack_name}' changed signal length or alignment.")
                recovered = extract_watermark(
                    attacked,
                    metadata_path=metadata_path,
                    epsilon=epsilon,
                )
                attack_bers[attack_name] = bit_error_rate(bits, recovered)
            mean_ber = float(np.mean(list(attack_bers.values())))
            results.append(
                AlphaCandidateResult(
                    alpha=float(alpha),
                    mean_ber=mean_ber,
                    ber_by_attack=attack_bers,
                    quality_score=quality_score,
                    quality_eligible=quality_eligible,
                )
            )

    eligible = [item for item in results if item.quality_eligible]
    if not eligible:
        raise RuntimeError(
            f"No alpha candidate satisfied quality bounds {quality_bounds}; "
            f"measured scores: {[item.quality_score for item in results]}. "
            "Reduce the alpha search step."
        )
    best = min(eligible, key=lambda item: item.mean_ber)
    return AlphaOptimizationResult(
        alpha1=alpha1,
        alpha2=alpha2,
        alpha_opt=best.alpha,
        minimum_mean_ber=best.mean_ber,
        candidates=tuple(results),
    )


def make_awgn_attack(snr_db: float, seed: int = 1234) -> Attack:
    """Create a deterministic AWGN attack that preserves signal length."""
    if not np.isfinite(snr_db):
        raise ValueError("snr_db must be finite.")

    def attack(signal: FloatArray) -> FloatArray:
        rng = np.random.default_rng(seed)
        x = np.asarray(signal, dtype=np.float64)
        power = float(np.mean(x**2))
        noise_power = power / (10.0 ** (snr_db / 10.0))
        return x + rng.normal(scale=np.sqrt(noise_power), size=x.shape)

    return attack


def _synthetic_example(metric: QualityMetric) -> tuple[FloatArray, BitArray, int]:
    sample_rate = 16000
    frame_length = 256
    frame_count = 32
    rng = np.random.default_rng(2026)
    time = np.arange(frame_length * frame_count) / sample_rate
    audio = (
        0.22 * np.sin(2.0 * np.pi * 440.0 * time)
        + 0.08 * np.sin(2.0 * np.pi * 1300.0 * time)
        + 0.01 * rng.normal(size=time.size)
    ).astype(np.float64)
    bits = np.asarray([1, 0, 1, 1, 0, 0, 1, 0, 0, 1, 1, 0], dtype=np.uint8)
    return audio, bits, sample_rate


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metric", choices=("odg", "pesq"), default="odg")
    parser.add_argument("--frame-length", type=int, choices=(256, 512, 1024), default=256)
    parser.add_argument("--epsilon", type=float, required=True, help="Eq. (17) extraction decision threshold.")
    parser.add_argument("--snr-step-db", type=float, default=5.0)
    parser.add_argument("--delta", type=float, default=0.03)
    parser.add_argument("--max-snr-db", type=float, default=100.0)
    args = parser.parse_args()

    signal, bits, sample_rate = _synthetic_example(args.metric)
    evaluator = MockQualityEvaluator(args.metric)
    interval = find_alpha_range(
        signal,
        bits,
        evaluator=evaluator,
        metric=args.metric,
        sample_rate=sample_rate,
        frame_length=args.frame_length,
        snr_step_db=args.snr_step_db,
        max_snr_db=args.max_snr_db,
    )
    optimized = optimize_alpha(
        signal,
        bits,
        alpha1=interval.alpha1,
        alpha2=interval.alpha2,
        delta=args.delta,
        attacks={
            "identity": lambda audio: audio,
            "awgn_20db": make_awgn_attack(20.0),
        },
        epsilon=args.epsilon,
        frame_length=args.frame_length,
    )
    print(
        json.dumps(
            {
                "metric": args.metric,
                "evaluator": "mock (workflow validation only)",
                "quality_search": asdict(interval),
                "ber_search": asdict(optimized),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()