"""Perceptual and bit-error metrics for audio watermark experiments."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from .attacks import Attack
from .extract import extract_watermark

FloatArray = NDArray[np.float64]
BitArray = NDArray[np.uint8]
QualityEvaluator = Callable[[FloatArray, FloatArray, int], float]
Extractor = Callable[..., NDArray[np.integer]]
PesqMode = Literal["nb", "wb"]


def _audio_1d(audio: NDArray[np.floating], name: str) -> FloatArray:
    samples = np.asarray(audio, dtype=np.float64)
    if samples.ndim != 1 or samples.size == 0:
        raise ValueError(f"{name} must be a non-empty mono 1D array.")
    if not np.all(np.isfinite(samples)):
        raise ValueError(f"{name} must contain only finite values.")
    return samples


def _bits_1d(bits: NDArray[np.integer], name: str) -> BitArray:
    array = np.asarray(bits)
    if array.ndim != 1 or array.size == 0 or not np.all((array == 0) | (array == 1)):
        raise ValueError(f"{name} must be a non-empty 1D binary array.")
    return array.astype(np.uint8, copy=False)


def bit_error_rate(reference_bits: NDArray[np.integer], recovered_bits: NDArray[np.integer]) -> float:
    """Compute BER = number of bit errors / total watermark bits (Eq. 32)."""
    reference = _bits_1d(reference_bits, "reference_bits")
    recovered = _bits_1d(recovered_bits, "recovered_bits")
    if reference.shape != recovered.shape:
        raise ValueError(
            "reference_bits and recovered_bits must have the same shape; "
            f"got {reference.shape} and {recovered.shape}."
        )
    return float(np.count_nonzero(np.bitwise_xor(reference, recovered)) / reference.size)


def snr_db(reference: NDArray[np.floating], test: NDArray[np.floating]) -> float:
    """Compute signal-to-noise ratio using Eq. (19), in decibels."""
    original = _audio_1d(reference, "reference")
    compared = _audio_1d(test, "test")
    if original.shape != compared.shape:
        raise ValueError("reference and test signals must have the same shape.")
    signal_energy = float(np.dot(original, original))
    error_energy = float(np.dot(original - compared, original - compared))
    if error_energy == 0.0:
        return float("inf")
    if signal_energy == 0.0:
        return float("-inf")
    return float(10.0 * np.log10(signal_energy / error_energy))


def odg_score(
    reference: NDArray[np.floating],
    test: NDArray[np.floating],
    sample_rate: int,
    *,
    evaluator: QualityEvaluator,
) -> float:
    """Call an injected standards-compliant PEAQ/ODG evaluator.

    The project does not bundle a PEAQ engine. Pass a callable accepting
    ``(reference, test, sample_rate)`` and returning one ODG score.
    """
    original = _audio_1d(reference, "reference")
    compared = _audio_1d(test, "test")
    if original.shape != compared.shape:
        raise ValueError("reference and test signals must have the same shape.")
    if sample_rate < 1:
        raise ValueError("sample_rate must be positive.")
    score = float(evaluator(original, compared, sample_rate))
    if not np.isfinite(score):
        raise ValueError("ODG evaluator returned a non-finite score.")
    return score


def pesq_score(
    reference: NDArray[np.floating],
    test: NDArray[np.floating],
    sample_rate: int,
    *,
    mode: PesqMode | None = None,
) -> float:
    """Compute PESQ using the optional ``pesq`` package.

    ``sample_rate=8000`` selects narrowband (``nb``), and ``16000`` selects
    wideband (``wb``), unless a matching mode is passed explicitly.
    """
    original = _audio_1d(reference, "reference")
    compared = _audio_1d(test, "test")
    if original.shape != compared.shape:
        raise ValueError("reference and test signals must have the same shape.")
    if sample_rate not in (8000, 16000):
        raise ValueError("PESQ requires sample_rate=8000 or 16000.")
    expected_mode: PesqMode = "nb" if sample_rate == 8000 else "wb"
    if mode is None:
        mode = expected_mode
    if mode != expected_mode:
        raise ValueError(f"sample_rate={sample_rate} requires PESQ mode '{expected_mode}'.")
    try:
        from pesq import pesq
    except ImportError as error:
        raise RuntimeError("PESQ calculation requires the optional 'pesq' package.") from error
    return float(pesq(sample_rate, original, compared, mode))


def evaluate_robustness(
    watermarked: NDArray[np.floating],
    watermark_bits: NDArray[np.integer],
    attacks: Mapping[str, Attack],
    *,
    metadata_path: str | Path,
    epsilon: float,
    extractor: Extractor = extract_watermark,
) -> pd.DataFrame:
    """Run named attacks, non-blindly extract each watermark, and tabulate BER.

    Parameters
    ----------
    watermarked:
        Mono watermarked audio before attacks.
    watermark_bits:
        Original one-dimensional binary payload.
    attacks:
        Mapping of attack label to a function accepting audio and returning
        attacked audio. Use :func:`attacks.paper_attack_set` for the paper's
        Section 4.3 attack collection.
    metadata_path:
        NPZ metadata created at embedding time; non-blind extraction requires
        the saved per-frame ``U1`` and ``V1`` matrices.
    epsilon:
        Eq. (17) extraction decision threshold forwarded to the extractor.
    extractor:
        Injectable extractor, primarily for controlled testing. Defaults to
        :func:`extract_watermark`.

    Returns
    -------
    pandas.DataFrame
        One row per attack, with ``Attack``, fractional ``BER``, ``BER (%)``,
        ``Bit errors`` and ``Bits`` columns. The BER fraction follows Eq. (32).
    """
    original_audio = _audio_1d(watermarked, "watermarked")
    expected_bits = _bits_1d(watermark_bits, "watermark_bits")
    if not attacks:
        raise ValueError("attacks must contain at least one named attack.")

    rows: list[dict[str, str | float | int]] = []
    for attack_name, attack in attacks.items():
        if not attack_name:
            raise ValueError("Attack names must be non-empty strings.")
        attacked = _audio_1d(attack(original_audio.copy()), f"attack '{attack_name}' output")
        if attacked.shape != original_audio.shape:
            raise ValueError(f"Attack '{attack_name}' changed signal length or frame alignment.")
        kwargs: dict[str, object] = {"metadata_path": metadata_path, "epsilon": epsilon}
        recovered = extractor(attacked, **kwargs)
        recovered_bits = _bits_1d(recovered, f"recovered bits for '{attack_name}'")
        if recovered_bits.shape != expected_bits.shape:
            raise ValueError(
                f"Extractor returned {recovered_bits.size} bits for attack '{attack_name}', "
                f"expected {expected_bits.size}."
            )
        bit_errors = int(np.count_nonzero(np.bitwise_xor(expected_bits, recovered_bits)))
        rate = bit_errors / expected_bits.size
        rows.append(
            {
                "Attack": attack_name,
                "BER": float(rate),
                "BER (%)": float(100.0 * rate),
                "Bit errors": bit_errors,
                "Bits": int(expected_bits.size),
            }
        )
    return pd.DataFrame(rows, columns=["Attack", "BER", "BER (%)", "Bit errors", "Bits"])
