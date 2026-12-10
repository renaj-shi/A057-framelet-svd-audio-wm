"""1D tight-frame Framelet transform utilities.

This module provides a practical 1D implementation of a symmetric tight
framelet with two wavelet generators (three analysis/synthesis filters total),
suited for the paper's lowpass-coefficient embedding pipeline.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class FrameletLevelDetail:
    """Two high-frequency subbands produced at one decomposition level."""

    highpass_1: FloatArray
    highpass_2: FloatArray


def get_selesnick_abdelnour_filters() -> tuple[FloatArray, FloatArray, FloatArray]:
    """Return a symmetric compactly supported tight-frame filter bank.

    The returned filters are a standard 1D tight framelet bank with one scaling
    filter and two wavelet generators:

    - ``h0 = [1, 2, 1] / 4``
    - ``h1 = [-1, 2, -1] / 4``
    - ``h2 = [1, 0, -1] / (2*sqrt(2))``

    They are commonly used in the literature around symmetric compact tight
    framelets with two generators.
    """
    h0 = np.array([0.25, 0.5, 0.25], dtype=np.float64)
    h1 = np.array([-0.25, 0.5, -0.25], dtype=np.float64)
    h2 = np.array([1.0, 0.0, -1.0], dtype=np.float64) / (2.0 * np.sqrt(2.0))
    return h0, h1, h2


def _check_signal_1d(signal: FloatArray) -> FloatArray:
    x = np.asarray(signal, dtype=np.float64)
    if x.ndim != 1 or x.size == 0:
        raise ValueError("signal must be a non-empty 1D array.")
    if not np.all(np.isfinite(x)):
        raise ValueError("signal must contain only finite values.")
    return x


def _analysis_downsample_periodic(signal: FloatArray, filt: FloatArray) -> FloatArray:
    """Periodic-analysis convolution followed by dyadic downsampling."""
    n = signal.size
    if n % 2 != 0:
        raise ValueError("Signal length must be even for one analysis stage.")
    out = np.zeros(n // 2, dtype=np.float64)
    for out_index in range(out.size):
        acc = 0.0
        for tap_index, tap in enumerate(filt):
            acc += tap * signal[(2 * out_index - tap_index) % n]
        out[out_index] = acc
    return out


def _synthesis_upsample_periodic(coeffs: FloatArray, filt: FloatArray, out_length: int) -> FloatArray:
    """Periodic dyadic upsampling followed by synthesis convolution."""
    out = np.zeros(out_length, dtype=np.float64)
    for in_index in range(coeffs.size):
        value = coeffs[in_index]
        for tap_index, tap in enumerate(filt):
            out[(2 * in_index - tap_index) % out_length] += tap * value
    return out


def framelet_decompose(
    signal: FloatArray,
    level: int,
    *,
    filters: tuple[FloatArray, FloatArray, FloatArray] | None = None,
) -> tuple[FloatArray, list[FrameletLevelDetail]]:
    """Multi-level 1D framelet decomposition.

    Parameters
    ----------
    signal:
        Real-valued 1D signal.
    level:
        Decomposition depth. ``len(signal)`` must be divisible by ``2**level``.
    filters:
        Optional custom (h0, h1, h2) analysis/synthesis filters.

    Returns
    -------
    lowpass:
        Final approximation coefficients at level ``level``.
    details:
        A list of highpass pairs for each level from fine to coarse:
        ``details[0]`` is level 1, ``details[-1]`` is level ``level``.

    Notes
    -----
    Coefficients are scaled by ``sqrt(2)`` at every level so the transform is
    numerically Parseval-like: sum of all coefficient energies is close to the
    input signal energy.
    """
    x = _check_signal_1d(signal)
    if not isinstance(level, int) or isinstance(level, bool) or level < 1:
        raise ValueError("level must be a positive integer.")
    if x.size % (2**level) != 0:
        raise ValueError("signal length must be divisible by 2**level.")

    h0, h1, h2 = get_selesnick_abdelnour_filters() if filters is None else filters
    sqrt2 = np.sqrt(2.0)

    current = x
    details: list[FrameletLevelDetail] = []
    for _ in range(level):
        low = sqrt2 * _analysis_downsample_periodic(current, h0)
        high_1 = sqrt2 * _analysis_downsample_periodic(current, h1)
        high_2 = sqrt2 * _analysis_downsample_periodic(current, h2)
        details.append(FrameletLevelDetail(highpass_1=high_1, highpass_2=high_2))
        current = low
    return current, details


def framelet_reconstruct(
    lowpass: FloatArray,
    details: list[FrameletLevelDetail],
    *,
    filters: tuple[FloatArray, FloatArray, FloatArray] | None = None,
) -> FloatArray:
    """Inverse transform for :func:`framelet_decompose`."""
    if not details:
        raise ValueError("details must be a non-empty list of framelet levels.")
    current = _check_signal_1d(lowpass)

    h0, h1, h2 = get_selesnick_abdelnour_filters() if filters is None else filters
    sqrt2 = np.sqrt(2.0)

    for detail in reversed(details):
        high_1 = _check_signal_1d(detail.highpass_1)
        high_2 = _check_signal_1d(detail.highpass_2)
        if high_1.shape != current.shape or high_2.shape != current.shape:
            raise ValueError("All three subbands at one level must share the same length.")

        out_length = current.size * 2
        reconstructed = _synthesis_upsample_periodic(current, h0, out_length)
        reconstructed += _synthesis_upsample_periodic(high_1, h1, out_length)
        reconstructed += _synthesis_upsample_periodic(high_2, h2, out_length)
        current = sqrt2 * reconstructed

    return current


def framelet_parseval_ratio(signal: FloatArray, lowpass: FloatArray, details: list[FrameletLevelDetail]) -> float:
    """Return coefficient-energy to signal-energy ratio.

    For Parseval tight-frame behavior, the ratio should be close to 1.
    """
    x = _check_signal_1d(signal)
    energy_signal = float(np.linalg.norm(x) ** 2)
    if energy_signal == 0.0:
        raise ValueError("signal energy is zero; parseval ratio is undefined.")

    low = _check_signal_1d(lowpass)
    total = float(np.linalg.norm(low) ** 2)
    for detail in details:
        total += float(np.linalg.norm(_check_signal_1d(detail.highpass_1)) ** 2)
        total += float(np.linalg.norm(_check_signal_1d(detail.highpass_2)) ** 2)
    return total / energy_signal


def framelet_reconstruction_relative_error(signal: FloatArray, reconstructed: FloatArray) -> float:
    """Return ||x - x_hat||_2 / ||x||_2."""
    x = _check_signal_1d(signal)
    xr = _check_signal_1d(reconstructed)
    if x.shape != xr.shape:
        raise ValueError("signal and reconstructed must have the same shape.")
    denom = float(np.linalg.norm(x))
    if denom == 0.0:
        raise ValueError("signal norm is zero; relative error is undefined.")
    return float(np.linalg.norm(x - xr) / denom)
