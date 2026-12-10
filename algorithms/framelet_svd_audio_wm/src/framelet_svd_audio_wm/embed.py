"""Framelet-SVD audio watermark embedding."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from .framelet import FrameletLevelDetail, framelet_decompose, framelet_reconstruct

FloatArray = NDArray[np.float64]
BitArray = NDArray[np.uint8]
FrameletAnalysis = Callable[[FloatArray, int], Any]
FrameletSynthesis = Callable[[FloatArray, Any, int], NDArray[np.floating[Any]]]

FRAME_LENGTHS = (128, 256, 512, 1024)
MATRIX_SIZE = 4
BITS_PER_FRAME = MATRIX_SIZE * (MATRIX_SIZE - 1)
_NON_DIAGONAL = np.asarray(
    [(row, column) for row in range(MATRIX_SIZE) for column in range(MATRIX_SIZE) if row != column],
    dtype=np.intp,
)


def _validate_frame_parameters(frame_length: int, level: int) -> None:
    if frame_length not in FRAME_LENGTHS:
        raise ValueError(f"frame_length must be one of {FRAME_LENGTHS}; got {frame_length}.")
    if not isinstance(level, int) or isinstance(level, bool) or level < 1:
        raise ValueError("level must be a positive integer.")


def _default_level(frame_length: int) -> int:
    return int(np.log2(frame_length // (MATRIX_SIZE * MATRIX_SIZE)))


def _get_lowpass_and_state(result: Any) -> tuple[FloatArray, Any]:
    if isinstance(result, tuple) and len(result) == 2:
        coefficients, state = result
    else:
        coefficients, state = result, None

    lowpass = np.asarray(coefficients, dtype=np.float64)
    if lowpass.size != MATRIX_SIZE * MATRIX_SIZE:
        raise ValueError(
            "Framelet analysis must return exactly 16 level-j lowpass coefficients "
            f"to form a 4x4 matrix; got {lowpass.size}."
        )
    if not np.all(np.isfinite(lowpass)):
        raise ValueError("Framelet lowpass coefficients must all be finite.")
    return lowpass.reshape(MATRIX_SIZE, MATRIX_SIZE), state


def _default_framelet_analysis(frame: FloatArray, level: int) -> tuple[FloatArray, list[FrameletLevelDetail]]:
    lowpass, details = framelet_decompose(frame, level)
    return lowpass, details


def _default_framelet_synthesis(
    lowpass: FloatArray,
    details: Any,
    frame_length: int,
) -> FloatArray:
    reconstructed = framelet_reconstruct(np.asarray(lowpass, dtype=np.float64), details)
    if reconstructed.shape != (frame_length,):
        raise ValueError(
            "Framelet reconstruction length does not match frame_length "
            f"({reconstructed.size} != {frame_length})."
        )
    return reconstructed


def _npz_path(metadata_path: str | Path) -> Path:
    path = Path(metadata_path)
    return path if path.suffix.lower() == ".npz" else path.with_suffix(".npz")


def embed_audio(
    audio: NDArray[np.floating[Any]],
    watermark_bits: NDArray[np.integer[Any]],
    *,
    alpha: float,
    metadata_path: str | Path,
    framelet_analysis: FrameletAnalysis | None = None,
    framelet_synthesis: FrameletSynthesis | None = None,
    frame_length: int = 1024,
    level: int | None = None,
) -> FloatArray:
    """Embed a cyclic binary watermark in non-overlapping audio frames.

    Each frame carries 12 consecutive watermark bits in row-major non-diagonal
    matrix positions. The bit stream wraps at its end so the watermark repeats
    across the audio, as in the paper's repeated embedding scheme.

    Parameters
    ----------
    audio:
        Mono audio samples. A final incomplete frame is zero-padded for analysis
        and trimmed after synthesis.
    watermark_bits:
        Non-empty one-dimensional sequence containing only 0 and 1.
    alpha:
        Positive embedding scale used in ``S_prime = S + alpha * W``.
    framelet_analysis:
        Optional callable ``analysis(frame, level)`` returning either the 16
        level-j lowpass coefficients or ``(coefficients, state)``. Defaults to
        this package's periodic-boundary Framelet implementation.
    framelet_synthesis:
        Optional callable ``synthesis(modified_lowpass, state, frame_length)``.
        Required only when a custom analysis callable is supplied.
    metadata_path:
        Destination for the non-blind extraction metadata. Data is stored as a
        compressed ``.npz`` archive and can be loaded with ``allow_pickle=False``.
        If the supplied suffix is not ``.npz``, it is replaced.
    frame_length:
        Non-overlapping frame length; supported values are 128, 256, 512, and 1024.
    level:
        Framelet decomposition level. By default it is selected so that the
        built-in transform produces 16 final lowpass coefficients (3, 4, 5, or 6
        for frame lengths 128, 256, 512, or 1024). With custom callbacks, set this
        explicitly if their coefficient layout differs.

    Returns
    -------
    numpy.ndarray
        Watermarked mono audio, with the original sample count.

    Notes
    -----
    Extraction applies Eq. (17) with an explicit epsilon supplied to
    :func:`extract.extract_watermark`. The built-in implementation uses the
    project's three-channel tight-frame filter bank and periodic boundary
    handling. Custom callbacks can be used when matching another verified
    Framelet implementation.
    """
    if frame_length not in FRAME_LENGTHS:
        raise ValueError(f"frame_length must be one of {FRAME_LENGTHS}; got {frame_length}.")
    if level is None:
        level = _default_level(frame_length)
    _validate_frame_parameters(frame_length, level)
    if not np.isfinite(alpha) or alpha <= 0:
        raise ValueError("alpha must be a finite positive number.")
    if (framelet_analysis is None) != (framelet_synthesis is None):
        raise ValueError("Provide both Framelet callbacks or neither.")
    if framelet_analysis is None:
        framelet_analysis = _default_framelet_analysis
        framelet_synthesis = _default_framelet_synthesis

    signal = np.asarray(audio, dtype=np.float64)
    bits_raw = np.asarray(watermark_bits)
    if signal.ndim != 1 or signal.size == 0:
        raise ValueError("audio must be a non-empty one-dimensional mono signal.")
    if not np.all(np.isfinite(signal)):
        raise ValueError("audio samples must all be finite.")
    if bits_raw.ndim != 1 or bits_raw.size == 0:
        raise ValueError("watermark_bits must be a non-empty one-dimensional sequence.")
    if not np.all((bits_raw == 0) | (bits_raw == 1)):
        raise ValueError("watermark_bits may contain only 0 and 1.")
    bits: BitArray = bits_raw.astype(np.uint8, copy=False)

    frame_count = (signal.size + frame_length - 1) // frame_length
    padded_length = frame_count * frame_length
    padded = np.pad(signal, (0, padded_length - signal.size))
    watermarked = np.empty_like(padded)
    saved_u = np.empty((frame_count, MATRIX_SIZE, MATRIX_SIZE), dtype=np.float64)
    saved_v = np.empty_like(saved_u)
    watermark_indices = np.empty((frame_count, BITS_PER_FRAME), dtype=np.int64)

    for frame_index in range(frame_count):
        start = frame_index * frame_length
        frame = padded[start : start + frame_length]
        lowpass, state = _get_lowpass_and_state(framelet_analysis(frame, level))
        left, singular_values, right_transpose = np.linalg.svd(lowpass, full_matrices=True)
        singular_matrix = np.diag(singular_values)

        indices = (frame_index * BITS_PER_FRAME + np.arange(BITS_PER_FRAME)) % bits.size
        watermark_indices[frame_index] = indices
        watermark_matrix = np.zeros((MATRIX_SIZE, MATRIX_SIZE), dtype=np.float64)
        watermark_matrix[_NON_DIAGONAL[:, 0], _NON_DIAGONAL[:, 1]] = bits[indices]

        modified_singular_matrix = singular_matrix + alpha * watermark_matrix
        left_1, _, right_transpose_1 = np.linalg.svd(modified_singular_matrix, full_matrices=True)
        right_1 = right_transpose_1.T
        saved_u[frame_index] = left_1
        saved_v[frame_index] = right_1

        modified_lowpass = left @ modified_singular_matrix @ right_transpose
        reconstructed = np.asarray(
            framelet_synthesis(modified_lowpass.reshape(-1), state, frame_length),
            dtype=np.float64,
        )
        if reconstructed.shape != (frame_length,):
            raise ValueError(
                "Framelet synthesis must return exactly one frame with shape "
                f"({frame_length},); got {reconstructed.shape}."
            )
        if not np.all(np.isfinite(reconstructed)):
            raise ValueError("Framelet synthesis returned non-finite audio samples.")
        watermarked[start : start + frame_length] = reconstructed

    archive_path = _npz_path(metadata_path)
    archive_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        archive_path,
        format_version=np.asarray(1, dtype=np.int64),
        u1=saved_u,
        v1=saved_v,
        watermark_indices=watermark_indices,
        watermark_length=np.asarray(bits.size, dtype=np.int64),
        frame_count=np.asarray(frame_count, dtype=np.int64),
        frame_length=np.asarray(frame_length, dtype=np.int64),
        level=np.asarray(level, dtype=np.int64),
        alpha=np.asarray(alpha, dtype=np.float64),
        original_length=np.asarray(signal.size, dtype=np.int64),
    )
    return watermarked[: signal.size]