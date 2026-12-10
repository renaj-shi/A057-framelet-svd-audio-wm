"""Non-blind extraction for Framelet-SVD audio watermarks."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from .framelet import framelet_decompose
from .embed import (
    BITS_PER_FRAME,
    FRAME_LENGTHS,
    MATRIX_SIZE,
    _NON_DIAGONAL,
    _get_lowpass_and_state,
    _validate_frame_parameters,
)

FrameletAnalysis = Callable[[NDArray[np.float64], int], Any]


def extract_watermark(
    watermarked_audio: NDArray[np.floating[Any]],
    *,
    metadata_path: str | Path,
    epsilon: float,
    framelet_analysis: FrameletAnalysis | None = None,
) -> NDArray[np.uint8]:
    """Extract a binary watermark using the saved embedding-side matrices.

    Parameters
    ----------
    watermarked_audio:
        Mono watermarked audio (optionally attacked), with the same frame
        alignment and sample count as the embedded signal.
    metadata_path:
        ``.npz`` archive created by :func:`embed.embed_audio`; it contains one
        saved U1/V1 pair per embedded frame and the bit-to-frame mapping.
    framelet_analysis:
        Optional callable ``analysis(frame, level)`` returning the 16 level-j
        lowpass coefficients, optionally paired with implementation-specific
        state. Defaults to this package's periodic-boundary Framelet transform.
    epsilon:
        Decision threshold from Eq. (17). Repeated non-diagonal observations
        for a watermark bit are averaged, then decoded as 1 when the average is
        greater than or equal to epsilon, and 0 otherwise.

    Returns
    -------
    numpy.ndarray
        Recovered 1-D ``uint8`` bit sequence in the original watermark order.

    Raises
    ------
    ValueError
        If metadata is incompatible, audio framing differs, or a Framelet
        analysis does not yield exactly 16 lowpass coefficients.
    """
    signal = np.asarray(watermarked_audio, dtype=np.float64)
    if signal.ndim != 1 or signal.size == 0:
        raise ValueError("watermarked_audio must be a non-empty one-dimensional mono signal.")
    if not np.all(np.isfinite(signal)):
        raise ValueError("watermarked_audio samples must all be finite.")
    if framelet_analysis is None:
        framelet_analysis = lambda frame, level: framelet_decompose(frame, level)[0]

    with np.load(Path(metadata_path), allow_pickle=False) as metadata:
        required = {
            "format_version",
            "u1",
            "v1",
            "watermark_indices",
            "watermark_length",
            "frame_count",
            "frame_length",
            "level",
            "alpha",
            "original_length",
        }
        missing = required.difference(metadata.files)
        if missing:
            raise ValueError(f"Metadata archive is missing fields: {sorted(missing)}.")
        if int(metadata["format_version"]) != 1:
            raise ValueError("Unsupported embedding metadata format version.")
        u1 = np.asarray(metadata["u1"], dtype=np.float64)
        v1 = np.asarray(metadata["v1"], dtype=np.float64)
        watermark_indices = np.asarray(metadata["watermark_indices"], dtype=np.int64)
        watermark_length = int(metadata["watermark_length"])
        frame_count = int(metadata["frame_count"])
        frame_length = int(metadata["frame_length"])
        level = int(metadata["level"])
        alpha = float(metadata["alpha"])
        original_length = int(metadata["original_length"])

    _validate_frame_parameters(frame_length, level)
    if not np.isfinite(epsilon):
        raise ValueError("epsilon must be finite.")
    if watermark_length < 1 or alpha <= 0 or not np.isfinite(alpha):
        raise ValueError("Metadata contains invalid watermark length or alpha.")
    if u1.shape != (frame_count, MATRIX_SIZE, MATRIX_SIZE) or v1.shape != u1.shape:
        raise ValueError("Saved U1/V1 arrays have invalid shapes.")
    if watermark_indices.shape != (frame_count, BITS_PER_FRAME):
        raise ValueError("Saved watermark bit mapping has an invalid shape.")
    if np.any(watermark_indices < 0) or np.any(watermark_indices >= watermark_length):
        raise ValueError("Saved watermark bit mapping contains out-of-range indices.")
    if original_length < 1 or (original_length + frame_length - 1) // frame_length != frame_count:
        raise ValueError("Metadata frame count does not match original audio length.")

    padded_length = frame_count * frame_length
    if signal.size != original_length:
        if signal.size == padded_length:
            signal = signal[:original_length]
        else:
            raise ValueError(
                "Audio length must match the embedded sample count "
                f"({original_length}) or padded frame count ({padded_length}); got {signal.size}."
            )
    padded = np.pad(signal, (0, padded_length - signal.size))

    score_sums = np.zeros(watermark_length, dtype=np.float64)
    vote_counts = np.zeros(watermark_length, dtype=np.int64)
    for frame_index in range(frame_count):
        start = frame_index * frame_length
        frame = padded[start : start + frame_length]
        lowpass, _ = _get_lowpass_and_state(framelet_analysis(frame, level))
        _, singular_values, _ = np.linalg.svd(lowpass, full_matrices=True)
        singular_matrix = np.diag(singular_values)
        dw = u1[frame_index] @ singular_matrix @ v1[frame_index].T
        observed_values = dw[_NON_DIAGONAL[:, 0], _NON_DIAGONAL[:, 1]]
        indices = watermark_indices[frame_index]
        np.add.at(score_sums, indices, observed_values)
        np.add.at(vote_counts, indices, 1)

    if np.any(vote_counts == 0):
        raise ValueError("At least one watermark bit was not represented in the audio frames.")
    averaged_scores = score_sums / vote_counts
    return (averaged_scores >= epsilon).astype(np.uint8)