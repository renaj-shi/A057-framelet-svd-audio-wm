import numpy as np

from src.framelet_svd_audio_wm.framelet import (
    framelet_decompose,
    framelet_parseval_ratio,
    framelet_reconstruct,
    framelet_reconstruction_relative_error,
)


def _synthetic_signal(length: int = 1024, seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.linspace(0.0, 1.0, length, endpoint=False)
    signal = (
        0.8 * np.sin(2.0 * np.pi * 5.0 * t)
        + 0.35 * np.sin(2.0 * np.pi * 37.0 * t)
        + 0.2 * np.cos(2.0 * np.pi * 91.0 * t)
        + 0.03 * rng.normal(size=length)
    )
    return signal.astype(np.float64)


def test_framelet_reconstruction_and_parseval_on_synthetic_signal() -> None:
    signal = _synthetic_signal(length=1024, seed=42)
    lowpass, details = framelet_decompose(signal, level=3)
    reconstructed = framelet_reconstruct(lowpass, details)

    rel_error = framelet_reconstruction_relative_error(signal, reconstructed)
    ratio = framelet_parseval_ratio(signal, lowpass, details)

    assert rel_error < 1e-12
    assert abs(ratio - 1.0) < 1e-12
