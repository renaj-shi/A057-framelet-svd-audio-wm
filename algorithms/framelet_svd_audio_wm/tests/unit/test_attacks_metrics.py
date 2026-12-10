import shutil

import numpy as np
import pandas as pd
import pytest

from src.framelet_svd_audio_wm.attacks import (
    add_awgn,
    amplitude_scaling,
    crop_and_replace_with_noise,
    lowpass_filter,
    median_filter_attack,
    mp3_compress,
    paper_attack_set,
    requantize_16_to_8_to_16,
    resampling_attack,
)
from src.framelet_svd_audio_wm.embed import embed_audio
from src.framelet_svd_audio_wm.metrics import (
    bit_error_rate,
    evaluate_robustness,
    odg_score,
    snr_db,
)


def test_attack_functions_preserve_length_and_are_deterministic() -> None:
    sample_rate = 48000
    time = np.arange(sample_rate // 2) / sample_rate
    audio = (0.4 * np.sin(2.0 * np.pi * 440.0 * time)).astype(np.float64)

    noisy_a = add_awgn(audio, 20.0, seed=5)
    noisy_b = add_awgn(audio, 20.0, seed=5)
    np.testing.assert_array_equal(noisy_a, noisy_b)
    assert abs(snr_db(audio, noisy_a) - 20.0) < 0.25

    attacked = [
        lowpass_filter(audio, sample_rate, 12000.0),
        requantize_16_to_8_to_16(audio),
        resampling_attack(audio),
        amplitude_scaling(audio, 0.9),
        median_filter_attack(audio, 3),
        crop_and_replace_with_noise(audio, seed=5),
    ]
    assert all(result.shape == audio.shape for result in attacked)
    assert all(np.all(np.isfinite(result)) for result in attacked)
    np.testing.assert_allclose(attacked[3], audio * 0.9)


def test_paper_attack_set_has_signal_type_specific_lowpass_attacks() -> None:
    music = paper_attack_set(48000, "music", include_mp3=False)
    speech = paper_attack_set(16000, "speech", include_mp3=False)
    assert "lowpass_12000hz" in music
    assert "lowpass_20000hz" in music
    assert "lowpass_2000hz" in speech
    assert "awgn_20db" in music
    assert "requantize_16_8_16" in speech


def test_mp3_attack_uses_ffmpeg_and_preserves_sample_alignment() -> None:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        pytest.skip("FFmpeg is not installed.")
    sample_rate = 48000
    time = np.arange(sample_rate // 4) / sample_rate
    audio = 0.4 * np.sin(2.0 * np.pi * 440.0 * time)

    attacked = mp3_compress(audio, sample_rate, bitrate="64k", ffmpeg_path=ffmpeg)

    assert attacked.shape == audio.shape
    assert np.all(np.isfinite(attacked))
    assert snr_db(audio, attacked) < 50.0


def test_ber_snr_and_injected_odg_evaluator() -> None:
    expected = np.asarray([1, 0, 1, 1], dtype=np.uint8)
    recovered = np.asarray([1, 1, 1, 0], dtype=np.uint8)
    assert bit_error_rate(expected, recovered) == 0.5

    reference = np.asarray([1.0, -1.0])
    test = np.asarray([0.9, -0.9])
    assert np.isclose(snr_db(reference, test), 20.0)
    assert odg_score(reference, test, 48000, evaluator=lambda ref, deg, fs: -0.7) == -0.7


def test_evaluate_robustness_returns_dataframe_with_ber(tmp_path) -> None:
    rng = np.random.default_rng(9)
    audio = rng.normal(scale=0.2, size=256 * 4)
    bits = np.asarray([1, 0, 1, 1, 0, 0, 1, 0, 0, 1, 1, 0], dtype=np.uint8)
    metadata_path = tmp_path / "nonblind.npz"
    watermarked = embed_audio(
        audio,
        bits,
        alpha=0.05,
        metadata_path=metadata_path,
        frame_length=256,
    )

    table = evaluate_robustness(
        watermarked,
        bits,
        {"identity": lambda samples: samples},
        metadata_path=metadata_path,
        epsilon=0.025,
    )

    assert isinstance(table, pd.DataFrame)
    assert list(table.columns) == ["Attack", "BER", "BER (%)", "Bit errors", "Bits"]
    assert table.loc[0, "Attack"] == "identity"
    assert table.loc[0, "BER"] == 0.0
    assert table.loc[0, "BER (%)"] == 0.0
