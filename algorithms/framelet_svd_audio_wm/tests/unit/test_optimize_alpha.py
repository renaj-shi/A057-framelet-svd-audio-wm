import numpy as np
import pytest

from scripts.optimize_alpha import (
    MockQualityEvaluator,
    alpha_from_snr,
    find_alpha_range,
    make_awgn_attack,
    optimize_alpha,
)
from src.framelet_svd_audio_wm.embed import embed_audio
from src.framelet_svd_audio_wm.metrics import snr_db


def _signal_and_bits() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(88)
    signal = rng.normal(scale=0.15, size=256 * 32)
    bits = np.asarray([1, 0, 1, 1, 0, 0, 1, 0, 0, 1, 1, 0], dtype=np.uint8)
    return signal, bits


def test_alpha_from_snr_matches_equation_30() -> None:
    signal = np.asarray([1.0, -2.0, 3.0])
    actual = alpha_from_snr(signal, snr_db=20.0, repetitions=4, watermark_one_count=2)
    expected = np.sqrt(10.0 ** (-2.0) * np.dot(signal, signal) / 8.0)
    assert actual == expected


def test_equation_30_alpha_produces_measured_snr_within_two_db(tmp_path) -> None:
    frame_length = 256
    watermark = np.asarray([1, 0, 1, 1, 0, 0, 1, 0, 0, 1, 1, 0], dtype=np.uint8)
    rng = np.random.default_rng(123)
    audio = rng.normal(scale=0.2, size=frame_length * 8)
    frame_count = audio.size // frame_length
    repetitions = frame_count * 12 // watermark.size
    one_count = int(np.count_nonzero(watermark))
    target_snr_db = 23.0
    alpha = alpha_from_snr(audio, target_snr_db, repetitions, one_count)

    watermarked = embed_audio(
        audio,
        watermark,
        alpha=alpha,
        metadata_path=tmp_path / "alpha-snr.npz",
        frame_length=frame_length,
    )
    measured_snr_db = snr_db(audio, watermarked)

    assert abs(measured_snr_db - target_snr_db) < 2.0


def test_alpha_search_counts_partial_watermark_repetition() -> None:
    rng = np.random.default_rng(42)
    audio = rng.normal(scale=0.15, size=128 * 11)
    watermark = np.r_[np.ones(12, dtype=np.uint8), np.zeros(108, dtype=np.uint8)]

    result = find_alpha_range(
        audio,
        watermark,
        evaluator=MockQualityEvaluator("pesq"),
        metric="pesq",
        sample_rate=8000,
        frame_length=128,
    )

    first = result.observations[0]
    expected = alpha_from_snr(audio, first.snr_db, repetitions=1, watermark_one_count=24)
    assert first.alpha == expected


def test_mock_odg_evaluator_brackets_alpha_interval() -> None:
    signal, bits = _signal_and_bits()
    result = find_alpha_range(
        signal,
        bits,
        evaluator=MockQualityEvaluator("odg"),
        metric="odg",
        sample_rate=16000,
        frame_length=256,
    )

    assert 0.0 < result.alpha1 <= result.alpha2 <= 1.0
    assert any(observation.score <= -1.0 for observation in result.observations)
    assert result.observations[-1].score >= -1e-3


def test_mock_pesq_evaluator_brackets_speech_quality_interval() -> None:
    signal, bits = _signal_and_bits()
    result = find_alpha_range(
        signal,
        bits,
        evaluator=MockQualityEvaluator("pesq"),
        metric="pesq",
        sample_rate=16000,
        frame_length=256,
    )

    assert 0.0 < result.alpha1 <= result.alpha2 <= 1.0
    assert any(observation.score <= 3.5 for observation in result.observations)
    assert result.observations[-1].score >= 4.499


def test_second_stage_averages_attack_bers_and_returns_candidate() -> None:
    signal, bits = _signal_and_bits()
    result = optimize_alpha(
        signal,
        bits,
        alpha1=0.1,
        alpha2=0.2,
        delta=0.05,
        attacks={"identity": lambda audio: audio, "awgn": make_awgn_attack(20.0)},
        epsilon=0.05,
        frame_length=256,
    )

    assert result.alpha_opt in (0.1, 0.15, 0.2)
    assert result.minimum_mean_ber == min(candidate.mean_ber for candidate in result.candidates)
    assert all(set(candidate.ber_by_attack) == {"identity", "awgn"} for candidate in result.candidates)


def test_second_stage_excludes_candidates_outside_quality_bounds(monkeypatch) -> None:
    signal, bits = _signal_and_bits()
    monkeypatch.setattr(
        "scripts.optimize_alpha.embed_audio",
        lambda audio, watermark, *, alpha, **kwargs: np.full_like(audio, alpha),
    )
    monkeypatch.setattr("scripts.optimize_alpha.extract_watermark", lambda *args, **kwargs: bits)

    def quality(marked):
        return 3.0 if marked[0] < 0.14 else 4.0

    result = optimize_alpha(
        signal, bits, alpha1=0.1, alpha2=0.2, delta=0.05,
        attacks={"identity": lambda audio: audio}, epsilon=0.025,
        quality_evaluator=quality, quality_bounds=(3.5, 4.5),
    )

    assert result.alpha_opt == pytest.approx(0.15)
    assert not result.candidates[0].quality_eligible
    assert result.candidates[1].quality_score == 4.0

    with pytest.raises(RuntimeError, match="No alpha candidate satisfied quality bounds"):
        optimize_alpha(
            signal, bits, alpha1=0.1, alpha2=0.2, delta=0.05,
            attacks={"identity": lambda audio: audio}, epsilon=0.025,
            quality_evaluator=lambda marked: 3.0, quality_bounds=(3.5, 4.5),
        )
