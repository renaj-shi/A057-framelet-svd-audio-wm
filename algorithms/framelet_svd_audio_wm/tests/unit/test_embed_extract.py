import numpy as np
import pytest

from src.framelet_svd_audio_wm.embed import embed_audio
from src.framelet_svd_audio_wm.extract import extract_watermark
from src.framelet_svd_audio_wm.metrics import bit_error_rate


@pytest.mark.parametrize("frame_length", [128, 256, 512, 1024])
def test_embed_npz_metadata_and_non_blind_extraction(frame_length: int, tmp_path) -> None:
    rng = np.random.default_rng(100 + frame_length)
    audio = rng.normal(scale=0.2, size=frame_length * 4)
    watermark_bits = np.asarray([1, 0, 1, 1, 0, 0, 1, 0, 0, 1, 1, 0], dtype=np.uint8)
    metadata_path = tmp_path / f"metadata-{frame_length}.npz"

    watermarked = embed_audio(
        audio,
        watermark_bits,
        alpha=0.05,
        metadata_path=metadata_path,
        frame_length=frame_length,
    )
    extracted = extract_watermark(watermarked, metadata_path=metadata_path, epsilon=0.025)

    assert watermarked.shape == audio.shape
    np.testing.assert_array_equal(extracted, watermark_bits)
    assert bit_error_rate(watermark_bits, extracted) == 0.0

    with np.load(metadata_path, allow_pickle=False) as metadata:
        expected_frames = audio.size // frame_length
        assert metadata["u1"].shape == (expected_frames, 4, 4)
        assert metadata["v1"].shape == (expected_frames, 4, 4)
        assert metadata["watermark_indices"].shape == (expected_frames, 12)
        assert int(metadata["level"]) == int(np.log2(frame_length // 16))


def test_extraction_uses_epsilon_with_greater_than_or_equal_boundary(tmp_path, monkeypatch) -> None:
    frame_length = 256
    metadata_path = tmp_path / "decision.npz"
    left = np.asarray(
        [[1, 1, 1, 1], [1, -1, 1, -1], [1, 1, -1, -1], [1, -1, -1, 1]],
        dtype=np.float64,
    ) / 2.0
    singular_values = np.ones(4, dtype=np.float64)
    np.savez_compressed(
        metadata_path,
        format_version=np.asarray(1),
        u1=left[None, ...],
        v1=np.eye(4)[None, ...],
        watermark_indices=np.arange(12, dtype=np.int64)[None, ...],
        watermark_length=np.asarray(12),
        frame_count=np.asarray(1),
        frame_length=np.asarray(frame_length),
        level=np.asarray(4),
        alpha=np.asarray(0.05),
        original_length=np.asarray(frame_length),
    )
    monkeypatch.setattr(
        "src.framelet_svd_audio_wm.extract.np.linalg.svd",
        lambda matrix, full_matrices=True: (np.eye(4), singular_values, np.eye(4)),
    )

    recovered = extract_watermark(
        np.zeros(frame_length),
        metadata_path=metadata_path,
        epsilon=0.5,
        framelet_analysis=lambda frame, level: np.zeros(16),
    )

    np.testing.assert_array_equal(recovered, [1, 1, 1, 1, 1, 0, 1, 1, 0, 1, 0, 0])
