import numpy as np
from scipy.io import wavfile

import experiments.run_experiment as experiment
from experiments.baseline_dwt_svd import (
    dwt_analysis,
    dwt_level_for_frame,
    dwt_synthesis,
    run_dwt_svd_baselines,
)
from experiments.run_experiment import build_parser, run_experiment
from scripts.optimize_alpha import AlphaOptimizationResult, AlphaRangeResult
from src.framelet_svd_audio_wm.extract import extract_watermark


def test_haar_dwt_round_trip_and_baselines_for_supported_frame_lengths(tmp_path) -> None:
    rng = np.random.default_rng(77)
    signal = rng.normal(size=1024)
    low, details = dwt_analysis(signal, level=6)
    restored = dwt_synthesis(low, details, signal.size)
    np.testing.assert_allclose(restored, signal, atol=1e-12)

    watermark = np.asarray([1, 0, 1, 1, 0, 0, 1, 0, 0, 1, 1, 0], dtype=np.uint8)
    audio = rng.normal(scale=0.2, size=1024 * 3)
    results = run_dwt_svd_baselines(audio, watermark, output_dir=tmp_path, epsilon=0.025)
    assert set(results) == {256, 512, 1024}
    assert {length: dwt_level_for_frame(length) for length in results} == {256: 4, 512: 5, 1024: 6}
    for watermarked, recovered in results.values():
        assert watermarked.shape == audio.shape
        np.testing.assert_array_equal(recovered, watermark)


def test_fixed_experiment_writes_robustness_csv_and_log(tmp_path) -> None:
    sample_rate = 48000
    length = 256 * 12
    time = np.arange(length) / sample_rate
    audio = (0.25 * np.sin(2.0 * np.pi * 440.0 * time)).astype(np.float32)
    dataset_path = tmp_path / "synthetic.wav"
    wavfile.write(dataset_path, sample_rate, audio)
    results_dir = tmp_path / "results"
    args = build_parser().parse_args(
        [
            "--dataset",
            str(dataset_path),
            "--frame-size",
            "256",
            "--payload",
            "12",
            "--signal-type",
            "music",
            "--alpha-mode",
            "fixed",
            "--alpha",
            "0.05",
            "--epsilon",
            "0.025",
            "--results-dir",
            str(results_dir),
            "--skip-mp3",
        ]
    )

    csv_path, log_path = run_experiment(args)

    assert csv_path.is_file()
    assert log_path.is_file()
    result = np.genfromtxt(csv_path, delimiter=",", names=True, dtype=None, encoding="utf-8-sig")
    assert result.size == 8


def test_adaptive_alpha_experiment_runs_with_mock_evaluator(tmp_path) -> None:
    sample_rate = 48000
    length = 256 * 12
    time = np.arange(length) / sample_rate
    audio = (0.25 * np.sin(2.0 * np.pi * 440.0 * time)).astype(np.float32)
    dataset_path = tmp_path / "adaptive.wav"
    wavfile.write(dataset_path, sample_rate, audio)
    args = build_parser().parse_args(
        [
            "--dataset",
            str(dataset_path),
            "--frame-size",
            "256",
            "--payload",
            "12",
            "--signal-type",
            "music",
            "--alpha-mode",
            "adaptive",
            "--alpha-delta",
            "0.5",
            "--epsilon",
            "0.025",
            "--results-dir",
            str(tmp_path / "adaptive-results"),
            "--skip-mp3",
        ]
    )

    csv_path, log_path = run_experiment(args)

    assert csv_path.is_file()
    assert log_path.is_file()


def test_speech_experiment_embeds_only_voiced_frames(tmp_path) -> None:
    sample_rate = 16000
    frame_size = 256
    rng = np.random.default_rng(19)
    frames = np.empty((32, frame_size), dtype=np.float32)
    time = np.arange(frame_size) / sample_rate
    for frame_index in range(frames.shape[0]):
        if frame_index % 2 == 0:
            frames[frame_index] = 0.2 * np.sin(2.0 * np.pi * 440.0 * time)
        else:
            frames[frame_index] = 0.02 * rng.normal(size=frame_size)
    dataset_path = tmp_path / "speech.wav"
    wavfile.write(dataset_path, sample_rate, frames.reshape(-1))
    args = build_parser().parse_args(
        [
            "--dataset",
            str(dataset_path),
            "--frame-size",
            str(frame_size),
            "--payload",
            "12",
            "--signal-type",
            "speech",
            "--epsilon",
            "0.025",
            "--alpha-mode",
            "fixed",
            "--results-dir",
            str(tmp_path / "speech-results"),
            "--skip-mp3",
            "--save-watermarked",
        ]
    )

    csv_path, log_path = run_experiment(args)

    assert csv_path.is_file()
    assert log_path.is_file()
    result = np.genfromtxt(csv_path, delimiter=",", names=True, dtype=None, encoding="utf-8-sig")
    assert result.size == 7
    wav_path, = (args.results_dir / "audio").glob("*_watermarked.wav")
    selection_path, = (args.results_dir / "logs").glob("*_voiced_frames.npz")
    metadata_path, = (args.results_dir / "logs").glob("*_metadata.npz")
    saved_rate, saved_audio = wavfile.read(wav_path)
    assert saved_rate == sample_rate
    assert saved_audio.dtype == np.float32
    assert saved_audio.shape == frames.reshape(-1).shape
    with np.load(selection_path) as selection:
        compact = experiment._compact_voiced_frames(
            saved_audio, selection["voiced_mask"], int(selection["frame_size"]),
        )
    recovered = extract_watermark(compact, metadata_path=metadata_path, epsilon=0.025)
    np.testing.assert_array_equal(recovered, experiment.make_payload(12, args.seed))


def test_adaptive_speech_attacks_use_full_audio_timeline(tmp_path, monkeypatch) -> None:
    frame_size = 128
    sample_rate = 8000
    time = np.arange(frame_size) / sample_rate
    voiced = (0.2 * np.sin(2.0 * np.pi * 440.0 * time)).astype(np.float32)
    frames = np.asarray([voiced if i % 2 == 0 else np.zeros(frame_size) for i in range(32)])
    dataset_path = tmp_path / "speech.wav"
    wavfile.write(dataset_path, sample_rate, frames.reshape(-1))
    args = build_parser().parse_args([
        "--dataset", str(dataset_path), "--frame-size", "128", "--payload", "120",
        "--signal-type", "speech", "--alpha-mode", "adaptive", "--epsilon", "0.025",
        "--results-dir", str(tmp_path / "results"), "--skip-mp3", "--attack-seed", "1234",
    ])
    attack_lengths = []
    attack_seeds = []

    def attack(audio):
        attack_lengths.append(audio.size)
        return audio

    def fake_optimize(signal, bits, *, attacks, **kwargs):
        assert signal.size < frames.size
        assert attacks["identity"](signal).shape == signal.shape
        return AlphaOptimizationResult(0.05, 0.05, 0.05, 0.0, ())

    def attack_set(*args, seed, **kwargs):
        attack_seeds.append(seed)
        return {"identity": attack}

    monkeypatch.setattr(experiment, "paper_attack_set", attack_set)
    monkeypatch.setattr(experiment, "classify_voiced_frames", lambda frames: np.arange(len(frames)) % 2 == 0)
    monkeypatch.setattr(experiment, "find_alpha_range", lambda *args, **kwargs: AlphaRangeResult(0.05, 0.05, ()))
    monkeypatch.setattr(experiment, "optimize_alpha", fake_optimize)

    csv_path, _ = run_experiment(args)

    assert csv_path.is_file()
    assert attack_lengths == [frames.size, frames.size]
    assert attack_seeds == [2026, 1234]
