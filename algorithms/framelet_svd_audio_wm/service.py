"""Local HTTP adapter for the Framelet-SVD demonstration."""

from __future__ import annotations

import base64
import io
import json
import math
import tempfile
import threading
import time
import uuid
import warnings
from pathlib import Path

import numpy as np
from flask import Flask, jsonify, request, send_file
from scipy.io import wavfile
from werkzeug.exceptions import RequestEntityTooLarge

from src.framelet_svd_audio_wm.embed import BITS_PER_FRAME, FRAME_LENGTHS, embed_audio
from src.framelet_svd_audio_wm.extract import extract_watermark
from src.framelet_svd_audio_wm.metrics import bit_error_rate, snr_db

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 5 * 1024 * 1024 + 65536
ALLOWED_ORIGINS = {
    f"http://{host}:{port}"
    for host in ("127.0.0.1", "localhost")
    for port in (5173, 4173)
}
RESULT_TTL_SECONDS = 3600
MAX_RESULTS = 16
_results: dict[str, tuple[float, dict[str, tuple[bytes, str]]]] = {}
_lock = threading.Lock()


@app.before_request
def check_origin():
    origin = request.headers.get("Origin")
    if origin and origin not in ALLOWED_ORIGINS:
        return jsonify(error="不允许此网页来源访问本机服务。"), 403
    if request.host.split(":")[0] not in ("127.0.0.1", "localhost"):
        return jsonify(error="本服务仅支持本机访问。"), 403
    return None


@app.after_request
def add_headers(response):
    origin = request.headers.get("Origin")
    if origin in ALLOWED_ORIGINS:
        response.headers["Access-Control-Allow-Origin"] = origin
        response.headers["Vary"] = "Origin"
        response.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
        response.headers["Access-Control-Allow-Headers"] = "Content-Type"
    response.headers["Cache-Control"] = "no-store"
    return response


@app.errorhandler(RequestEntityTooLarge)
def request_too_large(_error):
    return jsonify(error="上传文件过大，WAV 文件不能超过 5 MB。"), 413


def _parameters(raw: str) -> tuple[float, int, int, int]:
    try:
        values = json.loads(raw)
    except json.JSONDecodeError as error:
        raise ValueError("parameters 必须是 JSON 对象。") from error
    if not isinstance(values, dict) or set(values) != {"alpha", "frame_length", "payload_bits", "seed"}:
        raise ValueError("参数必须包含 alpha、frame_length、payload_bits 和 seed。")
    alpha = values["alpha"]
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float)) or not math.isfinite(alpha):
        raise ValueError("alpha 必须是有效数字。")
    if not 0.001 <= alpha <= 0.3:
        raise ValueError("alpha 范围为 0.001–0.3。")
    frame_value = values["frame_length"]
    if not isinstance(frame_value, str) or frame_value not in {str(n) for n in FRAME_LENGTHS}:
        raise ValueError("帧长度必须为 128、256、512 或 1024。")
    payload = values["payload_bits"]
    seed = values["seed"]
    if type(payload) is not int or not 1 <= payload <= 900:
        raise ValueError("水印长度必须为 1–900 的整数。")
    if type(seed) is not int or not 0 <= seed <= 2147483647:
        raise ValueError("种子必须为 0–2147483647 的整数。")
    return float(alpha), int(frame_value), payload, seed


def _decode_audio(data: bytes) -> tuple[int, np.ndarray]:
    if len(data) > 5 * 1024 * 1024:
        raise ValueError("WAV 文件不能超过 5 MB。")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", wavfile.WavFileWarning)
            sample_rate, raw = wavfile.read(io.BytesIO(data))
    except (ValueError, EOFError, OSError, wavfile.WavFileWarning) as error:
        raise ValueError("无法解码 WAV 文件，请使用有效的 PCM 或浮点 WAV。") from error
    if not 8000 <= sample_rate <= 48000:
        raise ValueError("采样率须在 8000–48000 Hz 之间。")
    if raw.ndim not in (1, 2) or (raw.ndim == 2 and raw.shape[1] not in (1, 2)):
        raise ValueError("仅支持单声道或双声道 WAV。")
    if not 0.2 * sample_rate <= raw.shape[0] <= 30 * sample_rate:
        raise ValueError("音频时长须在 0.2–30 秒之间。")
    if raw.dtype == np.uint8:
        samples = (raw.astype(np.float64) - 128.0) / 128.0
    elif np.issubdtype(raw.dtype, np.signedinteger):
        samples = raw.astype(np.float64) / float(-np.iinfo(raw.dtype).min)
    elif np.issubdtype(raw.dtype, np.floating):
        samples = raw.astype(np.float64)
    else:
        raise ValueError("不支持此 WAV 采样格式。")
    if not np.all(np.isfinite(samples)) or np.max(np.abs(samples)) > 1.0:
        raise ValueError("音频采样必须是 [-1, 1] 范围内的有限数值。")
    if samples.ndim == 2:
        samples = samples.mean(axis=1)
    if not np.any(samples):
        raise ValueError("音频不能完全静音。")
    return sample_rate, samples


def _store(files: dict[str, tuple[bytes, str]]) -> str:
    now = time.monotonic()
    with _lock:
        for key in [key for key, (created, _) in _results.items() if now - created >= RESULT_TTL_SECONDS]:
            del _results[key]
        if len(_results) >= MAX_RESULTS:
            raise RuntimeError("服务结果缓存已满，请重启服务后重试。")
        key = uuid.uuid4().hex
        _results[key] = (now, files)
    return key


@app.post("/process")
def process():
    if request.form.get("method_id") != "framelet_svd_audio":
        return jsonify(error="方法 ID 不匹配。"), 400
    upload = request.files.get("audio")
    if upload is None:
        return jsonify(error="请上传 WAV 音频。"), 400
    try:
        alpha, frame_length, payload_size, seed = _parameters(request.form.get("parameters", ""))
        sample_rate, audio = _decode_audio(upload.stream.read(5 * 1024 * 1024 + 1))
        frame_count = (audio.size + frame_length - 1) // frame_length
        if frame_count * BITS_PER_FRAME < payload_size:
            raise ValueError("音频太短，无法容纳完整水印；请减小水印长度或使用更长音频。")
        bits = np.random.default_rng(seed).integers(0, 2, size=payload_size, dtype=np.uint8)
        if not np.any(bits):
            raise ValueError("生成的随机水印全为零；请增加水印长度或更换随机种子。")
        with tempfile.TemporaryDirectory(prefix="framelet-watermark-") as directory:
            metadata = Path(directory) / "metadata.npz"
            marked = embed_audio(audio, bits, alpha=alpha, metadata_path=metadata, frame_length=frame_length)
            marked = marked.astype(np.float32)
            if np.max(np.abs(marked)) > 1.0:
                raise ValueError("水印音频超出播放范围；请降低 alpha 或降低原音频音量后重试。")
            recovered = extract_watermark(marked, metadata_path=metadata, epsilon=alpha / 2)
            report = {
                "algorithm": "Framelet-SVD baseline; fixed alpha, all frames",
                "sample_rate_hz": sample_rate,
                "frame_length": frame_length,
                "alpha": alpha,
                "epsilon": alpha / 2,
                "payload_bits": bits.tolist(),
                "seed": seed,
                "snr_db": snr_db(audio, marked),
                "no_attack_ber": bit_error_rate(bits, recovered),
                "metadata_format": "base64-encoded NPZ; decode and save as metadata.npz",
                "metadata_npz_base64": base64.b64encode(metadata.read_bytes()).decode("ascii"),
                "note": "Non-blind extraction needs this metadata and the watermarked audio. No perceptual metric was measured.",
            }
        wav_buffer = io.BytesIO()
        wavfile.write(wav_buffer, sample_rate, marked)
        key = _store({
            "watermarked.wav": (wav_buffer.getvalue(), "audio/wav"),
            "report.json": (json.dumps(report, ensure_ascii=False, allow_nan=False).encode("utf-8"), "application/json"),
        })
    except ValueError as error:
        return jsonify(error=str(error)), 400
    except RuntimeError as error:
        return jsonify(error=str(error)), 503
    return jsonify(
        message="水印已嵌入；请同时下载音频和非盲提取报告。结果缓存在本机内存中，最多保留一小时。",
        artifacts=[
            {"kind": "audio", "label": "水印音频", "filename": "watermarked.wav", "url": f"/files/{key}/watermarked.wav"},
            {"kind": "json", "label": "指标与非盲提取报告", "filename": "report.json", "url": f"/files/{key}/report.json"},
        ],
    )


@app.get("/files/<key>/<name>")
def get_file(key: str, name: str):
    with _lock:
        result = _results.get(key)
        if result is None or time.monotonic() - result[0] >= RESULT_TTL_SECONDS:
            _results.pop(key, None)
            return jsonify(error="结果不存在或已过期，请重新运行。"), 404
        file = result[1].get(name)
    if file is None:
        return jsonify(error="结果文件不存在。"), 404
    data, mimetype = file
    return send_file(io.BytesIO(data), mimetype=mimetype, download_name=name)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=8765, debug=False)
