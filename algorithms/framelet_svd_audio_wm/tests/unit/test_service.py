import base64
import io
import json

import numpy as np
from scipy.io import wavfile

import service
from src.framelet_svd_audio_wm.extract import extract_watermark


def _wav():
    time = np.arange(8000) / 8000
    data = np.column_stack((0.2 * np.sin(2 * np.pi * 440 * time), 0.1 * np.sin(2 * np.pi * 440 * time)))
    output = io.BytesIO()
    wavfile.write(output, 8000, np.rint(data * 32767).astype(np.int16))
    return output.getvalue()


def _form(audio, **overrides):
    params = {"alpha": 0.05, "frame_length": "128", "payload_bits": 12, "seed": 2026}
    params.update(overrides)
    return {"method_id": "framelet_svd_audio", "parameters": json.dumps(params), "audio": (io.BytesIO(audio), "source.wav")}


def test_service_outputs_real_audio_and_recoverable_metadata(tmp_path):
    client = service.app.test_client()
    response = client.post("/process", data=_form(_wav()), headers={"Origin": "http://127.0.0.1:5173"})
    assert response.status_code == 200
    assert response.headers["Access-Control-Allow-Origin"] == "http://127.0.0.1:5173"
    audio_item, report_item = response.json["artifacts"]
    audio_response = client.get(audio_item["url"])
    report_response = client.get(report_item["url"])
    assert audio_response.status_code == report_response.status_code == 200
    fs, marked = wavfile.read(io.BytesIO(audio_response.data))
    report = report_response.json
    assert fs == 8000
    assert marked.dtype == np.float32
    assert marked.shape == (8000,)
    metadata = tmp_path / "metadata.npz"
    metadata.write_bytes(base64.b64decode(report["metadata_npz_base64"]))
    recovered = extract_watermark(marked, metadata_path=metadata, epsilon=report["epsilon"])
    np.testing.assert_array_equal(recovered, report["payload_bits"])
    assert report["no_attack_ber"] == 0.0
    assert client.get("/files/unknown/report.json").status_code == 404


def test_service_rejects_bad_inputs_and_untrusted_origins():
    client = service.app.test_client()
    assert client.post("/process", data=_form(b"not wav")).status_code == 400
    assert client.post("/process", data=_form(_wav(), alpha=True)).status_code == 400
    assert client.post("/process", data=_form(_wav(), payload_bits=900)).status_code == 400
    assert client.post("/process", data=_form(_wav()), headers={"Origin": "https://example.com"}).status_code == 403
