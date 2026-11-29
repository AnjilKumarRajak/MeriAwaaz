import io
import os
import wave

import numpy as np

os.environ["PRELOAD"] = "0"

from fastapi.testclient import TestClient  # noqa: E402

from app import models  # noqa: E402
from app.main import app  # noqa: E402

client = TestClient(app)
models.parser.load()
models.voice.load()


def test_main_screen_needs_no_keys():
    r = client.get("/")
    assert r.status_code == 200 and "MeriAwaaz" in r.text


def test_health_lists_components():
    data = client.get("/api/health").json()
    assert set(data["components"]) == {"parser", "voice", "asr", "mt"}
    assert set(data["languages"]) == {"hi", "mr", "gu"}


def test_translate_corrects_a_supplied_draft():
    r = client.post("/api/translate", json={
        "text": "I will call you on Friday.", "lang": "hi", "speaker_gender": 1,
        "draft": "मैं शुक्रवार को आपको फोन करूँगा।"})
    assert r.status_code == 200
    assert r.json()["text"].endswith("करूँगी।")


def test_translate_without_model_says_it_is_loading():
    if models.mt.state == "ready":
        return
    r = client.post("/api/translate", json={"text": "I will call you.", "lang": "hi"})
    assert r.status_code == 503 and "getting ready" in r.json()["error"]


def test_silent_recording_is_refused_kindly():
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000)
        w.writeframes(np.zeros(16000, dtype="<i2").tobytes())
    r = client.post("/api/listen", files={"audio": ("a.wav", buf.getvalue(), "audio/wav")}, data={"lang": "hi"})
    assert r.status_code == 422 and "couldn't hear" in r.json()["detail"]
