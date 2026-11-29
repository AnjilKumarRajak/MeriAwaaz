"""MeriAwaaz web server.

    uvicorn app.main:app --host 0.0.0.0 --port 3000

GET  /                 the voice app
GET  /api/health       model states, languages
POST /api/translate    typed sentence (JSON) -> corrected translation
POST /api/listen       recorded WAV (multipart) -> transcript, voice reading, corrected translation
"""

import io
import logging
import os
import time
import wave
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import models
from .engine import LANGS, UNKNOWN, correct
from .voice import SAMPLE_RATE, VoiceReading

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"), format="%(asctime)s %(name)s %(message)s")
STATIC = Path(__file__).with_name("static")
MAX_SECONDS = 30


@asynccontextmanager
async def lifespan(_app):
    if os.getenv("PRELOAD", "1") != "0":
        models.start_background_loading()
    yield


app = FastAPI(title="MeriAwaaz", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=STATIC), name="static")


@app.exception_handler(models.ModelNotReady)
async def _not_ready(_request, exc: models.ModelNotReady):
    c = exc.component
    message = (f"{c.label} could not load: {c.detail}" if c.state == "error"
               else f"{c.label} is still getting ready (first run downloads {c.size}). Try again in a moment.")
    return JSONResponse(status_code=503, content={"error": message, "component": c.key})


class TranslateRequest(BaseModel):
    text: str = Field(..., max_length=600)
    lang: str = "hi"
    speaker_gender: int = UNKNOWN
    speaker_confidence: float = 1.0
    patient_gender: int = UNKNOWN
    draft: Optional[str] = Field(None, max_length=1200, description="Correct this translation instead of running NLLB")


def _check_lang(lang: str):
    if lang not in LANGS:
        raise HTTPException(400, f"Language must be one of {', '.join(LANGS)}.")


def _gender(value) -> int:
    try:
        value = int(value)
    except (TypeError, ValueError):
        return UNKNOWN
    return value if value in (0, 1) else UNKNOWN


def _translate(text, lang, speaker_gender, speaker_conf, patient_gender, draft=None, speaker_label="your choice"):
    timings = {}
    models.parser.get()
    started = time.perf_counter()
    if draft:
        engine = "your draft"
    else:
        translator = models.mt.get()
        draft, engine = translator.translate(text, LANGS[lang]["nllb"]), translator.name
    timings["translate_ms"] = round((time.perf_counter() - started) * 1000)
    started = time.perf_counter()
    result = correct(text, draft, lang, speaker_gender, speaker_conf, patient_gender, speaker_label).to_dict()
    timings["hgast_ms"] = round((time.perf_counter() - started) * 1000)
    result.update(engine=engine, timings=timings, language=LANGS[lang]["name"], bcp47=LANGS[lang]["bcp47"])
    return result


def _read_wav(data: bytes) -> np.ndarray:
    try:
        with wave.open(io.BytesIO(data)) as wav:
            channels, width, rate = wav.getnchannels(), wav.getsampwidth(), wav.getframerate()
            frames = wav.readframes(wav.getnframes())
    except (wave.Error, EOFError) as exc:
        raise HTTPException(400, f"Send 16-bit PCM WAV audio ({exc}).") from None
    if width != 2:
        raise HTTPException(400, "Send 16-bit PCM WAV audio.")
    audio = np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0
    if channels > 1:
        audio = audio.reshape(-1, channels).mean(axis=1)
    if rate != SAMPLE_RATE:
        n = int(len(audio) * SAMPLE_RATE / rate)
        audio = np.interp(np.linspace(0, len(audio) - 1, n), np.arange(len(audio)), audio).astype(np.float32)
    return audio[: MAX_SECONDS * SAMPLE_RATE]


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/api/health")
def health():
    comps = {c.key: c.to_dict() for c in models.ALL}
    return {
        "ok": True,
        "ready": all(c["state"] == "ready" for c in comps.values()),
        "components": comps,
        "voice_reader": models.voice.obj.label if models.voice.obj else None,
        "languages": {k: {"name": v["name"], "native": v["native"], "bcp47": v["bcp47"]} for k, v in LANGS.items()},
    }


@app.post("/api/translate")
def translate(req: TranslateRequest):
    _check_lang(req.lang)
    text = req.text.strip()
    if not text:
        raise HTTPException(400, "Say or type a sentence first.")
    return _translate(text, req.lang, _gender(req.speaker_gender), req.speaker_confidence,
                      _gender(req.patient_gender), (req.draft or "").strip() or None)


@app.post("/api/listen")
def listen(
    audio: UploadFile = File(...),
    lang: str = Form("hi"),
    patient_gender: int = Form(UNKNOWN),
    speaker_override: int = Form(UNKNOWN),
):
    _check_lang(lang)
    samples = _read_wav(audio.file.read())
    if samples.size < SAMPLE_RATE * 0.4 or float(np.abs(samples).max(initial=0)) < 0.01:
        raise HTTPException(422, "I couldn't hear that. Hold the phone closer and say it again.")

    started = time.perf_counter()
    reading: VoiceReading = models.voice.get().read(samples, SAMPLE_RATE)
    voice_ms = round((time.perf_counter() - started) * 1000)

    started = time.perf_counter()
    transcript = models.asr.get().transcribe(samples)
    asr_ms = round((time.perf_counter() - started) * 1000)
    if not transcript:
        raise HTTPException(422, "I couldn't make out the words. Please say it again.")

    override = _gender(speaker_override)
    speaker, confidence = (override, 1.0) if override != UNKNOWN else (reading.gender, reading.confidence)
    label = "your choice" if override != UNKNOWN else "your voice"
    result = _translate(transcript, lang, speaker, confidence, _gender(patient_gender), speaker_label=label)
    result["voice"] = reading.to_dict()
    result["speaker_source"] = "your choice" if override != UNKNOWN else "your voice"
    result["timings"].update(voice_ms=voice_ms, asr_ms=asr_ms)
    return result
