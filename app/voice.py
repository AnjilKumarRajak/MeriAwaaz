"""Voice reader: estimates the speaker's grammatical gender from the recording.

Two readers share one interface:

* "pitch" (default, no download): median fundamental frequency of the voiced frames,
  mapped to a probability. Adult voices overlap around 145-185 Hz, so readings near
  the middle (about 148-168 Hz) are reported as "not sure" and the app asks.
* "wav2vec2": the HGAST paper's classifier (alefiury/wav2vec2-large-xlsr-53-gender-
  recognition-librispeech, 1.2 GB), used when VOICE_READER=wav2vec2 and torch exists.

The reading is used only to choose verb endings. Audio is never written to disk.
"""

import math
from dataclasses import asdict, dataclass
from typing import Optional

import numpy as np

SAMPLE_RATE = 16000
MIDPOINT_HZ = 158.0     # between typical adult male (85-155 Hz) and female (165-255 Hz) F0
SPREAD_HZ = 6.0         # logistic width: about 148-168 Hz reads as "not sure"
SURE_AT = 0.85          # below this confidence the reader abstains
MIN_VOICED_SECONDS = 0.3


@dataclass
class VoiceReading:
    gender: int                 # 1 female, 0 male, -1 not sure
    confidence: float           # 0.5-1.0
    method: str                 # pitch | wav2vec2 | none
    pitch_hz: Optional[float] = None
    voiced_seconds: float = 0.0
    note: str = ""

    @property
    def sure(self) -> bool:
        return self.gender in (0, 1)

    def to_dict(self):
        data = asdict(self)
        data["sure"] = self.sure
        data["label"] = {1: "woman", 0: "man"}.get(self.gender, "not sure")
        return data


def _frame_pitch(frame: np.ndarray, sr: int, fmin=70.0, fmax=400.0) -> Optional[float]:
    """Autocorrelation pitch for one frame, preferring the shortest strong lag.

    Taking the plain maximum often lands on twice the true period, which would halve
    a woman's pitch into the male range; the shortest lag within 90% of the best peak
    avoids that octave error.
    """
    frame = frame - frame.mean()
    n = len(frame)
    spec = np.fft.rfft(frame * np.hanning(n), 2 * n)
    ac = np.fft.irfft(spec * np.conj(spec))[:n]
    if ac[0] <= 0:
        return None
    ac = ac / ac[0]
    lo, hi = int(sr / fmax), min(int(sr / fmin), n - 2)
    window = ac[lo:hi]
    if window.size == 0:
        return None
    best = float(window.max())
    if best < 0.45:
        return None
    lag = None
    for i in range(1, window.size - 1):
        if window[i] >= 0.9 * best and window[i] >= window[i - 1] and window[i] >= window[i + 1]:
            lag = lo + i
            break
    if lag is None:
        lag = lo + int(window.argmax())
    a, b, c = ac[lag - 1], ac[lag], ac[lag + 1]
    denom = a - 2 * b + c
    shift = 0.5 * (a - c) / denom if denom else 0.0
    return sr / (lag + shift)


def estimate_pitch(audio: np.ndarray, sr: int = SAMPLE_RATE):
    """Returns (median F0 in Hz or None, voiced seconds)."""
    frame, hop = int(0.04 * sr), int(0.01 * sr)
    if audio.size < frame:
        return None, 0.0
    frames = np.lib.stride_tricks.sliding_window_view(audio.astype(np.float64), frame)[::hop]
    rms = np.sqrt((frames ** 2).mean(axis=1))
    loud = rms > max(0.25 * np.percentile(rms, 95), 1e-3)
    pitches = [p for f in frames[loud] if (p := _frame_pitch(f, sr)) is not None]
    voiced = len(pitches) * hop / sr
    if not pitches:
        return None, 0.0
    return float(np.median(pitches)), voiced


def read_pitch(audio: np.ndarray, sr: int = SAMPLE_RATE) -> VoiceReading:
    f0, voiced = estimate_pitch(audio, sr)
    if f0 is None or voiced < MIN_VOICED_SECONDS:
        return VoiceReading(-1, 0.5, "pitch", f0, voiced, "too little clear voice")
    p_female = 1.0 / (1.0 + math.exp(-(f0 - MIDPOINT_HZ) / SPREAD_HZ))
    confidence = max(p_female, 1.0 - p_female)
    gender = (1 if p_female >= 0.5 else 0) if confidence >= SURE_AT else -1
    note = "" if gender != -1 else "pitch in the range shared by men and women"
    return VoiceReading(gender, round(confidence, 3), "pitch", round(f0, 1), round(voiced, 2), note)


class VoiceReader:
    def __init__(self, kind: str = "pitch"):
        self.kind = kind if kind in ("pitch", "wav2vec2") else "pitch"
        self._neural = None

    def load(self):
        if self.kind == "wav2vec2":
            from hgast_framework.gender import speaker_gender
            speaker_gender._load()
            if speaker_gender._gender_model is speaker_gender._FAILED:
                raise RuntimeError("wav2vec2 gender model could not be loaded")
            self._neural = speaker_gender.detect_gender_from_array
        return self

    @property
    def label(self) -> str:
        return "wav2vec2 classifier (HGAST paper)" if self._neural else "pitch reader"

    def read(self, audio: np.ndarray, sr: int = SAMPLE_RATE) -> VoiceReading:
        pitch = read_pitch(audio, sr)
        if self._neural is None:
            return pitch
        gender, score, backend = self._neural(audio, sr)
        return VoiceReading(int(gender), round(float(score), 3), "wav2vec2", pitch.pitch_hz,
                            pitch.voiced_seconds, "" if gender != -1 else "classifier not sure")
