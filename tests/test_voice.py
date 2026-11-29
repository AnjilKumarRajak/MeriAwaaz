import numpy as np

from app.voice import SAMPLE_RATE, read_pitch


def voiced(f0, seconds=1.2):
    """A buzzy vowel-like tone: harmonics of f0 with a slow vibrato."""
    t = np.arange(int(seconds * SAMPLE_RATE)) / SAMPLE_RATE
    phase = 2 * np.pi * f0 * t + 0.3 * np.sin(2 * np.pi * 5 * t)
    wave = sum(np.sin(k * phase) / k for k in range(1, 8))
    return (0.3 * wave / np.abs(wave).max()).astype(np.float32)


def test_high_voice_reads_as_woman():
    r = read_pitch(voiced(215))
    assert r.gender == 1 and r.confidence > 0.9 and abs(r.pitch_hz - 215) < 8


def test_low_voice_reads_as_man():
    r = read_pitch(voiced(110))
    assert r.gender == 0 and abs(r.pitch_hz - 110) < 6


def test_middle_pitch_abstains():
    assert read_pitch(voiced(165)).gender == -1


def test_silence_abstains():
    assert read_pitch(np.zeros(SAMPLE_RATE, dtype=np.float32)).gender == -1
