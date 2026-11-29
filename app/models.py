"""Loads the open models MeriAwaaz runs on, in the background, and reports their state.

Nothing here needs an API key. Every model is downloaded once from Hugging Face into
HF_HOME (a Docker volume) and runs on the CPU:

* speech recognition: faster-whisper (ASR_MODEL, default small.en)
* translation: NLLB-200 distilled 600M (MT_MODEL), English to Hindi, Marathi, Gujarati
* English parsing: spaCy en_core_web_sm (installed in the image)
* voice reader: pitch (no download) or the wav2vec2 classifier (VOICE_READER)
"""

import logging
import os
import threading
import time

import numpy as np

from .voice import VoiceReader

log = logging.getLogger("meriawaaz.models")

ASR_MODEL = os.getenv("ASR_MODEL", "small.en")
MT_MODEL = os.getenv("MT_MODEL", "facebook/nllb-200-distilled-600M")
VOICE_KIND = os.getenv("VOICE_READER", "pitch")
THREADS = int(os.getenv("CPU_THREADS", "0") or 0) or max(1, (os.cpu_count() or 2) - 1)
CACHE = os.path.join(os.getenv("HF_HOME") or os.path.join(os.path.expanduser("~"), ".cache", "huggingface"), "meriawaaz")


class Component:
    def __init__(self, key, label, size, loader):
        self.key, self.label, self.size, self._loader = key, label, size, loader
        self.state, self.detail, self.obj, self.seconds = "waiting", "", None, None
        self._lock = threading.Lock()

    def load(self):
        with self._lock:
            if self.state == "ready":
                return self.obj
            self.state, started = "loading", time.time()
            try:
                self.obj = self._loader()
                self.state, self.detail = "ready", ""
            except Exception as exc:  # reported on screen instead of crashing the app
                log.exception("Loading %s failed", self.key)
                self.state, self.detail = "error", f"{type(exc).__name__}: {exc}"
            self.seconds = round(time.time() - started, 1)
            return self.obj

    def get(self):
        if self.state != "ready":
            raise ModelNotReady(self)
        return self.obj

    def to_dict(self):
        return {"label": self.label, "state": self.state, "detail": self.detail,
                "size": self.size, "seconds": self.seconds}


class ModelNotReady(RuntimeError):
    def __init__(self, component):
        super().__init__(f"{component.label} is {component.state}")
        self.component = component


class Translator:
    """English to Indic translation with NLLB-200. Any model could sit here: HGAST
    corrects the draft afterwards and never needs the model retrained.

    The model runs through CTranslate2 in int8: about 0.6 GB of RAM instead of 2.4 GB,
    and several times faster on a CPU. It is converted once, on first start, from the
    Hugging Face checkpoint (loaded in float16 to keep the peak low) and cached in HF_HOME.
    """

    def __init__(self, model_id):
        import ctranslate2
        from transformers import AutoTokenizer
        self.name = "NLLB-200 (600M)" if "600M" in model_id else model_id.split("/")[-1]
        self.tokenizer = AutoTokenizer.from_pretrained(model_id, src_lang="eng_Latn")
        path = os.path.join(CACHE, model_id.replace("/", "--") + "-ct2-int8")
        if not os.path.exists(os.path.join(path, "model.bin")):
            log.info("Converting %s to CTranslate2 int8 (one time)", model_id)
            from ctranslate2.converters import TransformersConverter
            TransformersConverter(model_id, load_as_float16=True, low_cpu_mem_usage=True).convert(
                path, quantization="int8", force=True)
        self.model = ctranslate2.Translator(path, device="cpu", compute_type="int8", intra_threads=THREADS)
        self.translate("I will call you.", "hin_Deva")   # warm-up, so the first patient does not wait

    def translate(self, text: str, tgt: str) -> str:
        source = self.tokenizer.convert_ids_to_tokens(self.tokenizer.encode(text))
        result = self.model.translate_batch([source], target_prefix=[[tgt]], beam_size=4,
                                            max_decoding_length=256)
        tokens = result[0].hypotheses[0][1:]   # drop the language tag
        return self.tokenizer.decode(self.tokenizer.convert_tokens_to_ids(tokens), skip_special_tokens=True).strip()


class Recognizer:
    def __init__(self, model_id):
        from faster_whisper import WhisperModel
        self.name = f"Whisper {model_id}"
        self.model = WhisperModel(model_id, device="cpu", compute_type="int8", cpu_threads=THREADS)
        self._lock = threading.Lock()

    def transcribe(self, audio: np.ndarray) -> str:
        with self._lock:
            segments, _ = self.model.transcribe(
                audio, language="en", beam_size=5, vad_filter=True,
                initial_prompt="A doctor speaking to a patient.")
            return " ".join(s.text.strip() for s in segments).strip()


def _load_parser():
    from hgast_framework.gender.linguistic_analysis import get_spacy
    get_spacy()("I will call you on Friday.")
    return True


def _load_voice():
    try:
        return VoiceReader(VOICE_KIND).load()
    except Exception:
        log.exception("Neural voice reader unavailable; using the pitch reader")
        return VoiceReader("pitch").load()


parser = Component("parser", "English parser (spaCy)", "12 MB", _load_parser)
voice = Component("voice", "Voice reader", "none" if VOICE_KIND == "pitch" else "1.2 GB", _load_voice)
asr = Component("asr", f"Speech recognition (Whisper {ASR_MODEL})", "about 0.5 GB", lambda: Recognizer(ASR_MODEL))
mt = Component("mt", "Translation (NLLB-200)", "about 2.5 GB", lambda: Translator(MT_MODEL))
ALL = [parser, voice, asr, mt]


def load_all():
    for component in ALL:
        component.load()


def start_background_loading():
    thread = threading.Thread(target=load_all, name="model-loader", daemon=True)
    thread.start()
    return thread
