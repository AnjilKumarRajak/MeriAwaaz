# MeriAwaaz · मेरी आवाज़

**Speak English to your patient. MeriAwaaz says it in Hindi, Marathi or Gujarati, and gets your gender right.**

Theme: **Healthcare access**. Round 2 prototype for Scaler × Wispr Flow, *India Runs on Voice*.

▶ **Demo video (under 3 min):** https://youtu.be/g6c0Z2Q9Gx8

## Run it with one command

```bash
git clone https://github.com/AnjilKumarRajak/MeriAwaaz.git
cd MeriAwaaz
docker compose up --build
```

Then open **http://localhost:3000**.

- No API keys and no `.env` file are needed. Every model is open and runs on the CPU.
- On first start the app downloads about 3 GB of open models (Whisper small.en and NLLB-200 600M) into a Docker volume. The screen appears right away with a status line, and the mic works once it says **Ready**. That takes a few minutes the first time and seconds after that.
- Use Chrome or Edge on `localhost`, because browsers only open the microphone on `localhost` or `https`. To hear spoken output in all three languages, use **Microsoft Edge**, which has Hindi, Marathi and Gujarati voices. Chrome has Hindi.
- No microphone? Type a sentence or tap one of the sample lines. The same pipeline runs.

## The problem

English verbs carry no gender, but Hindi, Marathi and Gujarati verbs must. Translators fall back on the masculine form they saw most in training. A woman doctor on a teleconsultation says *"I will call you on Friday"*, and the patient, who asked for a woman doctor, hears **"मैं फ़ोन करूँगा"**: a man's words. On SeamlessM4T, about one Hindi sentence in six spoken by a woman comes out male, and about one Gujarati sentence in four. Men's sentences almost never come out female. The clue that fixes it, her voice, is thrown away once speech becomes text.

## One consultation turn, end to end

1. **She taps the mic and speaks English.** No typing, no login.
2. **One recording, two paths.** Whisper turns the speech into text. A voice reader estimates her grammatical gender from the same audio, with a confidence score, and says "not sure" when it cannot tell.
3. **Translate.** NLLB-200 writes Hindi, Marathi or Gujarati. Any translation model can sit here. It is never retrained.
4. **Fix each verb (HGAST).** Every clause gets its own controller:
   - "I" verbs follow her voice;
   - "you" verbs follow the patient (set once per consultation);
   - "my father", "your son", "she" follow that person;
   - plural and ergative clauses are left alone.

   Only the gendered endings are repaired, with whole-word matching (आया→आई, करूँगा→करूँगी, ગયો→ગઈ, आलो→आले).
5. **She is heard as she is.** The app speaks the sentence in the patient's language, highlights the changed words beside the model's raw output, and adds the line to the patient's **advice slip**. The slip is in the patient's own script and can be printed or sent on WhatsApp. If the voice was unclear, the app asks "woman or man?" instead of guessing. One tap on **Wrong gender** fixes the turn and is remembered for the rest of the consultation.

Example: *"My father fell and I brought him here."* The raw model writes "…मैं उन्हें यहाँ ले **आया**" and makes her male. A blanket gender flip would make her father female. MeriAwaaz writes "मेरे पिता गिर गए और मैं उन्हें यहाँ ले **आई**".

## What was built in this hackathon, and what was reused

| Part | Status |
| --- | --- |
| `app/engine.py`: clause-level controllers, patient as controller of "you", whole-word repair with ergative, plural and danda guards, word diff | **new** |
| `app/voice.py`: pitch voice reader with octave-error guard and abstention; optional wav2vec2 | **new** |
| `app/models.py`, `app/main.py`: background model loading, `/api/listen` and `/api/translate` | **new** |
| `app/static/`: the voice-first consultation screen, WAV recorder, advice slip, speech output | **new** |
| `Dockerfile`, `docker-compose.yml`, CI check, `tests/` | **new** |
| `hgast_framework/`: subject tables, dual-control arbitration, Hindi, Marathi and Gujarati gender lexicons | reused from our HGAST research code |

## Settings

All settings are optional. The defaults are in `docker-compose.yml`, and `.env.example` lists the same variables.

| Variable | Default | Meaning |
| --- | --- | --- |
| `ASR_MODEL` | `small.en` | faster-whisper model: `base.en` is faster, `medium.en` is more accurate |
| `MT_MODEL` | `facebook/nllb-200-distilled-600M` | translation model |
| `VOICE_READER` | `pitch` | `wav2vec2` uses the HGAST paper's classifier (1.2 GB download) |
| `PRELOAD` | `1` | load models in the background at start |
| `CPU_THREADS` | `0` | `0` = all cores but one |

## Run without Docker

```bash
python -m venv .venv && . .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install --extra-index-url https://download.pytorch.org/whl/cpu torch==2.5.1
pip install -r requirements-dev.txt
uvicorn app.main:app --port 3000
pytest -q
```

## API

- `POST /api/listen`: multipart `audio` (16-bit WAV), `lang` (`hi`, `mr` or `gu`), `patient_gender` (`1`, `0` or `-1`), `speaker_override`. Returns the transcript, the voice reading, the raw draft, the corrected text, the changed words and each clause's controller.
- `POST /api/translate`: JSON `{text, lang, speaker_gender, patient_gender, draft?}`. Pass `draft` to correct a translation from any other app.
- `GET /api/health`: model states.

## Limits, stated plainly

- Input is English for now. Hinglish and the patient's spoken reply are next.
- The pitch reader is a simple cue. Voices between about 148 and 168 Hz read as "not sure", and the app asks. The voice is used only to choose verb endings and is never stored.
- The lexicons cover the common gendered verb forms, not every form. A clause the engine cannot match is left as the model wrote it and is marked as such.
- Speech output depends on the voices the browser has installed.
