"use strict";
// MeriAwaaz client: records 16 kHz WAV, sends it to /api/listen, shows the corrected
// translation, speaks it aloud and keeps the patient's advice slip.

const $ = (sel, el = document) => el.querySelector(sel);
const store = {
  get(key, fallback) { try { const v = localStorage.getItem("meriawaaz." + key); return v === null ? fallback : v; } catch { return fallback; } },
  set(key, value) { try { localStorage.setItem("meriawaaz." + key, String(value)); } catch { /* private mode */ } },
};

const LANG_NAMES = { hi: "Hindi", mr: "Marathi", gu: "Gujarati" };
const BCP47 = { hi: "hi-IN", mr: "mr-IN", gu: "gu-IN" };
const SAMPLES = [
  "I will call you on Friday.",
  "I was worried, but your baby is fine now.",
  "Your husband called me and I came at once.",
  "I am going to write you a prescription.",
  "You came on time, so I will see you first.",
];

const state = {
  lang: store.get("lang", "hi"),
  patient: Number(store.get("patient", 1)),
  speaker: Number(store.get("speaker", -1)),   // -1: the voice decides
  slip: [],
  turns: new Map(),
  recording: null,
  busy: false,
  ready: false,
  nextId: 1,
};

const mic = $("#mic");

// ------------------------------------------------------------------ helpers

function el(tag, props = {}, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(props)) {
    if (k === "class") node.className = v;
    else if (k === "text") node.textContent = v;
    else if (k.startsWith("on")) node.addEventListener(k.slice(2), v);
    else node.setAttribute(k, v);
  }
  for (const child of children.flat()) {
    if (child !== null && child !== undefined) node.append(child);
  }
  return node;
}

let toastTimer;
function toast(message, ms = 4200) {
  const t = $("#toast");
  t.textContent = message;
  t.classList.add("show");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => t.classList.remove("show"), ms);
}

function hint(text) { $("#micHint").textContent = text; }

function setBusy(busy, text) {
  state.busy = busy;
  mic.classList.toggle("busy", busy);
  mic.disabled = busy;
  hint(busy ? text : "Tap and speak in English");
}

function setStatus(text, kind = "") {
  const s = $("#status");
  s.textContent = text;
  s.className = "status " + kind;
}

async function api(path, options) {
  const res = await fetch(path, options);
  let data = {};
  try { data = await res.json(); } catch { /* empty body */ }
  if (!res.ok) throw new Error(data.error || (typeof data.detail === "string" ? data.detail : "Something went wrong. Please try again."));
  return data;
}

// ------------------------------------------------------------------ setup chips

function bindChips(groupId, attr, key, onChange) {
  const group = $("#" + groupId);
  const sync = () => group.querySelectorAll(".chip").forEach((c) =>
    c.setAttribute("aria-pressed", String(c.dataset[attr] === String(state[key]))));
  group.addEventListener("click", (e) => {
    const chip = e.target.closest(".chip");
    if (!chip) return;
    state[key] = attr === "lang" ? chip.dataset.lang : Number(chip.dataset[attr]);
    store.set(key, state[key]);
    sync();
    if (onChange) onChange();
  });
  sync();
  return sync;
}

bindChips("langChips", "lang", "lang", renderSlip);
bindChips("patientChips", "g", "patient");
const syncSpeaker = bindChips("speakerChips", "g", "speaker");

// ------------------------------------------------------------------ health

async function pollHealth() {
  try {
    const h = await api("/api/health");
    const comps = Object.values(h.components);
    const failed = comps.find((c) => c.state === "error");
    state.ready = h.ready;
    if (h.ready) {
      setStatus(`Ready · open models on this machine · no API keys · ${h.voice_reader}`, "ready");
      return;
    }
    if (failed) setStatus(`${failed.label} failed: ${failed.detail}`, "error");
    else {
      const next = comps.find((c) => c.state !== "ready");
      const size = next.size && next.size !== "none" ? ` (first run downloads ${next.size})` : "";
      setStatus(`Getting ready: ${next.label}${size}…`);
    }
  } catch {
    setStatus("Server not reachable", "error");
  }
  setTimeout(pollHealth, 2000);
}

// ------------------------------------------------------------------ recording

function downsample(input, fromRate, toRate) {
  if (fromRate === toRate) return input;
  const ratio = fromRate / toRate;
  const out = new Float32Array(Math.floor(input.length / ratio));
  for (let i = 0; i < out.length; i++) {
    const start = Math.floor(i * ratio), end = Math.min(input.length, Math.floor((i + 1) * ratio));
    let sum = 0;
    for (let j = start; j < end; j++) sum += input[j];
    out[i] = sum / Math.max(1, end - start);
  }
  return out;
}

function encodeWav(samples, rate) {
  const buffer = new ArrayBuffer(44 + samples.length * 2);
  const view = new DataView(buffer);
  const write = (offset, text) => { for (let i = 0; i < text.length; i++) view.setUint8(offset + i, text.charCodeAt(i)); };
  write(0, "RIFF"); view.setUint32(4, 36 + samples.length * 2, true); write(8, "WAVE");
  write(12, "fmt "); view.setUint32(16, 16, true); view.setUint16(20, 1, true); view.setUint16(22, 1, true);
  view.setUint32(24, rate, true); view.setUint32(28, rate * 2, true); view.setUint16(32, 2, true); view.setUint16(34, 16, true);
  write(36, "data"); view.setUint32(40, samples.length * 2, true);
  for (let i = 0; i < samples.length; i++) {
    const s = Math.max(-1, Math.min(1, samples[i]));
    view.setInt16(44 + i * 2, s < 0 ? s * 0x8000 : s * 0x7fff, true);
  }
  return buffer;
}

async function startRecording() {
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    toast("The microphone only works on http://localhost or https. You can type instead.");
    return;
  }
  let stream;
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true, autoGainControl: true },
    });
  } catch {
    toast("Microphone blocked. Allow it from the address bar, or type instead.");
    return;
  }
  if ("speechSynthesis" in window) speechSynthesis.cancel();
  const ctx = new (window.AudioContext || window.webkitAudioContext)();
  const source = ctx.createMediaStreamSource(stream);
  const proc = ctx.createScriptProcessor(4096, 1, 1);
  const mute = ctx.createGain();
  mute.gain.value = 0;
  const chunks = [];
  proc.onaudioprocess = (e) => {
    const data = e.inputBuffer.getChannelData(0);
    chunks.push(new Float32Array(data));
    let sum = 0;
    for (let i = 0; i < data.length; i += 8) sum += data[i] * data[i];
    const rms = Math.sqrt(sum / (data.length / 8));
    mic.style.setProperty("--level", (1 + Math.min(rms * 5, 0.45)).toFixed(3));
  };
  source.connect(proc);
  proc.connect(mute);
  mute.connect(ctx.destination);
  state.recording = { stream, ctx, proc, source, chunks, timer: setTimeout(stopRecording, 25000) };
  mic.classList.add("recording");
  mic.setAttribute("aria-label", "Stop and translate");
  hint("Listening… tap to stop");
}

async function stopRecording() {
  const r = state.recording;
  if (!r) return;
  state.recording = null;
  clearTimeout(r.timer);
  r.proc.disconnect();
  r.source.disconnect();
  r.stream.getTracks().forEach((t) => t.stop());
  const rate = r.ctx.sampleRate;
  await r.ctx.close();
  mic.classList.remove("recording");
  mic.style.removeProperty("--level");
  mic.setAttribute("aria-label", "Tap and speak");

  const total = r.chunks.reduce((n, c) => n + c.length, 0);
  if (total < rate * 0.5) {
    hint("Tap and speak in English");
    toast("That was too short. Tap, say your sentence, then tap again.");
    return;
  }
  const audio = new Float32Array(total);
  let offset = 0;
  for (const c of r.chunks) { audio.set(c, offset); offset += c.length; }
  const wav = encodeWav(downsample(audio, rate, 16000), 16000);

  const form = new FormData();
  form.append("audio", new Blob([wav], { type: "audio/wav" }), "speech.wav");
  form.append("lang", state.lang);
  form.append("patient_gender", state.patient);
  form.append("speaker_override", state.speaker);
  setBusy(true, "Hearing you and translating…");
  try {
    handleResult(await api("/api/listen", { method: "POST", body: form }));
  } catch (err) {
    toast(err.message, 6000);
  } finally {
    setBusy(false);
  }
}

function toggleMic() {
  if (state.busy) return;
  if (state.recording) stopRecording();
  else startRecording();
}

mic.addEventListener("click", toggleMic);
document.addEventListener("keydown", (e) => {
  if (e.code !== "Space" || e.repeat) return;
  if (e.target.closest("input, textarea, button, dialog")) return;
  e.preventDefault();
  toggleMic();
});

// ------------------------------------------------------------------ typed input

async function translateText(text, speakerGender, replaceId) {
  setBusy(true, "Translating…");
  try {
    const data = await api("/api/translate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text, lang: state.lang, speaker_gender: speakerGender, patient_gender: state.patient }),
    });
    data.speaker_source = speakerGender === -1 ? "unknown" : "your choice";
    handleResult(data, replaceId);
  } catch (err) {
    toast(err.message, 6000);
  } finally {
    setBusy(false);
  }
}

$("#typeForm").addEventListener("submit", (e) => {
  e.preventDefault();
  const text = $("#typeInput").value.trim();
  if (!text) return;
  translateText(text, state.speaker);
});

const samples = $("#samples");
for (const s of SAMPLES) {
  samples.append(el("button", { class: "sample", type: "button", text: s, onclick: () => {
    $("#typeInput").value = s;
    translateText(s, state.speaker);
  } }));
}

// ------------------------------------------------------------------ results

function speakerUsed(data) {
  if (data.speaker_source === "your choice") return state.speaker;
  return data.voice && data.voice.sure ? data.voice.gender : -1;
}

function askSpeaker(reason) {
  const dialog = $("#askDialog");
  $("#askWhy").textContent = reason === "typed"
    ? "You typed this, so there is no voice to read. I will remember your answer."
    : "Your voice was not clear enough to be sure, so I am asking instead of guessing. I will remember your answer.";
  return new Promise((resolve) => {
    const pick = (e) => {
      const btn = e.target.closest("button[value]");
      if (!btn) return;
      dialog.removeEventListener("click", pick);
      dialog.close();
      resolve(Number(btn.value));
    };
    dialog.addEventListener("click", pick);
    dialog.addEventListener("cancel", () => { dialog.removeEventListener("click", pick); resolve(-1); }, { once: true });
    dialog.showModal();
  });
}

async function handleResult(data, replaceId) {
  const id = replaceId || state.nextId++;
  const turn = { id, data, lang: data.lang };
  state.turns.set(id, turn);
  renderTurn(turn, replaceId);

  if (data.needs_voice && state.speaker === -1) {
    const g = await askSpeaker(data.voice ? "voice" : "typed");
    if (g === -1) return;
    state.speaker = g;
    store.set("speaker", g);
    syncSpeaker();
    return translateText(data.english, g, id);
  }
  addToSlip(turn);
  speak(data.text, data.lang, speakerUsed(data));
}

function controllerText(clause, data) {
  if (clause.gender === -1) return `left as written (${clause.reason})`;
  const form = clause.gender === 1 ? "feminine" : "masculine";
  const source = clause.controller === "speaker"
    ? (data.speaker_source === "your choice" ? "your choice" : "your voice")
    : clause.controller === "patient" ? "the patient" : `the subject, "${clause.subject}"`;
  return `${form}, from ${source}`;
}

function voicePill(data) {
  if (data.speaker_source === "your choice") {
    return el("span", { class: "pill " + (state.speaker === 1 ? "f" : "m"), text: `You chose: ${state.speaker === 1 ? "woman" : "man"}` });
  }
  const v = data.voice;
  if (!v) return el("span", { class: "pill unsure", text: "Typed: no voice to read" });
  const pitch = v.pitch_hz ? ` · ${Math.round(v.pitch_hz)} Hz` : "";
  if (!v.sure) return el("span", { class: "pill unsure", text: `Voice: not sure${pitch}` });
  return el("span", { class: "pill " + (v.gender === 1 ? "f" : "m"), text: `Voice: ${v.label} · ${Math.round(v.confidence * 100)}% sure${pitch}` });
}

function renderTurn(turn, replaceId) {
  const d = turn.data;
  const out = el("p", { class: "out", lang: d.lang });
  d.tokens.forEach((t, i) => {
    if (i) out.append(" ");
    out.append(t.was !== null && t.was !== t.w ? el("mark", { title: `was: ${t.was}`, text: t.w }) : t.w);
  });

  const changed = d.changes.map((c) => c.from);
  const before = el("p", { class: "before", lang: d.lang }, el("span", { class: "tag", text: `${d.engine} alone` }));
  d.draft.split(/\s+/).forEach((w, i) => {
    if (i) before.append(" ");
    const k = changed.indexOf(w);
    if (k !== -1) { changed.splice(k, 1); before.append(el("del", { text: w })); }
    else before.append(w);
  });

  const left = d.changes.length === 0 && d.summary.startsWith("Left");
  const clauses = el("ul", { class: "clauses" },
    d.clauses.map((c) => el("li", {}, `“${c.english}” → `, el("b", { text: controllerText(c, d) }))));
  const t = d.timings || {};
  const timing = [
    t.asr_ms !== undefined ? `heard in ${(t.asr_ms / 1000).toFixed(1)} s` : null,
    t.voice_ms !== undefined ? `voice read in ${t.voice_ms} ms` : null,
    `translated in ${(t.translate_ms / 1000).toFixed(1)} s by ${d.engine}`,
    `HGAST fix in ${t.hgast_ms} ms`,
  ].filter(Boolean).join(" · ");

  const used = speakerUsed(d);
  const card = el("article", { class: "turn card", "data-id": turn.id },
    el("div", { class: "meta" }, el("p", { class: "said" }, el("span", { class: "tag", text: "You said" }), el("b", { text: d.english })), voicePill(d)),
    out,
    d.changes.length ? before : null,
    el("p", { class: "why" + (left ? " left" : ""), text: d.summary }),
    clauses,
    el("div", { class: "actions" },
      el("button", { class: "btn", type: "button", text: "▶ Play", onclick: () => speak(d.text, d.lang, used) }),
      el("button", { class: "btn", type: "button", text: "Slower", onclick: () => speak(d.text, d.lang, used, 0.75) }),
      el("button", { class: "btn quiet", type: "button", text: "Wrong gender", onclick: () => flipGender(turn) })),
    el("p", { class: "timing", text: timing }));

  const old = replaceId && document.querySelector(`.turn[data-id="${replaceId}"]`);
  if (old) old.replaceWith(card);
  else $("#turns").prepend(card);
}

async function flipGender(turn) {
  const used = speakerUsed(turn.data);
  let next = used === 1 ? 0 : used === 0 ? 1 : await askSpeaker(turn.data.voice ? "voice" : "typed");
  if (next === -1) return;
  state.speaker = next;
  store.set("speaker", next);
  syncSpeaker();
  toast(`Got it. You speak as a ${next === 1 ? "woman" : "man"} for the rest of this consultation.`);
  await translateText(turn.data.english, next, turn.id);
}

// ------------------------------------------------------------------ advice slip

function addToSlip(turn) {
  const existing = state.slip.find((s) => s.id === turn.id);
  const entry = { id: turn.id, text: turn.data.text, english: turn.data.english, lang: turn.data.lang };
  if (existing) Object.assign(existing, entry);
  else state.slip.push(entry);
  renderSlip();
}

function renderSlip() {
  $("#slipLang").textContent = LANG_NAMES[state.lang];
  $("#slipMeta").textContent = `${new Date().toLocaleDateString("en-IN", { day: "numeric", month: "long", year: "numeric" })} · read it aloud or keep it`;
  const list = $("#slipList");
  list.replaceChildren(...state.slip.map((s) => el("li", { lang: s.lang }, s.text, el("small", { lang: "en", text: s.english }))));
  $("#slipEmpty").hidden = state.slip.length > 0;
}

function slipText() {
  return state.slip.map((s, i) => `${i + 1}. ${s.text}`).join("\n");
}

$("#printSlip").addEventListener("click", () => window.print());
$("#shareSlip").addEventListener("click", () => {
  if (!state.slip.length) return toast("The slip is empty. Say something first.");
  window.open("https://wa.me/?text=" + encodeURIComponent(slipText()), "_blank", "noopener");
});
$("#copySlip").addEventListener("click", async () => {
  try { await navigator.clipboard.writeText(slipText()); toast("Slip copied."); } catch { toast("Could not copy here."); }
});
$("#clearSlip").addEventListener("click", () => { state.slip = []; renderSlip(); });

// ------------------------------------------------------------------ speaking aloud

let voices = [];
function loadVoices() { voices = "speechSynthesis" in window ? speechSynthesis.getVoices() : []; }
if ("speechSynthesis" in window) { loadVoices(); speechSynthesis.onvoiceschanged = loadVoices; }

function pickVoice(lang, gender) {
  const norm = (v) => v.lang.replace("_", "-").toLowerCase();
  let pool = voices.filter((v) => norm(v).startsWith(lang));
  if (!pool.length && lang === "mr") pool = voices.filter((v) => norm(v).startsWith("hi"));
  if (!pool.length) return null;
  const female = /swara|aarohi|dhwani|kalpana|heera|lekha|neerja|ananya|\bfemale\b|google/i;
  const male = /madhur|manohar|niranjan|hemant|prabhat|\bmale\b/i;
  const want = gender === 1 ? female : gender === 0 ? male : null;
  return (want && pool.find((v) => want.test(v.name))) || pool.find((v) => /natural|online/i.test(v.name)) || pool[0];
}

function speak(text, lang, gender, rate = 1) {
  if (!("speechSynthesis" in window)) return toast("This browser cannot speak aloud. The text is on screen and in the slip.");
  const voice = pickVoice(lang, gender);
  if (!voice) {
    return toast(`This browser has no ${LANG_NAMES[lang]} voice. Microsoft Edge and Android Chrome speak Hindi, Marathi and Gujarati.`, 6500);
  }
  speechSynthesis.cancel();
  const u = new SpeechSynthesisUtterance(text);
  u.voice = voice;
  u.lang = voice.lang;
  u.rate = rate;
  speechSynthesis.speak(u);
}

renderSlip();
pollHealth();
