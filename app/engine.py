"""MeriAwaaz correction engine: HGAST gender arbitration with one controller per clause.

The HGAST core (hgast_framework/) supplies the subject tables, name-gender inference,
dual-control arbitration and the Hindi, Marathi and Gujarati gender lexicons. This
module adds what a spoken consultation needs on top of it:

* clause-level controllers, so "My father fell and I brought him here" keeps the
  father's verb masculine and makes the speaker's verb feminine in one sentence;
* the patient as the controller of "you" verbs, because a doctor's "you" is the patient;
* whole-word repair, so a rule for "था" can never touch "व्यवस्था", plus suffix rules for
  first-person forms the lexicon does not list (बोलता हूं, जन्मलो, જન્મ્યો);
* guards that leave a clause alone when its verb does not follow the speaker:
  ergative ("मैंने खाना खाया"), dative ("मुझे बुखार था") and plural ("हम आए") clauses;
* a word-level diff, so the screen can highlight exactly the words that changed.

When it cannot tell whose verb a clause holds, it leaves that clause as the model
wrote it and says so. It never guesses quietly.
"""

import difflib
import re
from dataclasses import asdict, dataclass, field
from typing import List, Tuple

from hgast_framework.gender import morphology_rules as hi_rules
from hgast_framework.gender import morphology_rules_gu as gu_rules
from hgast_framework.gender import morphology_rules_mr as mr_rules
from hgast_framework.gender.dual_control import (
    build_dual_control,
    detect_politeness,
    resolve_target_gender,
)
from hgast_framework.gender.linguistic_analysis import (
    GENDERED_NOUNS,
    THIRD_GENDER_MAP,
    get_spacy,
    infer_gender,
    parse_subject,
)

FEMALE, MALE, UNKNOWN = 1, 0, -1
GENDER_WORD = {FEMALE: "female", MALE: "male", UNKNOWN: "unknown"}
_L = "ऀ-ॣ०-ॿ઀-૿"   # Indic letters and signs, not the danda
END = rf"(?![{_L}])"                               # end of a word


def _with_nasal_variants(pairs):
    """NLLB writes हूं where the lexicon has हूँ; accept both spellings."""
    out = list(pairs)
    for a, b in pairs:
        for x, y in (("ँ", "ं"), ("ं", "ँ")):
            if x in a:
                out.append((a.replace(x, y), b.replace(x, y)))
    return out


HI_EXTRA = [("लाया", "लाई"), ("हुआ", "हुई"), ("पहुँचा", "पहुँची"), ("पहुंचा", "पहुंची"),
            ("घबराया", "घबराई"), ("डरा", "डरी")]
HI_SECOND = [
    ("जाएंगे", "जाएंगी"), ("जाएँगे", "जाएँगी"), ("आएंगे", "आएंगी"), ("आएँगे", "आएँगी"),
    ("करेंगे", "करेंगी"), ("रहेंगे", "रहेंगी"), ("सकेंगे", "सकेंगी"), ("होंगे", "होंगी"),
    ("लेंगे", "लेंगी"), ("देंगे", "देंगी"), ("पाएंगे", "पाएंगी"), ("गए थे", "गई थीं"),
    ("आए थे", "आई थीं"), ("रहे थे", "रही थीं"), ("रहे हैं", "रही हैं"), ("गए हैं", "गई हैं"),
    ("आए हैं", "आई हैं"), ("करते हैं", "करती हैं"), ("सकते हैं", "सकती हैं"),
    ("चाहते हैं", "चाहती हैं"), ("गए", "गईं"), ("आए", "आईं"), ("हुए", "हुईं"),
]
MR_SECOND = [("होतास", "होतीस")]
# Words the suffix rules must never touch: nouns in -ता and transitive -या verbs.
_NOT_VERB_FORMS = {"पिता", "माता", "नेता", "जनता", "कविता", "सीता", "गीता", "लता", "ममता", "देवता",
                   "दाता", "वक्ता", "श्रोता", "अभिनेता", "विजेता", "क्षमता", "सफलता", "चिंता",
                   "किया", "दिया", "लिया", "पिया", "किलो"}

# Suffix rules for first-person feminine forms, applied only in a clause whose verb
# follows the speaker. (pattern, replacement); patterns end at a word boundary.
HI_SUFFIX_F = [
    (rf"(?<![{_L}])([{_L}]+)ता(?=\s+(?:हूँ|हूं|था|थी){END})", r"\1ती"),            # बोलता हूं
    (rf"(?<![{_L}])([{_L}]+)या(?=\s+(?:हूँ|हूं|था|थी){END}|\s*[।.?!,]|\s*$)", r"\1ई"),  # लाया था
    (rf"(?<![{_L}])([{_L}]+[ूऊ][ँं]?)गा{END}", r"\1गी"),                              # देखूंगा
]
MR_SUFFIX_F = [
    (rf"(?<![{_L}])([{_L}]+)लो(?=\s+(?:आहे|होतो|होते){END}|\s*[।.?!,]|\s*$)", r"\1ले"),  # जन्मलो आहे
    (rf"(?<![{_L}])([{_L}]{{2,}})तो(?=\s+(?:आहे|होतो){END}|\s*[।.?!,]|\s*$)", r"\1ते"),    # बोलतो.
    (rf"(?<![{_L}])होतो{END}", "होते"),
]
GU_SUFFIX_F = [
    (rf"(?<![{_L}])([{_L}]+)્યો{END}", r"\1ી"),   # આવ્યો, જન્મ્યો
    (rf"(?<![{_L}])હતો{END}", "હતી"),
    (rf"(?<![{_L}])પાછો{END}", "પાછી"),
]
MR_SECOND_F = [(rf"(?<![{_L}])([{_L}]+)लास{END}", r"\1लीस"), (rf"(?<![{_L}])([{_L}]{{2,}})तोस{END}", r"\1तेस")]
GU_SECOND_F = GU_SUFFIX_F

LANGS = {
    "hi": {
        "name": "Hindi", "native": "हिंदी", "nllb": "hin_Deva", "bcp47": "hi-IN",
        "m2f": _with_nasal_variants(hi_rules.MALE_TO_FEMALE + HI_EXTRA),
        "f2m": _with_nasal_variants(hi_rules.FEMALE_TO_MALE),
        "second": _with_nasal_variants(HI_SECOND), "suffix_f": HI_SUFFIX_F, "second_f": [],
        "nominative": {"मैं"}, "dative": {"मुझे", "मुझको"}, "you_informal": {"तुम", "तू"},
        "plural": {"हम", "हमें", "हमारे"}, "ergative": {"मैंने", "हमने", "तुमने", "आपने", "उसने", "उन्होंने", "इसने", "इन्होंने", "ने"},
        "joins": ["और", "लेकिन", "मगर", "तो", "क्योंकि", "ताकि", "फिर", "इसलिए"],   # not "पर": also "on"
    },
    "mr": {
        "name": "Marathi", "native": "मराठी", "nllb": "mar_Deva", "bcp47": "mr-IN",
        "m2f": list(mr_rules.MALE_TO_FEMALE), "f2m": list(mr_rules.FEMALE_TO_MALE),
        "second": MR_SECOND, "suffix_f": MR_SUFFIX_F, "second_f": MR_SECOND_F,
        "nominative": {"मी"}, "dative": {"मला"}, "you_informal": {"तू"},
        "plural": {"आम्ही", "आम्हाला", "आपण"}, "ergative": set(),
        "joins": ["आणि", "पण", "परंतु", "कारण", "म्हणून", "नंतर"],
    },
    "gu": {
        "name": "Gujarati", "native": "ગુજરાતી", "nllb": "guj_Gujr", "bcp47": "gu-IN",
        "m2f": list(gu_rules.MALE_TO_FEMALE), "f2m": list(gu_rules.FEMALE_TO_MALE),
        "second": [], "suffix_f": GU_SUFFIX_F, "second_f": GU_SECOND_F,
        "nominative": {"હું"}, "dative": {"મને"}, "you_informal": {"તું"},
        "plural": {"અમે", "આપણે", "અમને"}, "ergative": {"મેં", "તેં"},
        "joins": ["અને", "પણ", "પરંતુ", "કારણ", "તેથી", "પછી"],
    },
}
_PLURAL_EN = {"we", "us", "they", "them"}


@dataclass
class Clause:
    english: str
    subject: str
    person: str          # first | second | third | plural
    gender: int          # target gender for this clause's verbs (-1 = leave as is)
    controller: str      # speaker | patient | subject | none
    reason: str
    inherited: bool = False   # subject carried over from the previous clause ("... and check")


@dataclass
class Correction:
    english: str
    lang: str
    draft: str
    text: str
    tokens: List[dict]
    changes: List[dict]
    clauses: List[Clause]
    aligned: str          # sentence | clause | first-person forms only | mixed-unaligned
    summary: str
    needs_voice: bool = False
    trace: dict = field(default_factory=dict)

    def to_dict(self):
        return asdict(self)


# ---------------------------------------------------------------- English side

_EN_CLAUSE = re.compile(r"\s*[,;]\s*(?:and|but|so|because|then)?\s*|\s+(?:and|but|so|because|then)\s+", re.I)


def split_english(text: str) -> List[str]:
    return [c for c, _ in _english_clauses(text)]


def _english_clauses(text: str) -> List[Tuple[str, int]]:
    """Clauses with their sentence number; verbless fragments join a neighbour."""
    nlp, out = get_spacy(), []
    for n, sentence in enumerate(s for s in re.split(r"(?<=[.?!])\s+", text.strip()) if s):
        parts = [p.strip(" ,;") for p in _EN_CLAUSE.split(sentence)]
        merged, carry = [], ""
        for part in (p for p in parts if p and re.search(r"[A-Za-z]", p)):
            chunk = f"{carry} {part}".strip() if carry else part
            if any(t.pos_ in ("VERB", "AUX") for t in nlp(chunk)):
                merged.append(chunk)
                carry = ""
            else:
                carry = chunk
        if carry:
            if merged:
                merged[-1] = f"{merged[-1]} {carry}"
            else:
                merged.append(carry)
        out += [(m, n) for m in merged]
    return out


def _subject(clause: str) -> dict:
    """The grammatical subject via spaCy, falling back to HGAST's parser.

    HGAST's parse_subject reads a possessive "your" as second person; in a consultation
    "your baby is fine" is about the baby, so noun subjects are resolved here.
    """
    doc = get_spacy()(clause)
    subj = next((t for t in doc if t.dep_ in ("nsubj", "nsubjpass")), None)
    if subj is None:
        if doc and doc[0].pos_ in ("VERB", "AUX") and doc[0].tag_ == "VB":
            return {"subject": "", "person": "none", "subject_gender": "unknown", "confidence": 0.0}
        return parse_subject(clause, {})
    word = subj.text.lower()
    if word in ("i", "me"):
        return {"subject": subj.text, "person": "first", "subject_gender": "unknown", "confidence": 0.99}
    if word == "you":
        return {"subject": subj.text, "person": "second", "subject_gender": "neutral", "confidence": 0.99}
    if word in _PLURAL_EN:
        return {"subject": subj.text, "person": "plural", "subject_gender": "unknown", "confidence": 0.95}
    if word in ("he", "she"):
        return {"subject": subj.text, "person": "third",
                "subject_gender": "male" if word == "he" else "female", "confidence": 0.95}
    noun = subj.lemma_.lower()
    phrase = " ".join(t.text for t in subj.subtree)
    if noun in THIRD_GENDER_MAP or noun in GENDERED_NOUNS:
        gender = THIRD_GENDER_MAP.get(noun) or GENDERED_NOUNS[noun]
        return {"subject": phrase, "person": "third", "subject_gender": gender, "confidence": 0.95}
    if subj.pos_ == "PROPN":
        return {"subject": phrase, "person": "third", "subject_gender": infer_gender(subj.text), "confidence": 0.85}
    if subj.tag_ in ("NNS", "NNPS"):
        return {"subject": phrase, "person": "plural", "subject_gender": "unknown", "confidence": 0.9}
    return {"subject": phrase, "person": "third", "subject_gender": "unknown", "confidence": 0.5}


def plan_clauses(english: str, speaker_gender: int, speaker_conf: float,
                 patient_gender: int) -> List[Clause]:
    """HGAST stages 1-2 per clause: parse the subject, then arbitrate its controller."""
    clauses, previous, prev_sentence = [], None, -1
    for text, sentence in _english_clauses(english) or [(english, 0)]:
        info = _subject(text)
        if info["person"] == "none" or (not info.get("subject") and info.get("confidence", 0) == 0):
            if previous is not None and sentence == prev_sentence:   # "... and check your BP"
                clauses.append(Clause(text, previous.subject, previous.person, previous.gender,
                                      previous.controller, previous.reason, inherited=True))
                continue
            info = {"subject": "(you)", "person": "second", "subject_gender": "neutral", "confidence": 0.9}
        person = info["person"]
        if person == "plural":
            clause = Clause(text, info["subject"], "plural", UNKNOWN, "none", "plural subject")
        elif person == "second":
            reason = "the patient" if patient_gender != UNKNOWN else "patient not set"
            clause = Clause(text, info["subject"], "second", patient_gender, "patient", reason)
        else:
            dual = build_dual_control(speaker_gender, speaker_conf, info, detect_politeness(text))
            gender, why = resolve_target_gender(dual, 0.55, abstain_on_ambiguous_subject="targeted")
            controller = {"speaker": "speaker", "subject": "subject"}.get(why, "none")
            if why == "fallback":   # a third person must not take the speaker's voice
                gender, controller = UNKNOWN, "none"
            reason = {"speaker": "your voice", "subject": f"the subject ({info['subject']})"}.get(
                controller, "subject's gender unknown" if person == "third" else "voice not sure")
            clause = Clause(text, info["subject"], person, gender, controller, reason)
        clauses.append(clause)
        previous, prev_sentence = clause, sentence
    return clauses


# ---------------------------------------------------------------- Indic side


def split_indic(text: str, lang: str) -> List[str]:
    joins = "|".join(map(re.escape, LANGS[lang]["joins"]))
    pattern = rf"(?<=[।.?!])\s+|\s*[,;]\s*(?:(?:{joins})\s+)?|\s+(?:{joins})\s+"
    return [p for p in re.split(pattern, text.strip()) if p and p.strip(" ,;")]


_PATTERNS = {}


def _sub_pairs(text: str, pairs) -> str:
    """Whole-word lexicon substitution, longest phrase first."""
    aux = "|".join(hi_rules._AUXILIARIES)
    for src, tgt in sorted(pairs, key=lambda p: -len(p[0])):
        if src not in text:
            continue
        pat = _PATTERNS.get(src)
        if pat is None:
            body = rf"(?<![{_L}]){re.escape(src)}{END}"
            if src in hi_rules._AMBIGUOUS:   # "किया/की" only before an auxiliary or the end
                body += rf"(?=\s+(?:{aux}){END}|\s*[।.?!]|\s*$)"
            pat = _PATTERNS[src] = re.compile(body)
        text = pat.sub(tgt, text)
    return text


def _sub_patterns(text: str, rules) -> str:
    for pattern, repl in rules:
        text = re.sub(pattern, lambda m, r=repl: m.group(0) if m.group(0) in _NOT_VERB_FORMS else m.expand(r), text)
    return text


def _words(segment: str) -> set:
    return {t.strip("।.,!?\"'") for t in segment.split()}


def _is_ergative(segment: str, lang: str) -> bool:
    if lang == "mr":
        return mr_rules.is_ergative_mr(segment)
    if lang == "gu":
        return gu_rules.is_ergative_gu(segment) or bool(_words(segment) & {"મેં", "તેં"})
    return bool(_words(segment) & LANGS[lang]["ergative"])


def repair_segment(segment: str, lang: str, clause: Clause) -> str:
    cfg, words = LANGS[lang], _words(segment)
    if clause.gender not in (FEMALE, MALE) or words & cfg["plural"] or _is_ergative(segment, lang):
        return segment
    female = clause.gender == FEMALE

    if clause.controller == "patient":
        pairs = cfg["second"] if female else [(b, a) for a, b in cfg["second"]]
        text = _sub_pairs(segment, pairs)
        if female and (words & cfg["you_informal"] or lang == "mr"):
            text = _sub_patterns(text, cfg["second_f"])
        return text

    if clause.controller == "speaker":
        # "मुझे बुखार था": the verb follows the fever, not the speaker.
        if words & cfg["dative"] and not words & cfg["nominative"]:
            return segment
        if not female:
            # Feminine-to-masculine only where "I" is in the clause: Marathi "-ले" and
            # Gujarati "-ી" forms double as plural or neuter forms.
            return _sub_pairs(segment, cfg["f2m"]) if (lang == "hi" or words & cfg["nominative"]) else segment
        text = _sub_pairs(segment, cfg["m2f"])
        if words & cfg["nominative"] or clause.inherited:
            text = _sub_pairs(_sub_patterns(text, cfg["suffix_f"]), cfg["m2f"])
        return text

    return _sub_pairs(segment, cfg["m2f"] if female else cfg["f2m"])


def first_person_pairs(lang: str, gender: int):
    """Forms that can only belong to "I", safe to fix even when clauses do not line up."""
    if gender != FEMALE:
        return []
    pairs = LANGS[lang]["m2f"]
    if lang == "hi":
        return [(m, f) for m, f in pairs if re.search("हूँ|हूं|[ूऊ][ँं]?गा$", m)]
    if lang == "mr":
        return [(m, f) for m, f in pairs if m.endswith("लो")]
    return []


def _replace_in_order(text: str, edits) -> str:
    out, pos = [], 0
    for seg, fixed in edits:
        start = text.find(seg, pos)
        if start == -1:
            continue
        out.append(text[pos:start] + fixed)
        pos = start + len(seg)
    return "".join(out) + text[pos:]


def _diff(draft: str, text: str):
    a, b = draft.split(), text.split()
    tokens, changes = [], []
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(a=a, b=b, autojunk=False).get_opcodes():
        if op == "equal":
            tokens += [{"w": w, "was": None} for w in b[j1:j2]]
            continue
        old, new = a[i1:i2], b[j1:j2]
        for k, w in enumerate(new):
            was = old[k] if k < len(old) else ""
            tokens.append({"w": w, "was": was})
            if was != w:
                changes.append({"from": was, "to": w})
    return tokens, changes


def _summary(changes, changed_by, clauses, aligned, speaker_label) -> str:
    if changes:
        who = {"speaker": speaker_label, "patient": "the patient", "subject": "the person you spoke about"}
        targets = " and ".join(who[c] for c in ("speaker", "patient", "subject") if c in changed_by)
        n = len(changes)
        return f"Changed {n} word{'s' if n > 1 else ''} to match {targets or speaker_label}."
    if aligned == "mixed-unaligned":
        return "Left as written: this sentence mixes people and the clauses could not be matched."
    if any(c.person == "first" and c.gender == UNKNOWN for c in clauses):
        return "Left as written: not sure of your voice yet."
    return "Nothing to change: the model's words already fit."


def correct(english: str, draft: str, lang: str, speaker_gender: int = UNKNOWN,
            speaker_conf: float = 0.0, patient_gender: int = UNKNOWN,
            speaker_label: str = "your voice") -> Correction:
    """Stage 3 of HGAST for one utterance: repair the backbone draft clause by clause."""
    if lang not in LANGS:
        raise ValueError(f"Unsupported language {lang!r}; use one of {sorted(LANGS)}.")
    clauses = plan_clauses(english, speaker_gender, speaker_conf, patient_gender)
    segments = split_indic(draft, lang)
    speaker = next((c for c in clauses if c.controller == "speaker"), None)

    if len({(c.gender, c.controller) for c in clauses}) == 1:
        aligned = "sentence"
        plan = [(seg, clauses[0]) for seg in segments]
    elif len(segments) == len(clauses):
        aligned, plan = "clause", list(zip(segments, clauses))
    else:
        aligned, plan = "mixed-unaligned", []

    changed_by = set()
    if plan:
        edits = [(seg, repair_segment(seg, lang, c), c) for seg, c in plan]
        changed_by = {c.controller for seg, fixed, c in edits if fixed != seg}
        text = _replace_in_order(draft, [(seg, fixed) for seg, fixed, _ in edits])
    elif speaker is not None and speaker.gender == FEMALE and not _is_ergative(draft, lang):
        # Clauses could not be matched one to one: change only forms that belong to "I".
        aligned, text = "first-person forms only", _sub_pairs(draft, first_person_pairs(lang, FEMALE))
        changed_by = {"speaker"}
    else:
        text = draft

    tokens, changes = _diff(draft, text)
    needs_voice = speaker_gender == UNKNOWN and any(c.person == "first" for c in clauses)
    return Correction(
        english=english, lang=lang, draft=draft, text=text, tokens=tokens, changes=changes,
        clauses=clauses, aligned=aligned, summary=_summary(changes, changed_by, clauses, aligned, speaker_label),
        needs_voice=needs_voice,
        trace={"segments": segments, "speaker_gender": GENDER_WORD[speaker_gender],
               "speaker_confidence": round(speaker_conf, 3), "patient_gender": GENDER_WORD[patient_gender]},
    )
