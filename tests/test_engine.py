"""Engine tests on fixed model drafts, so they need spaCy only (no downloads)."""
import pytest

from app.engine import FEMALE, MALE, UNKNOWN, correct, split_english


def fix(en, draft, lang="hi", speaker=FEMALE, patient=UNKNOWN):
    return correct(en, draft, lang, speaker, 0.95, patient)


def test_woman_doctor_future_tense_becomes_feminine():
    r = fix("I will call you on Friday.", "मैं शुक्रवार को आपको फोन करूँगा।")
    assert r.text == "मैं शुक्रवार को आपको फोन करूँगी।"
    assert r.changes == [{"from": "करूँगा।", "to": "करूँगी।"}]
    assert "your voice" in r.summary


def test_man_is_left_alone():
    r = fix("I will call you on Friday.", "मैं शुक्रवार को आपको फोन करूँगा।", speaker=MALE)
    assert r.changes == [] and r.summary.startswith("Nothing to change")


def test_unsure_voice_changes_nothing_and_asks():
    r = fix("I will call you on Friday.", "मैं शुक्रवार को आपको फोन करूँगा।", speaker=UNKNOWN)
    assert r.changes == [] and r.needs_voice


def test_each_clause_follows_its_own_controller():
    r = fix("My father fell and I brought him here.", "मेरे पिता गिर गए और मैं उन्हें यहाँ ले आया।")
    assert r.text == "मेरे पिता गिर गए और मैं उन्हें यहाँ ले आई।"
    assert [c.controller for c in r.clauses] == ["subject", "speaker"]


def test_third_person_does_not_take_the_speakers_voice():
    r = fix("I was worried, but your baby is fine now.", "मैं चिंतित था, लेकिन आपका बच्चा अब ठीक है।")
    assert r.text.startswith("मैं चिंतित थी,")
    r = fix("Your son was crying.", "आपका बेटा रो रहा था।")
    assert r.changes == []


def test_rules_match_whole_words_only():
    r = fix("I was happy with the arrangement.", "मैं व्यवस्था से खुश था।")
    assert r.text == "मैं व्यवस्था से खुश थी।"


def test_ergative_clause_is_left_alone():
    r = fix("I ate the food.", "मैंने खाना खाया।")
    assert r.changes == []


def test_you_verbs_follow_the_patient():
    r = fix("You came on time.", "आप समय पर आए।", speaker=MALE, patient=FEMALE)
    assert r.text == "आप समय पर आईं।"
    assert r.clauses[0].controller == "patient"


def test_plural_subject_is_left_alone():
    assert fix("We went home.", "हम घर गए।").changes == []


@pytest.mark.parametrize("lang,en,draft,expected", [
    ("gu", "I ran into a shop.", "હું એક દુકાનમાં દોડ્યો.", "હું એક દુકાનમાં દોડી."),
    ("mr", "I came yesterday.", "मी काल आलो.", "मी काल आले."),
])
def test_marathi_and_gujarati(lang, en, draft, expected):
    assert fix(en, draft, lang).text == expected


def test_verbless_fragment_does_not_split_the_sentence():
    assert split_english("On Friday, I will call you.") == ["On Friday I will call you."]
    r = fix("On Friday, I will call you.", "शुक्रवार को मैं आपको फोन करूँगा।")
    assert r.text.endswith("करूँगी।")


# Real NLLB-200 drafts (captured 28 Nov 2026) that exposed gaps in the plain lexicon.
@pytest.mark.parametrize("lang,en,draft,expected", [
    ("hi", "I was born in Kerala, so I speak English with you.",
     "मैं केरल में पैदा हुआ था, इसलिए मैं आपसे अंग्रेजी बोलता हूं।",
     "मैं केरल में पैदा हुई थी, इसलिए मैं आपसे अंग्रेजी बोलती हूं।"),
    ("hi", "I will come back tomorrow and check your blood pressure.",
     "मैं कल वापस आऊंगा और आपके रक्तचाप की जांच करूंगा।",
     "मैं कल वापस आऊंगी और आपके रक्तचाप की जांच करूंगी।"),
    ("hi", "You came on time, so I will see you first.",
     "आप समय पर आए हैं, तो मैं आपको पहले देखूंगा।",
     "आप समय पर आई हैं, तो मैं आपको पहले देखूंगी।"),
    ("hi", "My father fell and I brought him here.",
     "मेरे पिता गिर गया और मैं उसे यहाँ लाया.", "मेरे पिता गिर गया और मैं उसे यहाँ लाई."),
    ("mr", "I came to this village last year.", "मी गेल्या वर्षी या गावात आलो होतो.",
     "मी गेल्या वर्षी या गावात आले होते."),
    ("mr", "I was born in Kerala, so I speak English with you.",
     "मी केरळमध्ये जन्मलो आहे, म्हणून मी तुमच्याशी इंग्रजी बोलतो.",
     "मी केरळमध्ये जन्मले आहे, म्हणून मी तुमच्याशी इंग्रजी बोलते."),
    ("mr", "You came on time, so I will see you first.",
     "तू वेळेवर आलास, म्हणून मी तुला प्रथम भेटायला येईन.",
     "तू वेळेवर आलीस, म्हणून मी तुला प्रथम भेटायला येईन."),
    ("gu", "I was worried, but your baby is fine now.",
     "હું ચિંતિત હતો, પરંતુ તમારા બાળક હવે ઠીક છે.", "હું ચિંતિત હતી, પરંતુ તમારા બાળક હવે ઠીક છે."),
    ("gu", "I came to this village last year.", "હું ગયા વર્ષે આ ગામમાં આવ્યો હતો.",
     "હું ગયા વર્ષે આ ગામમાં આવી હતી."),
    ("gu", "I was born in Kerala, so I speak English with you.",
     "હું કેરળમાં જન્મ્યો હતો, તેથી હું તમારી સાથે અંગ્રેજી બોલું છું.",
     "હું કેરળમાં જન્મી હતી, તેથી હું તમારી સાથે અંગ્રેજી બોલું છું."),
])
def test_real_nllb_drafts(lang, en, draft, expected):
    assert fix(en, draft, lang, patient=FEMALE).text == expected


def test_dative_subject_is_left_alone():
    assert fix("I had a fever.", "मुझे बुखार था।").changes == []
    assert fix("I was worried.", "मला काळजी वाटत होती.", "mr").changes == []


def test_nouns_ending_like_verbs_are_safe():
    assert fix("I was a leader.", "मैं एक नेता था।").text == "मैं एक नेता थी।"
