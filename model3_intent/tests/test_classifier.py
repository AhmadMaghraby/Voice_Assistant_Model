import pytest

from model3_intent import classify, classify_text
from model3_intent.evaluate import evaluate, load_examples
from model3_intent.normalize import normalize_text, tokenize
from model3_intent.rules import load_rules, load_tools, parse_pattern
from shared.contracts import PerceptionEvent


def event(text, uncertain=False, language="ar"):
    return PerceptionEvent(
        event_id="e1", modality="audio", source="test", sample_rate=16000,
        timestamp_start=0.0, timestamp_end=1.0, detected_language=language,
        language_probability=0.9, raw_transcript=text, normalized_transcript=text,
        segments=[], terminology_matches=[], preprocessing_applied=[], uncertain=uncertain,
        uncertainty_reasons=[],
    )


def check(text, intent, tool=None, negated=False):
    result = classify_text(text)
    assert (result.intent, result.tool, result.negated) == (intent, tool, negated), result
    return result


# ---- normalization

def test_normalize_arabic_forms_and_articles():
    assert normalize_text("إحنا في أنهي خطوةٌ؟") == "احنا في انهي خطوه"
    assert normalize_text("الـ clamp") == "clamp"
    assert normalize_text("الـclamp") == "clamp"
    assert normalize_text("مستشفـــى") == "مستشفي"
    assert normalize_text("Don't give me THE scalpel!") == "dont give me scalpel"


def test_diacritics_do_not_cut_a_word():
    assert normalize_text("شغّل الشَّفط") == "شغل الشفط"
    check("شغّل الـ suction", "equipment_action", "suction")


def test_normalize_reuses_asr_aliases():
    assert normalize_text("فين الساكشن") == "فين suction"


def test_tokens_keep_display_text():
    tokens = tokenize("فكرني أشيل الـ drain")
    assert [t.norm for t in tokens] == ["فكرني", "اشيل", "drain"]
    assert tokens[1].display == "أشيل"


# ---- every intent, Arabic / MSA / English / mixed

@pytest.mark.parametrize("text,intent,tool", [
    ("هات الـ clamp", "request_tool", "clamp"),
    ("ناولني المشرط من فضلك", "request_tool", "scalpel"),
    ("أحتاج إلى ملقط", "request_tool", "forceps"),
    ("Give me the scalpel", "request_tool", "scalpel"),
    ("فين الـ suction", "ask_tool_location", "suction"),
    ("أين أداة الشفط", "ask_tool_location", "suction"),
    ("Where is the suction", "ask_tool_location", "suction"),
    ("شغل الـ suction دلوقتي", "equipment_action", "suction"),
    ("Turn on the suction", "equipment_action", "suction"),
    ("إحنا في أنهي step", "ask_step", None),
    ("ما هي الخطوة التالية", "ask_step", None),
    ("What is the next step", "ask_step", None),
    ("سجل إن الـ incision بدأت", "report_step", None),
    ("سجل وقت بداية العملية", "report_step", None),
    ("mark the start time", "report_step", None),
    ("أنا نسيت حاجة", "ask_missing", None),
    ("هل نسيت شيئا", "ask_missing", None),
    ("Did I forget anything", "ask_missing", None),
    ("عد الـ gauze كله", "count_items", "gauze"),
    ("كم عدد قطع الشاش", "count_items", "gauze"),
    ("how many clamps are out", "count_items", "clamp"),
    ("وقف التنبيه", "dismiss_alert", None),
    ("أوقف التنبيه", "dismiss_alert", None),
    ("Stop the alert", "dismiss_alert", None),
    ("عيد آخر حاجة قلتها", "repeat_last", None),
    ("أعد ما قلته", "repeat_last", None),
    ("Repeat the last step", "repeat_last", None),
    ("فكرني أشيل الـ drain", "set_reminder", "drain"),
    ("remind me to remove the drain", "set_reminder", "drain"),
    ("الـ blood pressure كام", "ask_vital", None),
    ("كم ضغط الدم الآن", "ask_vital", None),
    ("What is the blood pressure", "ask_vital", None),
    ("خلصنا اقفل الـ checklist", "close_checklist", None),
    ("Close the checklist", "close_checklist", None),
])
def test_intents(text, intent, tool):
    result = check(text, intent, tool)
    assert result.needs_confirmation is False
    assert result.confidence == 1.0
    assert result.matched_rule.startswith("patterns.txt:")


def test_slots_and_params():
    assert classify_text("سجل إن الـ incision بدأت").step == "incision"
    assert classify_text("سجل وقت بداية العملية").step == "بدايه العمليه"
    assert classify_text("فكرني أشيل الـ drain").params["text"] == "أشيل الـ drain"
    assert classify_text("وقف الـ suction").params["power"] == "off"
    assert classify_text("turn the suction on").params["power"] == "on"
    assert classify_text("كم ضغط الدم الآن").params["vital"] == "blood_pressure"


def test_classify_reads_event():
    result = classify(event("هات الـ clamp"))
    assert result.source_event_id == "e1"
    assert result.text == "هات clamp"


# ---- negation

@pytest.mark.parametrize("text,intent,tool", [
    ("متشغلش الـ suction", "equipment_action", "suction"),
    ("لا تشغل أداة الشفط", "equipment_action", "suction"),
    ("مش عايز scalpel دلوقتي", "request_tool", "scalpel"),
    ("Don't give me the scalpel", "request_tool", "scalpel"),
    ("Never turn off the suction", "equipment_action", "suction"),
])
def test_negated_commands_need_confirmation(text, intent, tool):
    result = check(text, intent, tool, negated=True)
    assert result.needs_confirmation
    assert any(r.startswith("negation") for r in result.reasons)


@pytest.mark.parametrize("text", [
    "متشيلش الـ clamp", "ما تشيلش الـ clamp", "متركبش الـ drain", "لا تقطع الخيط",
    "لا تحرك المبعد", "Do not remove the clamp", "Do not cut the suture",
])
def test_negated_staff_instructions_are_other_but_flagged(text):
    result = check(text, "other", negated=True)
    assert result.needs_confirmation is False


@pytest.mark.parametrize("text", [
    "المريض أخد الـ antibiotic ولا لأ",
    "المريض أخد الـ antibiotic ولا مش",
])
def test_or_not_question_is_not_negation(text):
    check(text, "other", negated=False)


def test_or_not_after_a_command_keeps_the_command():
    result = check("هات الـ clamp ولا لأ", "request_tool", "clamp", negated=False)
    assert result.needs_confirmation is False


def test_words_containing_negation_letters_are_not_negation():
    check("ما هي الخطوة التالية", "ask_step")  # "ما" = what
    check("أعد ما قلته", "repeat_last")
    check("هل انتهينا من العد", "count_items")


# ---- confirmation reasons

def test_uncertain_event_needs_confirmation():
    result = classify(event("هات الـ clamp", uncertain=True))
    assert result.intent == "request_tool" and result.needs_confirmation
    assert "ASR marked the sentence uncertain" in result.reasons


def test_unknown_tool_is_partial_and_needs_confirmation():
    result = classify_text("هات الحاجة دي")
    assert result.intent == "request_tool" and result.tool is None
    assert result.needs_confirmation and result.confidence < 1.0
    assert any("unknown tool" in r for r in result.reasons)


def test_two_intents_need_confirmation():
    result = classify_text("شغل الـ suction وفين الـ clamp")
    assert result.needs_confirmation
    assert any(r.startswith("several intents") for r in result.reasons)


def test_two_tools_need_confirmation():
    result = classify_text("هات الـ clamp والـ scalpel")
    assert result.needs_confirmation
    assert any(r.startswith("several tools") for r in result.reasons)


def test_partial_rule_needs_confirmation():
    result = check("incision started", "report_step")
    assert result.needs_confirmation and result.confidence == 0.8


def test_weaker_match_does_not_compete():
    # "وقف" + unknown word looks like equipment_action, but dismiss_alert matches fully
    result = check("وقف التنبيه", "dismiss_alert")
    assert result.needs_confirmation is False


def test_no_match_is_other_and_silent():
    for text in ("الجو حر النهارده", "", "ثبت الـ retractor هنا", "Cut the suture"):
        result = classify_text(text)
        assert result.intent == "other" and result.needs_confirmation is False
        assert result.confidence == 0.0


def test_answers():
    for text in ("ايوه", "تمام", "yes", "Okay"):
        check(text, "confirm")
    for text in ("لا", "لأ", "لأ مش كده", "no"):
        result = check(text, "cancel")
        assert result.needs_confirmation is False
    check("تمام هات الـ clamp", "request_tool", "clamp")  # answers must be the whole sentence


def test_deterministic():
    results = {repr(classify_text("عندنا كام clamp بره")) for _ in range(5)}
    assert len(results) == 1


# ---- data files

def test_tool_spellings_resolve_to_one_name():
    tools = load_tools()
    assert tools[("المشرط",)] == "scalpel"
    assert tools[("اداه", "الشفط")] == "suction"


def test_rule_file_loads_and_patterns_parse():
    rules = load_rules()
    assert {"request_tool", "ask_tool_location", "equipment_action"} == rules.needs_tool
    assert {"confirm", "cancel"} == rules.answer_intents
    elements, start, end = parse_pattern("^هات [ال] * {tool}$")
    assert start and end and [e.kind for e in elements] == ["word", "word", "star", "tool"]


def test_bad_tool_file_is_rejected(tmp_path):
    path = tmp_path / "tools.txt"
    path.write_text("clamp = مشبك\nforceps = مشبك\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_tools(path)


def test_development_examples_all_pass():
    from model3_intent.evaluate import DEV_FILES, HELD_OUT_FILE, prompt_texts
    held = prompt_texts(HELD_OUT_FILE) - set().union(*(prompt_texts(p) for p in DEV_FILES))
    dev = [e for e in load_examples() if normalize_text(e[0]) not in held]
    scores = evaluate(dev)
    assert scores["mistakes"] == []


# ---- unclear: a known tool was named but nothing was recognized

@pytest.mark.parametrize("text,tool", [
    ("الـ suction شغال ولا لأ", "suction"),
    ("Is the suction on", "suction"),
    ("غير الـ scalpel ده", "scalpel"),
    ("هو الـ gauze ناقص", "gauze"),
    ("The suction is not working", "suction"),
])
def test_known_tool_without_a_command_is_unclear(text, tool):
    result = check(text, "unclear", tool)
    assert result.needs_confirmation is False and result.matched_rule is None


def test_unclear_with_two_tools_has_no_tool():
    check("الـ clamp والـ scalpel هنا", "unclear", None)


def test_staff_instructions_stay_silent_not_unclear():
    for text in ("شيل الـ retractor", "Remove the clamp", "ركب الـ drain", "اقطع الخيط"):
        result = check(text, "other")
        assert result.reasons[0] == "staff instruction"


def test_a_command_beats_a_staff_rule():
    check("هات الـ clamp وشيل الـ drain", "request_tool", "clamp")


def test_msa_noun_endings_resolve_to_the_tool():
    check("أعطني خيطا جديدا", "request_tool", "suture")
    check("أريد ملقطا", "request_tool", "forceps")
    check("كم مشرطا على الطاولة", "count_items", "scalpel")


def test_new_phrasings():
    check("شوف عدد الـ forceps", "count_items", "forceps")
    check("ما الذي تبقى من الخطوات", "ask_missing")
    check("متجيبش الـ scalpel", "request_tool", "scalpel", negated=True)
    check("لا تعطني المشرط", "request_tool", "scalpel", negated=True)


def test_past_tense_negation():
    check("لسه ما قفلناش الـ incision", "other", negated=True)
    check("هات الـ clamp ولا لأ", "request_tool", "clamp")
