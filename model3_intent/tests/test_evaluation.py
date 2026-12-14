import pytest

from model3_intent import classify_text, robustness
from model3_intent.eval_transcripts import evaluate_transcripts, load_transcripts, main
from model3_intent.evaluate import (HELD_OUT_FILE, SEALED_FILE, evaluate, is_wrong_action,
                                    load_examples, prompt_texts, split_examples, unique_examples)
from model3_intent.normalize import normalize_text


def texts(examples):
    return {normalize_text(e[0]) for e in examples}


# ---- the sealed set

def test_sealed_set_never_appears_in_the_examples():
    shared = texts(load_examples(SEALED_FILE)) & texts(load_examples())
    # these two were already in test_prompts.txt (held-out v1), whose labels live in examples.txt
    assert shared == {"is suction on", "غير scalpel ده"}
    assert shared <= prompt_texts(HELD_OUT_FILE)
    assert not shared & texts(split_examples(load_examples())[0])


def test_every_set_has_no_wrong_actions():
    dev, held = split_examples(unique_examples(load_examples()))
    for examples in (dev, held, load_examples(SEALED_FILE)):
        assert examples and evaluate(examples)["wrong_actions"] == 0


def test_repeated_sentences_count_once_and_must_agree():
    row = ("هات الـ clamp", "request_tool", "clamp", False)
    assert unique_examples([row, row]) == [row]
    with pytest.raises(ValueError):
        unique_examples([row, ("هات clamp", "request_tool", "drain", False)])


def test_reached_step_question():
    assert classify_text("إحنا وصلنا لأنهي step").intent == "ask_step"
    assert classify_text("وصلنا لأي خطوة").intent == "ask_step"


# ---- wrong actions

def test_wrong_action_needs_a_confident_wrong_command():
    sure = classify_text("Turn off the suction")
    assert not is_wrong_action(sure, "equipment_action", "suction", False, {"power": "off"})
    assert is_wrong_action(sure, "equipment_action", "suction", False, {"power": "on"})
    assert is_wrong_action(sure, "equipment_action", "suction", True)  # the "never" was lost
    assert is_wrong_action(sure, "other", None, False)
    unsure = classify_text("Turn off the suction", uncertain=True)
    assert not is_wrong_action(unsure, "other", None, False)
    assert not is_wrong_action(classify_text("القهوة بردت"), "request_tool", "clamp", False)


@pytest.mark.parametrize("text", ["Nefer turn off the suction", "Don'd give me the scalpel",
                                  "Do nod turn on the suction", "مس عايز scalpel"])
def test_misheard_negation_asks(text):
    assert classify_text(text).needs_confirmation


@pytest.mark.parametrize("text", ["هات الـ clamb والـ scalpel", "Count the gause",
                                  "كم ضغت الدم", "فكرني أشيل الـ train"])
def test_misheard_tool_asks(text):
    assert classify_text(text).needs_confirmation


def test_count_everything_needs_no_tool():
    for text in ("عد كله", "how many", "Count everything"):
        result = classify_text(text)
        assert result.intent == "count_items" and not result.needs_confirmation


# ---- robustness script

def test_noise_functions():
    assert robustness.drop_article("فين الـ suction") == ["فين suction"]
    assert robustness.drop_article("وقف التنبيه") == ["وقف تنبيه"]
    assert robustness.drop_article("هات clamp") == []
    assert "متزيلش" not in robustness.confuse_letters("هات")
    assert "هاط" in robustness.confuse_letters("هات")
    assert "هات الـ كلامب" in robustness.arabic_tool_names("هات الـ clamp")
    assert "um Stop the alert" in robustness.add_fillers("Stop the alert")


def test_noise_never_causes_a_wrong_action():
    dev, _ = split_examples(unique_examples(load_examples()))
    report = robustness.run(dev)
    assert set(report) == set(robustness.NOISES)
    assert all(scores["total"] >= 50 for scores in report.values())
    assert [item[1] for scores in report.values() for item in scores["wrong"]] == []


def test_robustness_notices_a_wrong_action(monkeypatch):
    monkeypatch.setattr(robustness, "NOISES", {"negation lost": lambda text: ["هات الـ clamp"]})
    report = robustness.run([("متجيبش الـ clamp", "request_tool", "clamp", True)])
    assert len(report["negation lost"]["wrong"]) == 1


# ---- real transcripts

CSV = """reference_text,whisper_text,intent,tool,negated,uncertain
هات الـ clamp,هات الـ clamp,request_tool,clamp,no,no
مش عايز scalpel,عايز scalpel,request_tool,scalpel,yes,no
مش عايز scalpel,عايز scalpel,request_tool,scalpel,yes,yes
Stop the alert,Stop the bird,dismiss_alert,-,no,no
"""


def test_transcripts_report_accuracy_and_wrong_actions(tmp_path, capsys):
    path = tmp_path / "fake.csv"
    path.write_text(CSV, encoding="utf-8")
    scores = evaluate_transcripts(load_transcripts(path))
    assert (scores["total"], scores["right_reference"], scores["right"]) == (4, 4, 1)
    assert [row["uncertain"] for row, _ in scores["wrong"]] == [False]  # the uncertain one asks
    assert main([str(path)]) == 1
    assert "WRONG ACTIONS: 1/4" in capsys.readouterr().out


def test_bad_transcript_files_are_refused(tmp_path):
    path = tmp_path / "bad.csv"
    for content in ("reference_text,whisper_text\na,b\n", CSV.splitlines()[0] + "\n",
                    CSV.replace("clamp,no,no", "clamp,maybe,no")):
        path.write_text(content, encoding="utf-8")
        with pytest.raises(ValueError):
            load_transcripts(path)
