from model2_asr.evaluate import edit_distance, load_commands, normalize, report_by_type, summarize


def test_spelling_differences_are_ignored():
    assert normalize("إيه الخطوة؟") == normalize("ايه الخطوه")
    assert normalize("هات الـclamp.") == normalize("هات ال Clamp")


def test_edit_distance():
    assert edit_distance(["a", "b", "c"], ["a", "b", "c"]) == 0
    assert edit_distance(["a", "b", "c"], ["a", "x"]) == 2
    assert edit_distance(["a"], []) == 1


def test_summary():
    s = summarize([("هات clamp", "هات clamp", False), ("فين suction", "فين", False)])
    assert "25.0%" in s and "1/2" in s
    assert "WRONG but not marked uncertain: 1/2" in s


def test_command_list():
    commands = load_commands()
    assert sorted(commands) == list(range(1, 37))
    assert {kind for kind, _ in commands.values()} == {"mixed", "msa", "english"}


def test_report_by_type():
    report = report_by_type([("mixed", "a", "a", False), ("english", "b", "c", True)])
    assert "== all ==" in report and "== mixed ==" in report and "== english ==" in report
