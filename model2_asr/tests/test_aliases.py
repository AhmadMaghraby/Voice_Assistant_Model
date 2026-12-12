from model2_asr.aliases import apply_aliases, load_aliases

ALIASES = load_aliases()


def fix(text):
    return apply_aliases(text, ALIASES)


def test_known_spellings():
    assert fix("فين الساكشن") == "فين الـ suction"
    assert fix("ناولنا الفور سيبس") == "ناولنا الـ forceps"
    assert fix("هات كلامب.") == "هات clamp."
    assert fix("متشيلش الـ كلامب") == "متشيلش الـ clamp"


def test_real_words_are_left_alone():
    for text in ("هذه الكلام", "هذا الكلب الجديد", "ساكشنات", "حتاني السادشر"):
        assert fix(text) == text


def test_no_aliases():
    assert apply_aliases("فين الساكشن", {}) == "فين الساكشن"


def test_arabic_canonical_unicode_and_exact_word_matching():
    nfc_spelling = "\u0625\u0628\u0631\u0629"
    nfd_spelling = "\u0627\u0655\u0628\u0631\u0629"
    aliases = {nfc_spelling: "needle"}
    assert apply_aliases(nfd_spelling, aliases) == "needle"
    assert apply_aliases("\u0643" + nfc_spelling, aliases) == "\u0643" + nfc_spelling


def test_alias_file_reads_utf8_arabic(tmp_path):
    path = tmp_path / "aliases.txt"
    path.write_text("needle = \u0625\u0628\u0631\u0629\n", encoding="utf-8")
    aliases = load_aliases(path)
    assert aliases == {"\u0625\u0628\u0631\u0629": "needle"}
