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
