"""Text normalization used only for matching (Arabic, English and mixed).

The ASR term aliases (and their NFC handling) run first, so a known Arabic
spelling of an English term is matched like the English term.
"""
import re
import unicodedata
from dataclasses import dataclass

from model2_asr.aliases import apply_aliases, load_aliases

ALIASES = load_aliases()

DIACRITICS = re.compile("[ؐ-ًؚ-ٰٟۖ-ۭ]")
TATWEEL = "ـ"
LETTERS = str.maketrans({
    "أ": "ا",  # أ -> ا
    "إ": "ا",  # إ -> ا
    "آ": "ا",  # آ -> ا
    "ٱ": "ا",  # ٱ -> ا
    "ى": "ي",  # ى -> ي
    "ة": "ه",  # ة -> ه
})
DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")
ARABIC = "؀-ۿ"
# a standalone article ("الـ clamp" -> "ال") and English articles carry no meaning here
DROP = {"ال", "وال", "بال", "فال", "لل", "the", "a", "an"}


@dataclass
class Token:
    display: str  # as written (after aliases), for echoing back to the doctor
    norm: str  # used for matching
    index: int  # position among all words, dropped ones included


def normalize_word(word: str) -> str:
    word = DIACRITICS.sub("", word.lower()).replace(TATWEEL, "")
    return word.translate(LETTERS).translate(DIGITS)


def _words(text: str) -> list:
    # diacritics go first: they are not letters, so "شغّل" would be cut in two below
    text = DIACRITICS.sub("", unicodedata.normalize("NFC", text or ""))
    text = apply_aliases(text, ALIASES)
    text = re.sub("['’`]", "", text)  # don't -> dont
    text = re.sub(r"[^\w\s]|_", " ", text)  # punctuation, Arabic ، ؟ ؛ included
    # "الـclamp": split Arabic letters glued to Latin ones
    text = re.sub(rf"([{ARABIC}])([A-Za-z])", r"\1 \2", text)
    text = re.sub(rf"([A-Za-z])([{ARABIC}])", r"\1 \2", text)
    return text.split()


def tokenize(text: str) -> list:
    tokens = []
    for index, word in enumerate(_words(text)):
        norm = normalize_word(word)
        if norm and norm not in DROP:
            tokens.append(Token(word, norm, index))
    return tokens


def normalize_text(text: str) -> str:
    return " ".join(token.norm for token in tokenize(text))


def display_span(text: str, first: int, last: int) -> str:
    """Words first..last (Token.index values) as written, articles included."""
    return " ".join(_words(text)[first:last + 1])
