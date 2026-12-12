"""Turn known Arabic spellings of English terms back into the English term.

Only exact whole-word matches from aliases.txt; nothing is guessed, because
picking the wrong instrument is worse than leaving the word as heard.
"""
import re
import unicodedata
from pathlib import Path

ALIASES_FILE = Path(__file__).with_name("aliases.txt")


def load_aliases(path: Path = ALIASES_FILE) -> dict:
    """{arabic spelling: english term}"""
    aliases = {}
    if not path.exists():
        return aliases
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        term, spellings = line.split("=", 1)
        for spelling in re.split("[,،]", spellings):
            if spelling.strip():
                aliases[" ".join(spelling.split())] = term.strip()
    return {
        unicodedata.normalize("NFC", spelling): unicodedata.normalize("NFC", term)
        for spelling, term in aliases.items()
    }


def apply_aliases(text: str, aliases: dict) -> str:
    if not aliases:
        return text
    text = unicodedata.normalize("NFC", text)
    aliases = {
        unicodedata.normalize("NFC", spelling): unicodedata.normalize("NFC", term)
        for spelling, term in aliases.items()
    }
    # longest first, so a two-word spelling wins over a shorter one
    options = "|".join(r"\s+".join(map(re.escape, s.split()))
                       for s in sorted(aliases, key=len, reverse=True))
    # optional article: "ال", "الـ", with or without a space after it
    pattern = re.compile(rf"(?<!\w)(?P<article>الـ*\s*)?(?P<word>{options})(?!\w)")

    def replace(match):
        term = aliases[" ".join(match["word"].split())]
        return f"الـ {term}" if match["article"] else term

    return pattern.sub(replace, text)
