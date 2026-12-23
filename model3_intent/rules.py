"""Load the plain-text rule files and match one pattern against a sentence."""
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from model2_asr.evaluate import edit_distance

from .normalize import normalize_text, normalize_word

HERE = Path(__file__).parent
TOOLS_FILE = HERE / "tools.txt"
PATTERNS_FILE = HERE / "patterns.txt"
NEGATION_FILE = HERE / "negation.txt"

STAR_MAX = 3
SLOT_SIZES = {"step": (1, 4), "text": (1, 10)}
UNKNOWN_TOOL_CONFIDENCE = 0.6
NEAR_MIN_LETTERS = 4  # shorter words have too many real neighbours


def _lines(path: Path):
    """(line number, text) for every line that is not empty or a comment."""
    for number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        line = line.strip()
        if line and not line.startswith("#"):
            yield number, line


# ---------------- tools

def load_tools(path: Path = TOOLS_FILE) -> dict:
    """{tuple of normalized words: canonical tool}. Article forms included."""
    tools = {}
    for number, line in _lines(path):
        name, spellings = line.split("=", 1)
        name = name.strip()
        for spelling in spellings.replace("،", ",").split(","):
            words = tuple(normalize_text(spelling).split())
            if not words:
                continue
            variants = [words]
            if not words[0].isascii():
                variants += [(article + words[0],) + words[1:]
                             for article in ("ال", "وال", "بال", "لل")]
            for variant in variants:
                if tools.get(variant, name) != name:
                    raise ValueError(f"{path.name}:{number}: '{spelling.strip()}' already "
                                     f"means {tools[variant]}")
                tools[variant] = name
    return tools


def find_tools(words: list, tools: dict) -> dict:
    """{start index: [(end index, canonical tool), ...]} longest first."""
    longest = max((len(key) for key in tools), default=0)
    found = {}
    for start in range(len(words)):
        for size in range(min(longest, len(words) - start), 0, -1):
            name = tools.get(tuple(words[start:start + size]))
            if name:
                found.setdefault(start, []).append((start + size, name))
    return found


# ---------------- negation

@dataclass
class NegationRules:
    words: set = field(default_factory=set)
    phrases: list = field(default_factory=list)  # tuples of words
    prefixes: list = field(default_factory=list)  # (word, first letter of next word)
    circumfixes: list = field(default_factory=list)  # (start, end)
    pairs: list = field(default_factory=list)  # (word, start, end)
    not_after: set = field(default_factory=set)


def load_negation(path: Path = NEGATION_FILE) -> NegationRules:
    rules = NegationRules()
    for number, line in _lines(path):
        kind, *values = [normalize_word(part.strip()) for part in line.split("|")]
        if kind == "word":
            rules.words.add(values[0])
        elif kind == "phrase":
            rules.phrases.append(tuple(values[0].split()))
        elif kind == "prefix":
            rules.prefixes.append((values[0], values[1]))
        elif kind == "circumfix":
            rules.circumfixes.append((values[0], values[1]))
        elif kind == "pair":
            rules.pairs.append((values[0], values[1], values[2]))
        elif kind == "not_after":
            rules.not_after.add(values[0])
        else:
            raise ValueError(f"{path.name}:{number}: unknown kind '{kind}'")
    return rules


def _strip(word: str, start: str, end: str) -> Optional[str]:
    """Inner part of a word wrapped by start...end, if at least 2 letters remain."""
    if word.startswith(start) and word.endswith(end) and len(word) - len(start) - len(end) >= 2:
        return word[len(start):len(word) - len(end)]
    return None


def detect_negation(words: list, rules: NegationRules):
    """(negation cues found, words with negated verbs turned back to their base form)."""
    cues, out = [], list(words)
    for i, word in enumerate(words):
        if i > 0 and words[i - 1] in rules.not_after:
            continue  # "ولا لأ" / "ولا مش": a question, not a negation
        has_next = i + 1 < len(words)
        phrase = next((p for p in rules.phrases
                       if tuple(words[i:i + len(p)]) == p and i + len(p) < len(words)), None)
        if phrase:
            cues.append(" ".join(phrase))
            continue
        matched = False
        for prefix, letter in rules.prefixes:
            if word == prefix and has_next and words[i + 1].startswith(letter) \
                    and len(words[i + 1]) > len(letter) + 1:
                cues.append(f"{word} {words[i + 1]}")
                out[i + 1] = words[i + 1][len(letter):]
                matched = True
                break
        if matched:
            continue
        if word in rules.words and has_next:
            cues.append(word)
            continue
        for start, end in rules.circumfixes:
            stem = _strip(word, start, end)
            if stem:
                cues.append(word)
                out[i] = stem
                break
        else:
            for pair_word, start, end in rules.pairs:
                stem = _strip(words[i + 1], start, end) if word == pair_word and has_next else None
                if stem:
                    cues.append(f"{word} {words[i + 1]}")
                    out[i + 1] = stem
                    break
    return cues, out


# ---------------- misheard words

def _near(word: str, targets: set) -> Optional[str]:
    """The target exactly one letter away from the word, if any."""
    return next((t for t in sorted(targets)
                 if len(t) >= NEAR_MIN_LETTERS and abs(len(t) - len(word)) <= 1
                 and edit_distance(list(word), list(t)) == 1), None)


def near_negations(words: list, rules: NegationRules, known: set) -> list:
    """Words that may be a misheard negation ("nefer", "do nod"): worth asking about."""
    found = [w for w in words if w not in known and _near(w, rules.words)]
    pairs = {"".join(p) for p in rules.phrases if len(p) == 2}
    return found + [f"{a} {b}" for a, b in zip(words, words[1:]) if _near(a + b, pairs)]


def near_tools(words: list, tools: dict, tool_spans: dict, known: set) -> list:
    """Words that may be a misheard tool name ("clamb"), outside the tools already found."""
    inside = {i for start, spans in tool_spans.items() for end, _ in spans for i in range(start, end)}
    targets = {word for key in tools for word in key}
    return [w for i, w in enumerate(words)
            if i not in inside and w not in known and w not in targets and _near(w, targets)]


# ---------------- patterns

@dataclass
class Element:
    kind: str  # "word", "star", "tool", "slot"
    options: tuple = ()
    optional: bool = False
    name: str = ""
    known_only: bool = False  # {tool!}: an unknown word here is no match at all


@dataclass
class Rule:
    intent: str
    pattern: str
    elements: list
    confidence: float = 1.0
    params: dict = field(default_factory=dict)
    anchor_start: bool = False
    anchor_end: bool = False
    line: int = 0

    @property
    def label(self) -> str:
        return f"patterns.txt:{self.line} {self.intent} | {self.pattern}"

    @property
    def has_tool_slot(self) -> bool:
        return any(e.kind == "tool" for e in self.elements)


@dataclass
class RuleSet:
    rules: list
    needs_tool: set
    tool_intents: set
    answer_intents: set
    powered: set = field(default_factory=set)  # tools that can be switched on and off
    doubts: dict = field(default_factory=dict)  # intent -> words that make it doubtful

    def known_words(self) -> set:
        """Every fixed word of every pattern: understood, so not a misheard word."""
        return {option for rule in self.rules for e in rule.elements for option in e.options}


def parse_pattern(pattern: str) -> tuple:
    words = pattern.split()
    anchor_start = bool(words) and words[0] == "^"
    anchor_end = bool(words) and words[-1] == "$"
    if words and words[0].startswith("^") and len(words[0]) > 1:
        anchor_start, words[0] = True, words[0][1:]
    if words and words[-1].endswith("$") and len(words[-1]) > 1:
        anchor_end, words[-1] = True, words[-1][:-1]
    elements = []
    for word in words:
        if word in ("^", "$"):
            continue
        if word == "*":
            elements.append(Element("star"))
        elif word in ("{tool}", "{tool?}", "{tool!}"):
            elements.append(Element("tool", optional=word == "{tool?}", known_only=word == "{tool!}"))
        elif word.startswith("{") and word.endswith("}") and word[1:-1] in SLOT_SIZES:
            elements.append(Element("slot", name=word[1:-1]))
        else:
            optional = word.startswith("[") and word.endswith("]")
            word = word.strip("[]")
            options = tuple(sorted({normalize_word(o) for o in word.split("/") if o}))
            elements.append(Element("word", options=options, optional=optional))
    return elements, anchor_start, anchor_end


def load_rules(path: Path = PATTERNS_FILE) -> RuleSet:
    rules, settings = [], {"needs_tool": set(), "tool_intents": set(), "answer": set(),
                       "powered": set()}
    doubts = {}
    for number, line in _lines(path):
        if line.startswith("@"):
            key, _, values = line[1:].partition(" ")
            if key == "doubt":
                intent, _, options = values.partition(" ")
                doubts.setdefault(intent, set()).update(normalize_word(w) for w in options.split("/"))
                continue
            if key not in settings:
                raise ValueError(f"{path.name}:{number}: unknown setting @{key}")
            settings[key] |= {v.strip() for v in values.split(",") if v.strip()}
            continue
        parts = [part.strip() for part in line.split("|")]
        if len(parts) < 2 or not parts[0] or not parts[1]:
            raise ValueError(f"{path.name}:{number}: expected 'intent | pattern'")
        confidence = float(parts[2]) if len(parts) > 2 and parts[2] else 1.0
        params = {}
        if len(parts) > 3 and parts[3]:
            for item in parts[3].split(","):
                key, value = item.split("=", 1)
                params[key.strip()] = value.strip()
        elements, start, end = parse_pattern(parts[1])
        rules.append(Rule(parts[0], parts[1], elements, confidence, params, start, end, number))
    return RuleSet(rules, settings["needs_tool"], settings["tool_intents"], settings["answer"],
                   settings["powered"], doubts)


@dataclass
class Match:
    rule: Rule
    literals: int = 0
    stars: int = 0
    tool: Optional[str] = None
    tool_span: Optional[tuple] = None
    unknown_tool: Optional[str] = None  # a word sat where a tool was expected
    slots: dict = field(default_factory=dict)  # name -> (start, end) in the word list

    @property
    def confidence(self) -> float:
        if self.unknown_tool is not None:
            return min(self.rule.confidence, UNKNOWN_TOOL_CONFIDENCE)
        return self.rule.confidence

    def score(self) -> tuple:
        """Higher is better: confidence, fixed words, known tool, fewer skipped words, longer slots."""
        slot_size = sum(end - start for start, end in self.slots.values())
        return (self.confidence, self.literals + (1 if self.tool else 0), -self.stars, slot_size)


def match_rule(rule: Rule, words: list, tool_spans: dict) -> Optional[Match]:
    """Best match of one rule anywhere in the sentence, or None."""
    n, best = len(words), None
    elements = rule.elements

    def walk(ei, ti, m):
        nonlocal best
        if ei == len(elements):
            if rule.anchor_end and ti != n:
                return
            if best is None or m.score() > best.score():
                best = m
            return
        e = elements[ei]
        if e.kind == "word":
            if ti < n and _word_matches(words[ti], e.options):
                walk(ei + 1, ti + 1, _copy(m, literals=m.literals + 1))
            if e.optional:
                walk(ei + 1, ti, m)
        elif e.kind == "star":
            for k in range(STAR_MAX + 1):
                if ti + k <= n:
                    walk(ei + 1, ti + k, _copy(m, stars=m.stars + k))
        elif e.kind == "tool":
            for end, name in tool_spans.get(ti, []):
                walk(ei + 1, end, _copy(m, tool=name, tool_span=(ti, end)))
            if e.optional:
                walk(ei + 1, ti, m)
            elif not e.known_only and ti < n and ti not in tool_spans:
                walk(ei + 1, ti + 1, _copy(m, unknown_tool=words[ti]))
        elif e.kind == "slot":
            low, high = SLOT_SIZES[e.name]
            for k in range(low, high + 1):
                if ti + k <= n:
                    walk(ei + 1, ti + k, _copy(m, slots={**m.slots, e.name: (ti, ti + k)}))

    starts = [0] if rule.anchor_start else range(n + 1)
    for start in starts:
        walk(0, start, Match(rule))
    return best


def _word_matches(word: str, options: tuple) -> bool:
    # "و" glued to a word means "and": "وفين الـ clamp" matches "فين"
    return word in options or (word.startswith("و") and len(word) > 2 and word[1:] in options)


def _copy(m: Match, **changes) -> Match:
    values = dict(m.__dict__)
    values.update(changes)
    return Match(**values)
