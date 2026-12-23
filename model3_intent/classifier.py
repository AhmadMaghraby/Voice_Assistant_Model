"""Model 3: PerceptionEvent -> IntentResult, using the rule files only.

Understanding only. Nothing is executed here; Module 4 decides what to do.
"""
from functools import lru_cache
from typing import Optional

from shared.contracts import IntentResult, PerceptionEvent

from .normalize import display_span, tokenize
from .rules import (detect_negation, find_tools, load_negation, load_rules, load_tools, match_rule,
                    near_negations, near_tools)

OTHER = "other"
UNCLEAR = "unclear"  # a known tool was mentioned but no command was recognized
EQUIPMENT = "equipment_action"
STAFF = "staff_instruction"  # said to the team, not to the assistant: treated as "other"


@lru_cache(maxsize=1)
def _data():
    return load_rules(), load_tools(), load_negation()


def reload_rules() -> None:
    """Re-read the data files (after editing them while the program runs)."""
    _data.cache_clear()


def classify(event: PerceptionEvent) -> IntentResult:
    text = event.normalized_transcript or event.raw_transcript or ""
    return classify_text(text, uncertain=event.uncertain, event_id=event.event_id)


def classify_text(text: str, uncertain: bool = False,
                  event_id: Optional[str] = None) -> IntentResult:
    ruleset, tools, negation = _data()
    tokens = tokenize(text)
    words = [t.norm for t in tokens]
    cues, match_words = detect_negation(words, negation)
    tool_spans = find_tools(match_words, tools)
    normalized = " ".join(words)

    matches = [m for m in (match_rule(r, match_words, tool_spans) for r in ruleset.rules) if m]
    reasons = []
    if cues:
        reasons.append("negation: " + ", ".join(cues))

    # a command rule beats a staff-instruction rule; staff-only sentences stay silent
    commands = [m for m in matches if m.rule.intent != STAFF]
    if not commands:
        reasons.insert(0, "staff instruction" if matches else "no rule matched")
        mentioned = {name for spans in tool_spans.values() for _, name in spans}
        if not matches and mentioned and not cues:
            # the doctor named a tool but we did not understand what he wants: ask, do not guess
            reasons[0] = "tool mentioned but no command recognized"
            return IntentResult(intent=UNCLEAR, tool=next(iter(mentioned)) if len(mentioned) == 1 else None,
                                step=None, negated=False, confidence=0.0, needs_confirmation=False,
                                reasons=reasons, matched_rule=None, text=normalized,
                                source_event_id=event_id)
        return IntentResult(intent=OTHER, tool=None, step=None, negated=bool(cues),
                            confidence=0.0, needs_confirmation=False, reasons=reasons,
                            matched_rule=matches[0].rule.label if matches else None,
                            text=normalized, source_event_id=event_id)
    matches = commands

    # best match of each intent, then the best intent
    per_intent = {}
    for m in matches:
        if m.rule.intent not in per_intent or m.score() > per_intent[m.rule.intent].score():
            per_intent[m.rule.intent] = m
    ranked = sorted(per_intent.values(), key=lambda m: m.score(), reverse=True)
    best = ranked[0]
    intent = best.rule.intent
    rivals = [m.rule.intent for m in ranked[1:] if m.confidence >= best.confidence]

    tool = _tool(best, intent, ruleset, tool_spans)
    mentioned = {name for spans in tool_spans.values() for _, name in spans}
    step = None
    params = dict(best.rule.params)
    if "step" in best.slots:
        start, end = best.slots["step"]
        step = " ".join(match_words[start:end])
    if "text" in best.slots:
        start, end = best.slots["text"]
        params["text"] = display_span(text, tokens[start].index, tokens[end - 1].index)

    confirm = False
    is_answer = intent in ruleset.answer_intents
    if uncertain:
        confirm = True
        reasons.append("ASR marked the sentence uncertain")
    if rivals:
        confirm = True
        reasons.append("several intents matched: " + ", ".join([intent] + rivals))
    if best.unknown_tool:
        confirm = True
        reasons.append(f"unknown tool word '{best.unknown_tool}'")
    elif intent in ruleset.needs_tool and tool is None:
        confirm = True
        reasons.append("no tool found")
    if intent == EQUIPMENT and tool is not None and tool not in ruleset.powered:
        confirm = True
        reasons.append(f"{tool} cannot be switched on or off")
    doubts = [w for w in match_words if w in ruleset.doubts.get(intent, ())]
    if doubts:
        confirm = True
        reasons.append("may be about something else: " + ", ".join(doubts))
    if intent in ruleset.tool_intents and len(mentioned) > 1:
        confirm = True
        reasons.append("several tools mentioned: " + ", ".join(sorted(mentioned)))
    if cues and not is_answer:
        confirm = True
    known = ruleset.known_words()
    maybe_negation = near_negations(words, negation, known) if not cues else []
    if maybe_negation:
        confirm = True
        reasons.append("possible misheard negation: " + ", ".join(maybe_negation))
    maybe_tools = near_tools(match_words, tools, tool_spans, known)
    if intent in ruleset.tool_intents and maybe_tools:
        confirm = True
        reasons.append("possible misheard tool: " + ", ".join(maybe_tools))
    if best.confidence < 1.0 and not best.unknown_tool:
        confirm = True
        reasons.append(f"partial match (confidence {best.confidence})")

    # in a yes/no answer the "no" is the answer itself, not a negated command
    return IntentResult(intent=intent, tool=tool, step=step, negated=bool(cues) and not is_answer,
                        confidence=best.confidence, needs_confirmation=confirm,
                        reasons=reasons, matched_rule=best.rule.label, text=normalized,
                        source_event_id=event_id, params=params)


def _tool(best, intent, ruleset, tool_spans) -> Optional[str]:
    if intent not in ruleset.tool_intents:
        return None
    if best.rule.has_tool_slot:
        return best.tool
    names = {name for spans in tool_spans.values() for _, name in spans}
    return names.pop() if len(names) == 1 else None
