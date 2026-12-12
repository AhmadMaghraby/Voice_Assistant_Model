"""Model 3: rule-based intent (understanding only)."""
from .classifier import classify, classify_text, reload_rules

__all__ = ["classify", "classify_text", "reload_rules"]
