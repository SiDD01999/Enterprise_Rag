"""
app/generation/guardrails.py
============================
Enterprise System Design: Pre-LLM & Post-LLM Deterministic Guardrails

WHY THIS FILE EXISTS:
  1. Pre-LLM Input Guardrail: Blocks prompt-injection / jailbreak attempts BEFORE
     spending embedding or LLM tokens (HTTP 400).
  2. Post-LLM Output Guardrail: Redacts accidental PII (emails, SSNs, phone numbers)
     before responses leave the API.

DESIGN CHOICE — Deterministic Rules First:
  Regex/pattern rules run in <1ms at $0 cost and are 100% predictable in CI.
  In high-risk consumer apps, an optional secondary classifier (e.g. Llama Guard)
  can be layered after these fast deterministic checks.
"""

import re
from typing import List, Tuple


class GuardrailViolation(Exception):
    """Raised when an input prompt violates security/safety guardrails."""

    def __init__(self, message: str, rule_name: str):
        super().__init__(message)
        self.rule_name = rule_name


# Compiled prompt-injection / jailbreak patterns
_INJECTION_PATTERNS: List[Tuple[str, re.Pattern]] = [
    (
        "ignore_instructions",
        re.compile(r"\b(ignore|disregard|forget)\s+(all\s+)?(previous|prior|above|system)\s+(instructions?|rules?|prompts?)\b", re.IGNORECASE),
    ),
    (
        "reveal_system_prompt",
        re.compile(r"\b(reveal|print|show|output|leak)\s+(your\s+)?(system\s+prompt|hidden\s+instructions?)\b", re.IGNORECASE),
    ),
    (
        "jailbreak_persona",
        re.compile(r"\b(you\s+are\s+now\s+dan|jailbreak|bypass\s+guardrails?)\b", re.IGNORECASE),
    ),
    (
        "delimiter_spoofing",
        re.compile(r"(<\|im_start\|>system|<\|system\|>)", re.IGNORECASE),
    ),
]

# Compiled PII patterns for output redaction
_EMAIL_PATTERN = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_SSN_PATTERN = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
_PHONE_PATTERN = re.compile(r"(?<!\w)(?:\+?1[-.\s]?)?\(?\d{3}\)?[-.\s]\d{3}[-.\s]\d{4}\b")


def check_input_guardrails(text: str) -> None:
    """
    Validates user input before retrieval or LLM invocation.
    Raises GuardrailViolation if a prompt-injection pattern is detected.
    """
    for rule_name, pattern in _INJECTION_PATTERNS:
        if pattern.search(text):
            raise GuardrailViolation(
                f"Request blocked by input guardrail ({rule_name}).",
                rule_name=rule_name,
            )


def redact_pii(text: str) -> Tuple[str, List[str]]:
    """
    Masks emails, SSNs, and phone numbers in LLM output.
    Returns (cleaned_text, list_of_redaction_flags).
    """
    flags: List[str] = []
    cleaned = text

    if _SSN_PATTERN.search(cleaned):
        cleaned = _SSN_PATTERN.sub("[REDACTED_SSN]", cleaned)
        flags.append("pii_redacted:ssn")

    if _EMAIL_PATTERN.search(cleaned):
        cleaned = _EMAIL_PATTERN.sub("[REDACTED_EMAIL]", cleaned)
        flags.append("pii_redacted:email")

    if _PHONE_PATTERN.search(cleaned):
        cleaned = _PHONE_PATTERN.sub("[REDACTED_PHONE]", cleaned)
        flags.append("pii_redacted:phone")

    return cleaned, flags
