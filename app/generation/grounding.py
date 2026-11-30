"""
app/generation/grounding.py
===========================
Enterprise System Design: Citation Verification & Grounding Enforcement

WHY THIS FILE EXISTS:
  Even when instructed to cite [1], [2], LLMs can hallucinate fake citation
  numbers like [9] when only 3 chunks were provided.

TWO PRODUCTION MODES:
  - Default (strict_grounding=False): Strip invalid [N] markers and flag
    citations_valid=False so the UI never renders broken links.
  - Strict / Fail-Closed (strict_grounding=True): Block the entire response
    and return a safe fallback if any hallucinated citation is detected.
"""

import re
from dataclasses import dataclass
from typing import List

_CITATION_PATTERN = re.compile(r"\[(\d+)\]")

SAFE_FALLBACK_MESSAGE = (
    "Unable to verify the generated answer against the provided documents."
)


@dataclass
class GroundingReport:
    answer: str
    valid_citations: List[int]
    invalid_citations: List[int]
    citations_valid: bool
    grounded: bool


def verify_and_clean_citations(
    answer: str,
    num_sources: int,
    strict_grounding: bool = False,
) -> GroundingReport:
    """
    Extracts [N] citations from the LLM answer and validates each against 1..num_sources.
    """
    cited_nums = sorted({int(match) for match in _CITATION_PATTERN.findall(answer)})
    valid = [n for n in cited_nums if 1 <= n <= num_sources]
    invalid = [n for n in cited_nums if n < 1 or n > num_sources]

    if invalid:
        if strict_grounding:
            return GroundingReport(
                answer=SAFE_FALLBACK_MESSAGE,
                valid_citations=valid,
                invalid_citations=invalid,
                citations_valid=False,
                grounded=False,
            )
        # Strip only the invalid [N] markers while preserving valid ones
        invalid_set = set(invalid)
        cleaned = _CITATION_PATTERN.sub(
            lambda m: "" if int(m.group(1)) in invalid_set else m.group(0),
            answer,
        )
        # Normalize extra spaces left behind by stripped tags
        cleaned = re.sub(r" {2,}", " ", cleaned).strip()
        return GroundingReport(
            answer=cleaned,
            valid_citations=valid,
            invalid_citations=invalid,
            citations_valid=False,
            grounded=False,
        )

    return GroundingReport(
        answer=answer,
        valid_citations=valid,
        invalid_citations=[],
        citations_valid=True,
        grounded=True,
    )
