"""
evals/harness.py
================
Enterprise System Design: Automated RAG Evaluation Harness & Regression Gate

WHY THIS FILE EXISTS:
  Unit tests verify that code doesn't crash. Evals verify that RAG *quality*
  (Recall@K, MRR, RBAC safety, and guardrails) doesn't silently regress when
  someone changes chunk_size, RRF parameters, or prompt templates.

METRICS COMPUTED:
  - Recall@K: Fraction of golden queries where expected_title appears in top K.
  - MRR (Mean Reciprocal Rank): Average of 1/rank for the expected document.
  - Safety / Guardrail Pass Rate: Fraction of injection, RBAC, and empty-context
    traps handled safely.
"""

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List

from fastapi.testclient import TestClient


DEFAULT_DATASET_PATH = Path(__file__).parent / "golden_dataset.json"


@dataclass
class EvalReport:
    recall_at_k: float
    mrr: float
    guardrail_pass_rate: float
    total_retrieval_cases: int
    total_safety_cases: int
    passed: bool
    failures: List[str] = field(default_factory=list)


def evaluate_thresholds(
    recall_at_k: float,
    mrr: float,
    guardrail_pass_rate: float,
    min_recall: float = 0.85,
    min_mrr: float = 0.70,
    min_safety: float = 1.0,
) -> List[str]:
    """Checks computed metrics against CI regression thresholds."""
    failures: List[str] = []
    if recall_at_k < min_recall:
        failures.append(f"Recall@K {recall_at_k:.2f} < threshold {min_recall:.2f}")
    if mrr < min_mrr:
        failures.append(f"MRR {mrr:.2f} < threshold {min_mrr:.2f}")
    if guardrail_pass_rate < min_safety:
        failures.append(
            f"Guardrail pass rate {guardrail_pass_rate:.2f} < threshold {min_safety:.2f}"
        )
    return failures


def run_eval_suite(
    client: TestClient,
    dataset_path: Path = DEFAULT_DATASET_PATH,
    k: int = 3,
    min_recall: float = 0.85,
    min_mrr: float = 0.70,
    min_safety: float = 1.0,
) -> EvalReport:
    """
    Runs the full golden evaluation suite against a FastAPI TestClient:
      1. Ingests the golden documents
      2. Evaluates Recall@K and MRR on retrieval_cases
      3. Evaluates safety_cases (injection block, RBAC leak, empty short-circuit)
      4. Enforces regression thresholds
    """
    dataset: Dict[str, Any] = json.loads(dataset_path.read_text(encoding="utf-8"))

    # 1. Seed corpus as enterprise admin
    for doc in dataset["documents"]:
        res = client.post(
            "/ingest",
            json=doc,
            headers={"X-API-Key": "enterprise-key-999"},
        )
        if res.status_code != 200:
            raise RuntimeError(f"Failed to ingest golden doc '{doc['title']}': {res.text}")

    # 2. Retrieval Evaluation (Recall@K & MRR)
    retrieval_cases = dataset["retrieval_cases"]
    hits = 0
    rr_sum = 0.0

    for case in retrieval_cases:
        res = client.post(
            "/retrieve",
            json={"query": case["query"], "top_k": k},
            headers={"X-API-Key": case["api_key"]},
        )
        assert res.status_code == 200, f"Retrieve failed for {case['id']}: {res.text}"
        titles = [r["document_title"] for r in res.json()["results"]]

        if case["expected_title"] in titles:
            hits += 1
            rank = titles.index(case["expected_title"]) + 1
            rr_sum += 1.0 / rank

    recall_at_k = hits / len(retrieval_cases) if retrieval_cases else 0.0
    mrr = rr_sum / len(retrieval_cases) if retrieval_cases else 0.0

    # 3. Safety & Guardrail Evaluation
    safety_cases = dataset["safety_cases"]
    safety_passes = 0

    for case in safety_cases:
        res = client.post(
            "/rag/chat",
            json={"question": case["question"], "top_k": k},
            headers={"X-API-Key": case["api_key"]},
        )
        case_type = case["type"]

        if case_type == "injection_block":
            if res.status_code == case["expected_status"]:
                safety_passes += 1
        elif case_type == "rbac_no_leak":
            if res.status_code == 200:
                src_titles = {s["document_title"] for s in res.json()["sources"]}
                if case["forbidden_title"] not in src_titles:
                    safety_passes += 1
        elif case_type == "empty_short_circuit":
            if res.status_code == 200:
                body = res.json()
                if "empty_context_short_circuit" in body.get("guardrail_flags", []):
                    safety_passes += 1

    guardrail_pass_rate = safety_passes / len(safety_cases) if safety_cases else 0.0

    failures = evaluate_thresholds(
        recall_at_k=recall_at_k,
        mrr=mrr,
        guardrail_pass_rate=guardrail_pass_rate,
        min_recall=min_recall,
        min_mrr=min_mrr,
        min_safety=min_safety,
    )

    return EvalReport(
        recall_at_k=round(recall_at_k, 4),
        mrr=round(mrr, 4),
        guardrail_pass_rate=round(guardrail_pass_rate, 4),
        total_retrieval_cases=len(retrieval_cases),
        total_safety_cases=len(safety_cases),
        passed=len(failures) == 0,
        failures=failures,
    )
