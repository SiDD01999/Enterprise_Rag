from evals.harness import evaluate_thresholds, run_eval_suite


def test_eval_regression_gate_passes(client):
    """CI Regression Gate: fails build if Recall@3, MRR, or Guardrail Pass Rate drops."""
    report = run_eval_suite(
        client=client,
        k=3,
        min_recall=0.85,
        min_mrr=0.70,
        min_safety=1.0,
    )
    assert report.passed, f"Eval regression gate failed: {report.failures}"
    assert report.recall_at_k >= 0.85
    assert report.mrr >= 0.70
    assert report.guardrail_pass_rate == 1.0


def test_eval_threshold_gate_blocks_regressions():
    """Verifies the regression gate accurately flags metric drops."""
    failures = evaluate_thresholds(
        recall_at_k=0.50,
        mrr=0.40,
        guardrail_pass_rate=0.67,
        min_recall=0.85,
        min_mrr=0.70,
        min_safety=1.0,
    )
    assert len(failures) == 3
    assert any("Recall@K" in f for f in failures)
    assert any("MRR" in f for f in failures)
    assert any("Guardrail" in f for f in failures)
