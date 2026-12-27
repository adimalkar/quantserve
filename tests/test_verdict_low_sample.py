"""Regression tests for LOW_SAMPLE verdict below min_ready_samples (#123)."""

from quantserve.shadow.bridge import _compute_verdict
from quantserve.shadow.store import CaptureStore, compute_verdict


def test_compute_verdict_low_sample_for_good_and_bad_parity():
    assert _compute_verdict(matched=3, compared=3, errors=0, incompatible=0) == (100.0, "LOW_SAMPLE")
    assert _compute_verdict(matched=2, compared=3, errors=0, incompatible=0) == (66.7, "LOW_SAMPLE")
    assert _compute_verdict(matched=0, compared=1, errors=0, incompatible=0) == (0.0, "LOW_SAMPLE")
    assert _compute_verdict(matched=3, compared=4, errors=1, incompatible=0) == (75.0, "LOW_SAMPLE")
    assert _compute_verdict(matched=2, compared=3, errors=0, incompatible=0, needs_review=1) == (66.7, "LOW_SAMPLE")


def test_compute_verdict_at_and_above_threshold():
    assert _compute_verdict(matched=5, compared=5, errors=0, incompatible=0) == (100.0, "READY_TO_SWITCH")
    assert _compute_verdict(matched=4, compared=5, errors=0, incompatible=0) == (80.0, "DO_NOT_SWITCH")
    assert _compute_verdict(matched=9, compared=10, errors=0, incompatible=0) == (90.0, "REVIEW_DIVERGENCES")


def test_compute_verdict_preserves_needs_review_rule():
    assert compute_verdict(matched=4, compared=5, errors=0, incompatible=0, needs_review=1, diverged=0) == (
        80.0,
        "REVIEW_DIVERGENCES",
    )
    assert compute_verdict(matched=3, compared=5, errors=0, incompatible=0, needs_review=1, diverged=1) == (
        60.0,
        "DO_NOT_SWITCH",
    )


def test_compute_verdict_preserves_self_baseline_rules():
    baseline = {"compared": 5, "parity_pct": 80.0, "relative_parity_pct": 100.0}
    assert compute_verdict(
        matched=4,
        compared=5,
        errors=0,
        incompatible=0,
        self_baseline=baseline,
        has_hard_defect=False,
    ) == (80.0, "READY_TO_SWITCH")
    assert compute_verdict(
        matched=4,
        compared=5,
        errors=0,
        incompatible=0,
        self_baseline=baseline,
        has_hard_defect=True,
    ) == (80.0, "DO_NOT_SWITCH")
    assert compute_verdict(
        matched=2,
        compared=3,
        errors=0,
        incompatible=0,
        self_baseline=baseline,
        has_hard_defect=False,
    ) == (66.7, "LOW_SAMPLE")


def test_compute_verdict_keeps_do_not_switch_when_only_incompatible():
    assert compute_verdict(matched=0, compared=0, errors=0, incompatible=2) == (0.0, "DO_NOT_SWITCH")
    assert compute_verdict(matched=0, compared=0, errors=0, incompatible=0) == (0.0, "NO_DATA")
    assert compute_verdict(matched=0, compared=1, errors=0, incompatible=0, queued_count=1) == (0.0, "TESTING")


def test_store_summary_low_sample_preserves_counts(tmp_path):
    store = CaptureStore(tmp_path / "shadow.db")
    try:
        for i in range(2):
            cid = store.insert_capture(
                primary_label="primary",
                primary_url="http://127.0.0.1:8000/v1",
                primary_model="gpt-4o",
                messages=[{"role": "user", "content": f"q{i}"}],
                primary_content="hello",
                primary_e2e_ms=10.0,
            )
            matched = i == 0
            store.upsert_shadow_result(
                capture_id=cid,
                candidate_label="cand",
                candidate_url="http://127.0.0.1:8081/v1",
                candidate_model="m",
                content="hello" if matched else "bye",
                diff_status="match" if matched else "diverged",
                failure_type="none" if matched else "text_mismatch",
                similarity_score=1.0 if matched else 0.2,
                diff_details={},
                e2e_ms=10.0,
            )
        summary = store.get_summary("cand")
        assert summary["verdict"] == "LOW_SAMPLE"
        assert summary["compared"] == 2
        assert summary["matched"] == 1
        assert summary["diverged"] == 1
        assert summary["parity_pct"] == 50.0
    finally:
        store.close()
