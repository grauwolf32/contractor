from types import SimpleNamespace

from contractor_runtime.telemetry.metrics import MetricsState


def test_usage_tracks_unpriced_selected_models_even_after_missing_responses() -> None:
    metrics = MetricsState(
        phase_models={
            "main": "A",
            "compaction": "B",
            "finalization": "A",
            "summarization": "C",
        }
    )
    metrics.record_model_call()
    metrics.record_model_usage(
        SimpleNamespace(prompt_token_count=900, candidates_token_count=100, total_token_count=1000)
    )
    metrics.record_model_call(phase="compaction")
    metrics.record_model_usage(
        SimpleNamespace(prompt_token_count=100, candidates_token_count=20, total_token_count=120),
        phase="compaction",
    )
    metrics.record_model_call(phase="finalization")
    metrics.record_summarizer_attempt(
        succeeded=True,
        model_calls=1,
        input_tokens=2,
        output_tokens=3,
        total_tokens=8,
        token_usage_unavailable=0,
    )
    report = metrics.build_report(report_id="tokens", duration_ms=1).metrics
    assert report.phase_models == metrics.phase_models
    assert report.llm_cost.calls == 4 and not report.llm_cost.groups
    assert report.total_tokens == 1120
    assert report.model_phases.finalization.token_usage_unavailable == 1
    assert report.model_phases.summarization.total_tokens == 8


def test_model_free_and_invalid_selection_do_not_invent_token_groups() -> None:
    metrics = MetricsState(phase_models={"main": "x" * 257, "compaction": "B"})
    assert metrics.build_report(report_id="empty", duration_ms=1).metrics.phase_models is None
    metrics.record_model_call()
    assert metrics.build_report(report_id="unknown", duration_ms=1).metrics.phase_models is None
