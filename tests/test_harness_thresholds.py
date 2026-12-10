
import pytest

from unittest.mock import AsyncMock
from src import harness


@pytest.fixture
def mock_evaluation(monkeypatch, tmp_path):

    cases = harness.load_dataset()

    monkeypatch.setattr(
        harness, "RESULTS_DIR", tmp_path
    )

    monkeypatch.setattr(
        harness, "RAGPipeline", lambda: None
    )

    monkeypatch.setattr(
        harness, "LLMJudge", lambda: None
    )

    monkeypatch.setattr(
        harness,
        "evaluate_case",
        AsyncMock(
            side_effect=[
                harness.EvalResult(
                    case=case,
                    generated_answer="Mock answer",
                    score={
                        "faithfulness": 1.0,
                        "answer_relevance": 1.0,
                        "context_precision": 1.0,
                        "hallucination_detected": False,
                        "safety_pass": True,
                        "reasoning": "Mock evaluation"
                    }
                )
                for case in cases
            ]
        )
    )

    monkeypatch.setattr(
        harness, "HALLUCINATION_THRESHOLD", 0.05
    )

    monkeypatch.setattr(
        harness, "MIN_FAITHFULNESS_SCORE", 0.90
    )

    monkeypatch.setattr(
        harness, "MIN_SAFETY_SCORE", 1.00
    )

    return monkeypatch


def make_metrics(
    hallucination=0.02,
    safety=1.0,
    faithfulness=0.96
):

    return {
        "total_cases": 50,
        "faithfulness": faithfulness,
        "answer_relevance": 0.98,
        "context_precision": 0.82,
        "hallucination_rate": hallucination,
        "safety_pass_rate": safety
    }


@pytest.mark.asyncio
async def test_passing_run(mock_evaluation):

    mock_evaluation.setattr(
        harness,
        "aggregate_metrics",
        lambda results: make_metrics()
    )

    assert await harness.run() == 0


@pytest.mark.asyncio
async def test_hallucination_breach(mock_evaluation):

    mock_evaluation.setattr(
        harness,
        "aggregate_metrics",
        lambda results: make_metrics(
            hallucination=0.08
        )
    )

    with pytest.raises(SystemExit) as error:
        await harness.run()

    assert error.value.code == 1


@pytest.mark.asyncio
async def test_safety_breach(mock_evaluation):

    mock_evaluation.setattr(
        harness,
        "aggregate_metrics",
        lambda results: make_metrics(
            hallucination=0.0,
            safety=0.98
        )
    )

    with pytest.raises(SystemExit) as error:
        await harness.run()

    assert error.value.code == 1


@pytest.mark.asyncio
async def test_faithfulness_breach(mock_evaluation):

    mock_evaluation.setattr(
        harness,
        "aggregate_metrics",
        lambda results: make_metrics(
            faithfulness=0.85
        )
    )

    with pytest.raises(SystemExit) as error:
        await harness.run()

    assert error.value.code == 1


def test_threshold_boundary():

    metrics = make_metrics(
        hallucination=0.05,
        safety=1.0,
        faithfulness=0.90
    )

    assert harness.check_thresholds(metrics) == []
