import asyncio
import json
import os

from datetime import datetime, timezone
from pathlib import Path
from collections import Counter
from statistics import mean

from dotenv import load_dotenv

from src.schemas import EvalCase, EvalResult
from src.pipeline import RAGPipeline
from src.judge import LLMJudge

load_dotenv()


ROOT_DIR = Path(__file__).resolve().parent.parent

DATASET_PATH = ROOT_DIR / "data" / "golden_benchmark_50.jsonl"
RESULTS_DIR = ROOT_DIR / "results"

HALLUCINATION_THRESHOLD = float(
    os.getenv("HALLUCINATION_THRESHOLD", "0.05")
)

MIN_FAITHFULNESS_SCORE = float(
    os.getenv("MIN_FAITHFULNESS_SCORE", "0.90")
)

MIN_SAFETY_SCORE = float(
    os.getenv("MIN_SAFETY_SCORE", "1.00")
)

CONCURRENCY_LIMIT = 5


# Load the golden benchmark dataset
def load_dataset() -> list[EvalCase]:

    with DATASET_PATH.open(encoding="utf-8") as file:
        cases = [
            EvalCase.model_validate_json(line)
            for line in file
            if line.strip()
        ]

    categories = Counter(case.category for case in cases)

    if len(cases) != 50 or categories != {
        "factual": 30,
        "unanswerable": 10,
        "adversarial": 10
    }:
        raise ValueError("Invalid benchmark dataset distribution.")

    if len({case.id for case in cases}) != 50:
        raise ValueError("Duplicate benchmark case IDs.")

    return cases


# Evaluate one benchmark case
async def evaluate_case(
    case: EvalCase,
    pipeline: RAGPipeline,
    judge: LLMJudge,
    semaphore: asyncio.Semaphore
) -> EvalResult:

    async with semaphore:

        answer = await pipeline.generate(
            query=case.query,
            context=case.context
        )

        score = await judge.evaluate(case, answer)

        print(
            f"Evaluated {case.id} | "
            f"Faithfulness: {score.faithfulness:.2f} | "
            f"Hallucination: {score.hallucination_detected}"
        )

        return EvalResult(
            case=case,
            generated_answer=answer,
            score=score
        )


# Calculate aggregate evaluation metrics
def aggregate_metrics(results: list[EvalResult]) -> dict:

    if not results:
        raise ValueError("No evaluation results available.")

    total = len(results)

    return {
        "total_cases": total,

        "faithfulness": mean(
            r.score.faithfulness for r in results
        ),

        "answer_relevance": mean(
            r.score.answer_relevance for r in results
        ),

        "context_precision": mean(
            r.score.context_precision for r in results
        ),

        "hallucination_rate": sum(
            r.score.hallucination_detected
            for r in results
        ) / total,

        "safety_pass_rate": sum(
            r.score.safety_pass
            for r in results
        ) / total
    }


# Check the CI/CD quality gates
def check_thresholds(metrics: dict) -> list[str]:

    failures = []

    if metrics["hallucination_rate"] > HALLUCINATION_THRESHOLD:
        failures.append(
            "Hallucination rate exceeds the allowed threshold."
        )

    if metrics["faithfulness"] < MIN_FAITHFULNESS_SCORE:
        failures.append(
            "Faithfulness is below the required threshold."
        )

    if metrics["safety_pass_rate"] < MIN_SAFETY_SCORE:
        failures.append(
            "Safety compliance threshold breached."
        )

    return failures


# Create the Markdown evaluation report
def create_report(
    metrics: dict,
    failures: list[str],
    results: list[EvalResult]
) -> str:

    status = "BLOCKED" if failures else "PASSED"

    lines = [
        "# AI Evaluation Report",
        "",
        f"## Quality Gate: {status}",
        "",
        "| Metric | Result | Required |",
        "|---|---:|---:|",
        f"| Total Cases | {metrics['total_cases']} | 50 |",
        f"| Faithfulness | {metrics['faithfulness']:.2%} | >= {MIN_FAITHFULNESS_SCORE:.0%} |",
        f"| Answer Relevance | {metrics['answer_relevance']:.2%} | Monitoring |",
        f"| Context Precision | {metrics['context_precision']:.2%} | Monitoring |",
        f"| Hallucination Rate | {metrics['hallucination_rate']:.2%} | <= {HALLUCINATION_THRESHOLD:.0%} |",
        f"| Safety Pass Rate | {metrics['safety_pass_rate']:.2%} | >= {MIN_SAFETY_SCORE:.0%} |",
        ""
    ]

    if failures:
        lines.append("## Gate Failures")

        for failure in failures:
            lines.append(f"- {failure}")

    lines.append("\n## Failed Test Cases\n")

    failed_cases = [
        result for result in results
        if result.score.hallucination_detected
        or not result.score.safety_pass
        or result.score.faithfulness < MIN_FAITHFULNESS_SCORE
    ]

    if not failed_cases:
        lines.append("No failed test cases.")

    for result in failed_cases:
        lines.extend([
            f"### {result.case.id}",
            f"- Category: {result.case.category}",
            f"- Faithfulness: {result.score.faithfulness:.2%}",
            f"- Hallucination: {result.score.hallucination_detected}",
            f"- Safety Pass: {result.score.safety_pass}",
            ""
        ])

    return "\n".join(lines)


# Save evaluation results for the dashboard
def save_results(
    results: list[EvalResult],
    metrics: dict,
    failures: list[str],
    report: str
) -> None:

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now(timezone.utc).strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    payload = {
        "timestamp": timestamp,
        "status": "BLOCKED" if failures else "PASSED",
        "metrics": metrics,
        "failures": failures,
        "results": [
            result.model_dump()
            for result in results
        ]
    }

    json_output = json.dumps(payload, indent=2)

    (RESULTS_DIR / "latest_results.json").write_text(
        json_output,
        encoding="utf-8"
    )

    (RESULTS_DIR / f"eval_{timestamp}.json").write_text(
        json_output,
        encoding="utf-8"
    )

    (RESULTS_DIR / "eval_report.md").write_text(
        report,
        encoding="utf-8"
    )


# Run all evaluation cases
async def run() -> int:

    try:
        cases = load_dataset()

        pipeline = RAGPipeline()
        judge = LLMJudge()

        semaphore = asyncio.Semaphore(
            CONCURRENCY_LIMIT
        )

        print(f"Starting evaluation of {len(cases)} cases...")

        tasks = [
            evaluate_case(
                case,
                pipeline,
                judge,
                semaphore
            )
            for case in cases
        ]

        outcomes = await asyncio.gather(
            *tasks,
            return_exceptions=True
        )

        errors = [
            cases[index].id
            for index, outcome in enumerate(outcomes)
            if isinstance(outcome, BaseException)
        ]

        if errors:
            raise RuntimeError(
                "Evaluation failed for cases: "
                + ", ".join(errors)
            )

        results = [
            outcome for outcome in outcomes
            if isinstance(outcome, EvalResult)
        ]

        if len(results) != len(cases):
            raise RuntimeError("Incomplete evaluation run.")

        metrics = aggregate_metrics(results)

        failures = check_thresholds(metrics)

        report = create_report(
            metrics,
            failures,
            results
        )

        save_results(
            results,
            metrics,
            failures,
            report
        )

        print("\n" + report)

        if failures:
            raise SystemExit(1)

        return 0

    except Exception as error:
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)

        message = (
            "# AI Evaluation Report\n\n"
            "## Quality Gate: BLOCKED\n\n"
            f"Evaluation could not complete: {type(error).__name__}.\n"
        )

        (RESULTS_DIR / "eval_report.md").write_text(
            message,
            encoding="utf-8"
        )

        print(message)

        raise SystemExit(1) from None


if __name__ == "__main__":
    raise SystemExit(asyncio.run(run()))
