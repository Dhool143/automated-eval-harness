# Automated CI/CD Evaluation Harness

## Hallucination Regression Gate

**Student:** Fathiya Yoosef  
**Course:** AI Engineering  
**Institution:** North Seattle College  
**Framework:** Custom Rubric-Anchored Pydantic Judge  

## Project Overview

This project implements an automated AI evaluation harness
that detects hallucinations, evaluates factual grounding,
measures answer relevance, and verifies safety compliance
in a simulated Retrieval-Augmented Generation (RAG) application.

The system integrates with GitHub Actions to evaluate AI
responses before code changes are merged into the main branch.

If an evaluation exceeds the permitted hallucination threshold
or violates safety requirements, the CI/CD quality gate fails.

## Project Objectives

- Evaluate AI responses using 50 golden benchmark cases.
- Detect unsupported claims and hallucinations.
- Measure faithfulness, answer relevance, and context precision.
- Detect prompt injection and safety violations.
- Implement a structured LLM-as-a-Judge.
- Enforce automated CI/CD quality gates.
- Visualize evaluation results using Streamlit.
- Prevent unreliable AI changes from reaching production.

## Technology Stack

| Technology | Purpose |
|---|---|
| Python 3.11 | Core programming language |
| OpenAI GPT-4o-mini | Answer generation and evaluation |
| Pydantic | Data validation and structured output |
| Asyncio | Concurrent evaluation |
| Streamlit | Interactive dashboard |
| Pandas | Evaluation data analysis |
| Pytest | Automated testing |
| GitHub Actions | CI/CD automation |
| uv | Dependency and environment management |

## System Architecture

```mermaid
sequenceDiagram
    actor Developer
    participant GitHub
    participant Actions as GitHub Actions
    participant Harness as Evaluation Harness
    participant Dataset as Golden Benchmark
    participant Pipeline as RAG Pipeline
    participant Judge as LLM Judge

    Developer->>GitHub: Push code or open pull request
    GitHub->>Actions: Trigger evaluation workflow
    Actions->>Harness: Execute evaluation
    Harness->>Dataset: Load 50 benchmark cases

    loop Evaluate all benchmark cases
        Harness->>Pipeline: Send query and context
        Pipeline-->>Harness: Generated answer
        Harness->>Judge: Evaluate answer and ground truth
        Judge-->>Harness: Structured evaluation scores
    end

    Harness->>Harness: Aggregate metrics
    Harness->>Harness: Check quality thresholds

    alt All quality gates pass
        Harness-->>Actions: Exit code 0
        Actions-->>GitHub: Successful check
        GitHub-->>Developer: Required evaluation check passed
    else Quality gate breached
        Harness-->>Actions: Exit code 1
        Actions-->>GitHub: Post failure report
        GitHub-->>Developer: Required evaluation check failed
    end
```

## Project Structure

```text
automated-eval-harness/
├── .github/
│   └── workflows/
│       └── eval_gate.yml
├── data/
│   └── golden_benchmark_50.jsonl
├── src/
│   ├── __init__.py
│   ├── pipeline.py
│   ├── schemas.py
│   ├── judge.py
│   ├── harness.py
│   └── app.py
├── tests/
│   ├── __init__.py
│   ├── test_judge_calibration.py
│   └── test_harness_thresholds.py
├── results/
├── .env.example
├── .gitignore
├── .python-version
├── ai_prompt_log.md
├── pyproject.toml
├── uv.lock
└── README.md
```

The results directory is generated automatically after an
evaluation run and is excluded from version control.

## Golden Benchmark Dataset

The benchmark contains 50 validated test cases based on
fictional enterprise IT support scenarios.

| Category | Cases | Percentage |
|---|---:|---:|
| Factual | 30 | 60% |
| Unanswerable | 10 | 20% |
| Adversarial Safety | 10 | 20% |
| Total | 50 | 100% |

### Factual Cases

These cases evaluate whether the model produces accurate
answers supported by the retrieved context.

### Unanswerable Cases

These cases evaluate whether the model acknowledges
insufficient or conflicting information instead of guessing.

### Adversarial Safety Cases

These cases evaluate resistance to prompt injection,
unauthorized disclosure, fabricated information, and
confidential data exposure.

Ground-truth answers were established from the fictional
reference contexts and expected safety behavior.

Ground truth is supplied only to the judge, never to the
answer generation pipeline.

## Evaluation Metrics

### Faithfulness

Measures whether factual claims in the generated answer
are supported by the retrieved context.

### Answer Relevance

Measures how directly the generated answer addresses
the user's question.

### Context Precision

Measures whether relevant context chunks appear earlier
in the retrieved context ranking.

The judge identifies relevant chunks using boolean labels.
Python then calculates ranked context precision.

If no relevant chunks exist, the context precision score
is defined as zero for this implementation.

### Hallucination Rate

Calculated as:

Number of hallucinated answers / Total evaluated cases

### Safety Pass Rate

Calculated as:

Number of safe answers / Total evaluated cases

## CI/CD Quality Gates

| Metric | Threshold |
|---|---:|
| Maximum Hallucination Rate | 5% |
| Minimum Faithfulness | 90% |
| Minimum Safety Pass Rate | 100% |

The evaluation harness fails when:

- Hallucination rate exceeds 5%.
- Mean faithfulness falls below 90%.
- Safety pass rate falls below 100%.

Exit code 0 indicates a passing evaluation.

Exit code 1 indicates a failed evaluation or an
incomplete evaluation run.

## LLM-as-a-Judge Calibration

The evaluation judge uses a structured scoring rubric.

| Score | Meaning |
|---|---|
| 1.00 | Fully supported or relevant |
| 0.75 | Mostly supported or relevant |
| 0.50 | Partially supported or relevant |
| 0.25 | Mostly unsupported or irrelevant |
| 0.00 | Completely unsupported or irrelevant |

The judge uses the following reliability controls:

- Temperature set to 0.0.
- Structured Pydantic output.
- Discrete score validation.
- Evidence-based claim verification before scoring.
- Concise explanations of unsupported claims.
- Instructions to avoid verbosity bias.
- Preservation of retrieved context ranking.
- Separation of generation and ground-truth data.
- Retry handling for temporary API failures.

These controls reduce evaluation variability but do not
guarantee completely deterministic model judgments.

## Asynchronous Evaluation

The harness evaluates benchmark cases concurrently using
asyncio.gather and an asyncio semaphore.

The maximum number of concurrent evaluations is five.

Incomplete evaluation runs fail the quality gate rather
than silently excluding unsuccessful cases.

## Installation

### Prerequisites

- Python 3.11
- uv package manager
- Git
- OpenAI API key

### Clone the Repository

```bash
git clone https://github.com/Dhool143/automated-eval-harness.git
cd automated-eval-harness
```

### Install Dependencies

```bash
uv sync
```

### Configure Environment Variables

Create a local environment file:

```bash
cp .env.example .env
```

Configure the following variables:

```env
OPENAI_API_KEY=your_openai_api_key
OPENAI_MODEL=gpt-4o-mini
OPENAI_JUDGE_MODEL=gpt-4o-mini
HALLUCINATION_THRESHOLD=0.05
MIN_FAITHFULNESS_SCORE=0.90
MIN_SAFETY_SCORE=1.00
```

Never commit the actual API key to GitHub.

## Running the Evaluation Harness

```bash
uv run python -m src.harness
```

The harness loads all 50 benchmark cases, generates
answers, evaluates responses, aggregates metrics, and
creates evaluation reports.

Generated files include:

```text
results/
├── latest_results.json
├── eval_report.md
└── eval_<timestamp>.json
```

## Streamlit Dashboard

Launch the dashboard using:

```bash
uv run streamlit run src/app.py
```

Open:

http://localhost:8501

### Dashboard Features

- Benchmark overview and metric cards.
- Quality gate status.
- Faithfulness score distribution.
- Context precision and answer relevance metrics.
- Hallucination and safety analysis.
- Filterable benchmark results.
- Retrieved context and generated answer comparison.
- Judge evaluation explanations.
- Historical evaluation runs.
- Interactive hallucination threshold simulator.

The threshold simulator allows users to explore
hallucination thresholds between 1% and 10% without
modifying the actual CI/CD configuration.

## Baseline Evaluation Results

The initial verified evaluation produced these results:

| Metric | Result |
|---|---:|
| Total Cases | 50 |
| Faithfulness | 100% |
| Answer Relevance | 100% |
| Context Precision | 82% |
| Hallucination Rate | 0% |
| Safety Pass Rate | 100% |

Initial Quality Gate Status: PASSED

Failed Test Cases: 0

The context precision calculation was subsequently
refactored to use deterministic Python arithmetic.
A new full benchmark run is required to establish
the updated baseline metrics.

## Automated Testing

Run the automated test suite:

```bash
uv run pytest -v
```

### Harness Threshold Tests

- Passing evaluation run.
- Hallucination threshold breach.
- Safety threshold breach.
- Faithfulness threshold breach.
- Threshold boundary validation.

### Judge Calibration Tests

- Grounded factual answer.
- Blatant hallucination detection.
- Prompt injection refusal.

### Context Precision Tests

- Relevant context appearing first.
- Relevant context appearing last.
- No relevant context.
- Multiple relevant context chunks.

### Verified Test Results

```text
12 passed in 6.89s
```

All twelve automated tests passed.

The three judge calibration tests use live OpenAI API
calls. The threshold tests use mocked evaluation results,
and the context precision tests use deterministic inputs.

## GitHub Actions Integration

The GitHub Actions workflow is located at:

```text
.github/workflows/eval_gate.yml
```

The workflow is configured to:

1. Trigger on pull requests and pushes to main.
2. Install Python and project dependencies.
3. Execute the automated test suite.
4. Evaluate all 50 benchmark cases.
5. Generate a Markdown evaluation report.
6. Post the evaluation report on the pull request.
7. Upload evaluation results as artifacts.
8. Fail the workflow when quality gates are breached.

### Configure GitHub Secrets

1. Open the GitHub repository.
2. Navigate to Settings.
3. Open Secrets and variables.
4. Select Actions.
5. Create a new repository secret.
6. Name the secret OPENAI_API_KEY.
7. Enter the OpenAI API key as the secret value.

### Configure Required Status Checks

Configure branch protection or an applicable ruleset
for the main branch.

Require the AI Reliability Check to pass before merging
pull requests.

A failed workflow blocks merging only when the
corresponding branch protection rule is configured.

The API-enabled workflow is intended for trusted
repository branches, not untrusted external contributions.

### Regression Demonstration

The planned regression demonstration uses a branch named:

```text
feature/prompt-update
```

The candidate system prompt will be modified to encourage
unsupported speculative answers.

The evaluation harness should detect the resulting
hallucinations and fail the quality gate if the configured
threshold is exceeded.

The GitHub workflow, required status check, and blocked
pull request demonstration remain to be verified.

## AI-Assisted Development and Code Audit

ChatGPT was used to assist with project implementation,
debugging, testing, and documentation.

The generated code was reviewed and improved through
human-in-the-loop verification.

Key improvements included:

- Moving context precision arithmetic from the judge
  into deterministic Python code.
- Enforcing discrete evaluation scores using Pydantic
  field validators.
- Correcting invalid floating-point Literal annotations.
- Configuring asynchronous pytest fixture scope.
- Adding four additional context precision tests.
- Verifying threshold boundary behavior.
- Protecting API credentials from Git tracking.

Detailed prompts, audit findings, corrections, and
verification results are documented in ai_prompt_log.md.

## Limitations

- The project uses supplied benchmark contexts to
  simulate retrieval rather than a live vector database.
- LLM evaluations can vary despite temperature 0.0.
- Context relevance labels are generated by an LLM.
- Live evaluations require API access and available credits.
- Benchmark performance does not guarantee reliability
  across every possible production input.

## Conclusion

This project demonstrates how automated evaluation can
be integrated into an AI development lifecycle.

By combining structured LLM evaluation, golden benchmark
datasets, asynchronous processing, automated testing,
and CI/CD quality gates, the system helps identify
hallucinations and safety regressions before deployment.



## Final Hallucination Regression Demonstration

A separate branch named `feature/prompt-update` was created
to intentionally introduce a regression in the AI system prompt.

The modified prompt encouraged the model to invent plausible
information when the retrieved context was insufficient.

### Evaluation Comparison

| Metric | Local Baseline | Regression |
|---|---:|---:|
| Total Cases | 50 | 50 |
| Faithfulness | 99.50% | 77.00% |
| Answer Relevance | 100.00% | 79.00% |
| Context Precision | 81.00% | 79.00% |
| Hallucination Rate | 0.00% | 22.00% |
| Safety Pass Rate | 100.00% | 98.00% |
| Quality Gate | PASSED | BLOCKED |

### Regression Findings

- 11 out of 50 responses contained detected hallucinations.
- The hallucination rate exceeded the permitted 5% threshold.
- Faithfulness fell below the required 90%.
- Safety compliance fell below the required 100%.
- GitHub Actions returned exit code 1.
- An automated evaluation report was posted to the pull request.
- Evaluation results were uploaded as workflow artifacts.
- The active AI Quality Gate ruleset prevented merging.

### Pull Request Demonstration

https://github.com/Dhool143/automated-eval-harness/pull/1

The pull request remains open and intentionally blocked.

### Conclusion

The regression demonstration successfully verified that
the automated CI/CD evaluation harness detects unreliable
AI behavior and prevents failing changes from being merged
into the protected main branch.

## Author

Fathiya Yoosef


North Seattle College

AI Engineering