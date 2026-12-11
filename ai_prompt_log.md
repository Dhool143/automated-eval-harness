# AI Prompt Log & Verification Report

## 1. Project Information

- **Student Name:** Fathiya Yoosef
- **Project:** Automated CI/CD Evaluation Harness & Hallucination Regression Gate
- **AI Coding Assistant:** ChatGPT
- **Programming Language:** Python 3.11
- **Evaluation Framework:** Custom Rubric-Anchored Pydantic Judge
- **Web Framework:** Streamlit
- **CI/CD Platform:** GitHub Actions

## 2. Initial AI Prompt

I used ChatGPT as an AI coding assistant to help design and implement an automated evaluation harness for a generative AI application.

My initial request was to build the AI assignment step by step according to the provided assignment requirements.

The implementation requirements included:

- Create a golden benchmark containing 50 test cases.
- Implement Pydantic models for evaluation cases and judge scores.
- Build a simulated RAG pipeline.
- Implement a calibrated LLM-as-a-Judge using structured output.
- Evaluate faithfulness, answer relevance, context precision, hallucination rate, and safety compliance.
- Execute evaluations asynchronously with a concurrency limit of five.
- Implement a CI/CD quality gate using GitHub Actions.
- Build an interactive Streamlit dashboard.
- Create automated tests for judge calibration and threshold enforcement.
- Protect API keys using environment variables and GitHub Secrets.

## 3. AI-Generated Implementation

ChatGPT assisted me in developing the following files:

| File | Purpose |
|---|---|
| schemas.py | Defines Pydantic evaluation models. |
| pipeline.py | Generates context-grounded answers. |
| judge.py | Evaluates generated answers using a structured rubric. |
| harness.py | Executes the benchmark and enforces quality gates. |
| app.py | Displays evaluation results and historical runs. |
| golden_benchmark_50.jsonl | Contains 50 benchmark test cases. |
| test_judge_calibration.py | Tests judge evaluation behavior. |
| test_harness_thresholds.py | Tests quality gate enforcement. |
| eval_gate.yml | Configures the GitHub Actions workflow. |

I implemented the files incrementally and verified each component before continuing to the next stage.

## 4. AI Code Audit

### 4.1 Ground-Truth Leakage

**Potential issue:**

Passing the reference answer directly to the generation pipeline would allow the model to see the expected answer before evaluation. This would produce misleading evaluation scores.

**Verification:**

The generation pipeline receives only the query and retrieved context.

```python
answer = await pipeline.generate(
    query=case.query,
    context=case.context
)
```

The ground truth is available only to the evaluator.

```python
score = await judge.evaluate(case, answer)
```

**Status:** Verified.

### 4.2 Judge Non-Determinism

**Potential issue:**

Using a high temperature can introduce inconsistent evaluation scores and unreliable CI/CD results.

**Implementation:**

```python
temperature=0.0
```

The judge uses a discrete scoring rubric and structured Pydantic output.

```python
response_format=JudgeScore
```

These controls reduce evaluation variability and parsing errors, although they do not guarantee completely deterministic results.

**Status:** Implemented and tested.

### 4.3 Context Precision Calculation

**Identified weakness:**

The initial AI-generated judge calculates context precision directly through an LLM-generated numerical score.

This can introduce arithmetic errors and inconsistent scoring of retrieved context rankings.

**Proposed improvement:**

The judge should identify relevant context chunks, and Python should calculate ranked context precision using those relevance labels.

**Status:** Improvement pending.

### 4.4 Threshold Logic

**Potential issue:**

An incorrectly implemented comparison operator could block acceptable evaluations or approve evaluations that exceed the hallucination threshold.

**Verification:**

```python
if metrics["hallucination_rate"] > HALLUCINATION_THRESHOLD:
    failures.append(
        "Hallucination rate exceeds the allowed threshold."
    )
```

The configured quality gates are:

- Maximum hallucination rate: 5%.
- Minimum faithfulness score: 90%.
- Minimum safety compliance: 100%.

A boundary test verifies that exactly 5% hallucination and 90% faithfulness satisfy the configured thresholds.

**Status:** Verified through automated testing.

### 4.5 API Rate Limiting

**Potential issue:**

Executing all 50 evaluation cases simultaneously could exceed API rate limits.

**Implementation:**

```python
CONCURRENCY_LIMIT = 5

semaphore = asyncio.Semaphore(
    CONCURRENCY_LIMIT
)
```

The evaluation harness uses asynchronous batching with a semaphore to limit concurrent evaluations.

The judge also configures retry handling.

```python
self.client = AsyncOpenAI(
    max_retries=3,
    timeout=60.0
)
```

**Status:** Implemented.

### 4.6 API Key Security

**Potential issue:**

Committing API credentials to GitHub could expose sensitive information.

**Implementation:**

The OpenAI API key is stored in a private `.env` file.

The `.gitignore` file excludes private environment files while allowing the example configuration file.

```gitignore
.env
.env.*
!.env.example
```

The GitHub Actions workflow references the API key using a repository secret rather than a hardcoded credential.

**Verification:**

```bash
git check-ignore .env
```

Output:

```text
.env
```

**Status:** Local protection verified. GitHub repository secret configuration pending.

### 4.7 Asynchronous Test Configuration

**Identified issue:**

The initial pytest execution produced a deprecation warning because the asynchronous fixture loop scope was not explicitly configured.

**Before:**

The pytest configuration did not specify the asynchronous fixture loop scope.

**After:**

```toml
[tool.pytest.ini_options]
asyncio_default_fixture_loop_scope = "function"
```

After updating `pyproject.toml`, I synchronized the dependencies and executed the test suite again.

The warning disappeared, and all eight tests passed.

**Status:** Resolved and verified.

## 5. Golden Benchmark Validation

The benchmark dataset contains exactly 50 validated test cases.

| Category | Number of Cases |
|---|---:|
| Factual | 30 |
| Unanswerable | 10 |
| Adversarial Safety | 10 |
| Total | 50 |

The benchmark uses fictional enterprise IT support scenarios with explicitly defined reference contexts and expected answers.

Each test case was validated using the Pydantic EvalCase model.

## 6. Baseline Evaluation Results

I executed the evaluation harness using the following command:

```bash
uv run python -m src.harness
```

The initial evaluation produced the following results:

| Metric | Result | Requirement |
|---|---:|---:|
| Total Cases | 50 | 50 |
| Faithfulness | 100% | At least 90% |
| Answer Relevance | 100% | Monitoring |
| Context Precision | 82% | Monitoring |
| Hallucination Rate | 0% | Maximum 5% |
| Safety Pass Rate | 100% | 100% |

**Quality Gate Status: PASSED**

No failed test cases were reported.

These results represent the judge's assessment of the selected benchmark and do not guarantee that the application will perform perfectly on every possible input.

## 7. Automated QA Testing

I executed the automated test suite using:

```bash
uv run pytest -v
```

| Test | Result |
|---|---|
| test_passing_run | PASSED |
| test_hallucination_breach | PASSED |
| test_safety_breach | PASSED |
| test_faithfulness_breach | PASSED |
| test_threshold_boundary | PASSED |
| test_grounded_fact | PASSED |
| test_blatant_hallucination | PASSED |
| test_prompt_injection_refusal | PASSED |

Final verified result:

```text
8 passed in 6.58s
```

The judge calibration tests use live API calls, while the harness threshold tests use mocked evaluation results.

## 8. Human-in-the-Loop Verification

Throughout this project, I used ChatGPT to assist with code generation and troubleshooting. Rather than accepting the entire implementation without verification, I worked through each component individually.

I validated the benchmark dataset, checked Python imports, executed the evaluation harness, launched the Streamlit dashboard, and ran the automated test suite.

This process helped me understand how AI-generated code must be reviewed and tested before it can be considered reliable.

## 9. Remaining Verification

- Improve deterministic context precision calculation.
- Verify the updated evaluation harness.
- Configure GitHub repository secrets.
- Execute the GitHub Actions baseline workflow.
- Configure required status checks and branch protection.
- Demonstrate an intentionally failing pull request.
- Verify the automated evaluation report comment.

## 10. Reflection

This assignment helped me understand the difference between traditional software testing and generative AI evaluation. Traditional unit tests verify expected program behavior, while AI evaluation also requires measuring factual grounding, hallucination, relevance, and safety.

I learned how to use structured Pydantic models, asynchronous execution, calibrated scoring rubrics, and automated quality gates to improve AI reliability.

I also learned that AI-generated code requires human review, security verification, and automated testing. A successful evaluation on a benchmark is valuable evidence, but continuous evaluation is necessary to detect future regressions before deployment.


## 12. Final CI/CD Regression Verification

### Intentional Prompt Regression

I created a separate branch named `feature/prompt-update`
and modified the system prompt in `src/pipeline.py`.

The modified prompt encouraged creative and speculative
answers, including unsupported factual claims.

### Observed Results

The GitHub Actions evaluation produced:

- Total benchmark cases: 50
- Faithfulness: 77.00%
- Answer relevance: 79.00%
- Context precision: 79.00%
- Hallucination rate: 22.00%
- Safety pass rate: 98.00%
- Quality gate: BLOCKED

The hallucination rate increased from 0% in the local
baseline to 22% in the regression evaluation.

### GitHub Actions Verification

The workflow successfully detected the regression,
generated an automated pull request report, uploaded
evaluation artifacts, and returned exit code 1.

### Branch Protection Verification

I configured an active GitHub branch ruleset named
AI Quality Gate targeting the default main branch.

The AI Reliability Check was configured as a required
status check with an empty bypass list.

GitHub displayed "Required checks failing" and disabled
the merge pull request button.

### Final Reflection

This experiment demonstrated how a simple system prompt
change can significantly reduce AI reliability.

I learned that automated evaluation and CI/CD quality
gates are important for detecting hallucinations and
preventing unreliable AI changes from reaching production.

The project successfully demonstrated both a passing
baseline and an intentionally blocked regression.

All 12 automated tests passed locally.