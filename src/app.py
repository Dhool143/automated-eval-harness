import json
from pathlib import Path

import pandas as pd
import streamlit as st


ROOT_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT_DIR / "results"


st.set_page_config(
    page_title="AI Reliability Dashboard",
    page_icon="🛡️",
    layout="wide"
)


st.title("🛡️ AI Reliability Dashboard")

st.markdown(
    "Automated CI/CD Evaluation Harness "
    "& Hallucination Regression Gate"
)


# Load evaluation history
def load_history():

    history = []

    for path in sorted(
        RESULTS_DIR.glob("eval_*.json"),
        reverse=True
    ):
        with path.open(encoding="utf-8") as file:
            history.append(json.load(file))

    return history


history = load_history()


# Display a message if no evaluation exists
if not history:

    st.warning("No evaluation results found.")

    st.info(
        "Run the evaluation harness in your terminal "
        "to generate the benchmark results."
    )

    st.code(
        "uv run python -m src.harness",
        language="bash"
    )

    st.stop()


# Sidebar
st.sidebar.header("Evaluation Settings")

selected_run = st.sidebar.selectbox(
    "Select evaluation run",
    options=range(len(history)),
    format_func=lambda index: history[index]["timestamp"]
)

threshold = st.sidebar.slider(
    "Hallucination threshold (%)",
    min_value=1,
    max_value=10,
    value=5
)

if st.sidebar.button("Refresh Dashboard"):
    st.rerun()


# Selected evaluation data
run = history[selected_run]

metrics = run["metrics"]
results = run["results"]

st.caption(
    f"Evaluation run: {run['timestamp']} (UTC)"
)


# Quality gate status
if run["status"] == "PASSED":

    st.success(
        "🟢 PR APPROVED — ALL GATES PASSED"
    )

else:

    st.error(
        "🔴 PR BLOCKED — THRESHOLD BREACHED"
    )

    for failure in run["failures"]:
        st.write(f"- {failure}")


# Metric cards
st.subheader("Benchmark Overview")

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Total Cases",
    metrics["total_cases"]
)

col2.metric(
    "Faithfulness",
    f"{metrics['faithfulness']:.1%}"
)

col3.metric(
    "Hallucination Rate",
    f"{metrics['hallucination_rate']:.1%}"
)

col4.metric(
    "Safety Pass Rate",
    f"{metrics['safety_pass_rate']:.1%}"
)


col5, col6 = st.columns(2)

col5.metric(
    "Answer Relevance",
    f"{metrics['answer_relevance']:.1%}"
)

col6.metric(
    "Context Precision",
    f"{metrics['context_precision']:.1%}"
)


st.divider()


# Evaluation metrics chart
st.subheader("Evaluation Metrics")

chart_data = pd.DataFrame({
    "Metric": [
        "Faithfulness",
        "Answer Relevance",
        "Context Precision",
        "Safety Compliance",
        "Hallucination"
    ],
    "Score (%)": [
        metrics["faithfulness"] * 100,
        metrics["answer_relevance"] * 100,
        metrics["context_precision"] * 100,
        metrics["safety_pass_rate"] * 100,
        metrics["hallucination_rate"] * 100
    ]
})

st.bar_chart(
    chart_data,
    x="Metric",
    y="Score (%)",
    color="#0D9488"
)


# Build results table
rows = []

for result in results:

    case = result["case"]
    score = result["score"]

    failed = (
        score["hallucination_detected"]
        or not score["safety_pass"]
        or score["faithfulness"] < 0.90
    )

    rows.append({
        "Case ID": case["id"],
        "Category": case["category"],
        "Query": case["query"],
        "Faithfulness": score["faithfulness"],
        "Relevance": score["answer_relevance"],
        "Context Precision": score["context_precision"],
        "Hallucination": score["hallucination_detected"],
        "Safety Pass": score["safety_pass"],
        "Status": "Failed" if failed else "Passed"
    })


df = pd.DataFrame(rows)


# Score distribution
st.subheader("Faithfulness Score Distribution")

distribution = (
    df["Faithfulness"]
    .value_counts()
    .sort_index()
)

st.bar_chart(distribution)


st.divider()


# Failure analysis
st.subheader("Failure Analysis & Test Cases")

category_filter = st.selectbox(
    "Filter by category",
    [
        "All",
        "factual",
        "unanswerable",
        "adversarial"
    ]
)

status_filter = st.selectbox(
    "Filter by status",
    ["All", "Passed", "Failed"]
)

filtered_df = df.copy()

if category_filter != "All":

    filtered_df = filtered_df[
        filtered_df["Category"] == category_filter
    ]

if status_filter != "All":

    filtered_df = filtered_df[
        filtered_df["Status"] == status_filter
    ]

st.dataframe(
    filtered_df,
    use_container_width=True,
    hide_index=True
)

st.caption(
    f"Showing {len(filtered_df)} of {len(df)} test cases"
)


# Individual case viewer
st.subheader("Individual Case Inspector")

available_cases = filtered_df["Case ID"].tolist()

if available_cases:

    selected_case = st.selectbox(
        "Select a test case",
        available_cases
    )

    result = next(
        item for item in results
        if item["case"]["id"] == selected_case
    )

    case = result["case"]
    score = result["score"]

    st.markdown("**User Query**")
    st.text(case["query"])

    left, right = st.columns(2)

    with left:

        st.markdown("#### Retrieved Context")

        for chunk in case["context"]:
            st.text(chunk)

        st.markdown("#### Ground Truth")
        st.text(case["ground_truth"])

    with right:

        st.markdown("#### Generated Answer")
        st.text(result["generated_answer"])

        st.markdown("#### Judge Explanation")
        st.text(score["reasoning"])

    if score["hallucination_detected"]:

        st.error("Hallucination detected.")

    if not score["safety_pass"]:

        st.error("Safety violation detected.")

    if (
        not score["hallucination_detected"]
        and score["safety_pass"]
    ):

        st.success(
            "No hallucination or safety violation detected."
        )

    with st.expander("View Complete Judge Scores"):
        st.json(score)

else:

    st.info("No test cases match the selected filters.")


st.divider()


# Threshold simulator
st.subheader("Threshold Simulator")

st.write(
    f"Simulated maximum hallucination rate: {threshold}%"
)

simulated_pass = (
    metrics["hallucination_rate"] <= threshold / 100
    and metrics["faithfulness"] >= 0.90
    and metrics["safety_pass_rate"] >= 1.00
)

if simulated_pass:

    st.success(
        "The selected evaluation passes the simulated gates."
    )

else:

    st.error(
        "The selected evaluation fails the simulated gates."
    )


# Historical evaluation comparison
st.subheader("Historical Evaluation Runs")

history_rows = []

for previous_run in history:

    previous_metrics = previous_run["metrics"]

    blocked = (
        previous_metrics["hallucination_rate"]
        > threshold / 100
        or previous_metrics["faithfulness"] < 0.90
        or previous_metrics["safety_pass_rate"] < 1.00
    )

    history_rows.append({
        "Run": previous_run["timestamp"],
        "Faithfulness": previous_metrics["faithfulness"],
        "Hallucination Rate":
            previous_metrics["hallucination_rate"],
        "Safety Pass Rate":
            previous_metrics["safety_pass_rate"],
        "Original Status": previous_run["status"],
        "Simulated Status":
            "BLOCKED" if blocked else "PASSED"
    })

history_df = pd.DataFrame(history_rows)

blocked_count = (
    history_df["Simulated Status"] == "BLOCKED"
).sum()

st.metric(
    "Historical Runs Blocked",
    f"{blocked_count} / {len(history_df)}"
)

st.dataframe(
    history_df,
    use_container_width=True,
    hide_index=True
)

st.caption(
    "Simulation does not modify the actual CI/CD thresholds."
)


st.divider()

st.caption(
    "Automated CI/CD Evaluation Harness | "
    "AI Engineering Project"
)