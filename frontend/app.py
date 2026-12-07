"""Main Streamlit Dashboard entrypoint for Prompt Versioning & Regression Testing."""

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import pandas as pd
import plotly.express as px
import streamlit as st

from frontend.api_client import BackendClient, get_backend_url

st.set_page_config(
    page_title="Prompt Regression Tester | LLM-as-a-Judge",
    page_icon="🧪",
    layout="wide",
)


def init_sidebar() -> BackendClient:
    st.sidebar.title("🧪 Prompt Eval Lab")
    backend_url = st.sidebar.text_input("Backend API URL", value=get_backend_url())
    client = BackendClient(base_url=backend_url)
    try:
        health = client.health()
        if health.get("status") == "ok":
            st.sidebar.success("Backend Connected")
    except Exception as exc:
        st.sidebar.error(f"Backend Offline: {exc}")
        st.sidebar.info("Start FastAPI with:\n`uvicorn backend.main:app --reload`")
    return client


client = init_sidebar()

st.title("Prompt Versioning & Regression Testing Using LLM-as-a-Judge")
st.caption(
    "Systematically version prompts, execute identical test collections, evaluate responses with an "
    "independent LLM judge, and catch regressions before deployment."
)

try:
    prompts = client.list_prompts()
    collections = client.list_collections()
    runs = client.list_runs()
    regressions = client.list_regressions()
except Exception as exc:
    st.warning(f"Unable to load dashboard summary from backend: {exc}")
    st.stop()

total_versions = sum(len(p.get("versions", [])) for p in prompts)
total_cases = sum(len(c.get("test_cases", [])) for c in collections)

col1, col2, col3, col4, col5 = st.columns(5)
col1.metric("Prompt Families", len(prompts))
col2.metric("Prompt Versions", total_versions)
col3.metric("Test Cases", total_cases)
col4.metric("Evaluation Runs", len(runs))
col5.metric("Regression Reports", len(regressions))

st.divider()

left, right = st.columns([1.2, 1])

with left:
    st.subheader("Recent Evaluation Runs")
    if runs:
        df_runs = pd.DataFrame(
            [
                {
                    "Run ID": r["id"],
                    "Prompt": f"{r['prompt_name']} (v{r['version_number']})",
                    "Collection": r["collection_name"],
                    "Generator": r["generator_model"],
                    "Judge": r["judge_model"],
                    "Avg Score": r.get("avg_score_label") or r["avg_weighted_score"],
                    "Pass Rate": r.get("pass_rate_display") or f"{r.get('passed_cases', 0)}/{r.get('total_cases', 0)} passed",
                    "Status": r["status"],
                }
                for r in runs
            ]
        )
        st.dataframe(df_runs, use_container_width=True, hide_index=True)
    else:
        st.info("No evaluation runs recorded yet. Go to **Run and Evaluate** in the sidebar to launch your first run.")

with right:
    st.subheader("Score Trend Across Prompt Versions")
    scored_runs = [r for r in runs if r["avg_weighted_score"] is not None]
    if scored_runs:
        df_trend = pd.DataFrame(
            [
                {
                    "Run": f"Run #{r['id']} (v{r['version_number']})",
                    "Version": f"v{r['version_number']}",
                    "Avg Weighted Score": r["avg_weighted_score"],
                    "Prompt": r["prompt_name"],
                    "Started": r["started_at"],
                }
                for r in reversed(scored_runs)
            ]
        )
        fig = px.line(
            df_trend,
            x="Run",
            y="Avg Weighted Score",
            color="Prompt",
            markers=True,
            range_y=[0, 10.5],
        )
        fig.add_hline(y=7.0, line_dash="dash", line_color="green", annotation_text="Pass Threshold (7.0)")
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Score trends will appear once at least one evaluation run completes.")

st.divider()
st.subheader("Recent Regression Reports")
if regressions:
    df_reg = pd.DataFrame(
        [
            {
                "Report ID": rep["id"],
                "Baseline Run": f"#{rep['baseline_run_id']}",
                "Candidate Run": f"#{rep['candidate_run_id']}",
                "Completeness": rep.get("completeness_status", "COMPLETE"),
                "Aligned (K)": rep.get("aligned_case_count", len(rep.get("case_results", []))),
                "Baseline Avg": rep["baseline_avg_score"],
                "Candidate Avg": rep["candidate_avg_score"],
                "Avg Delta": rep["avg_score_delta"],
                "Base Pass": rep.get("baseline_pass_rate_display") or f"{rep['baseline_pass_rate']}%",
                "Cand Pass": rep.get("candidate_pass_rate_display") or f"{rep['candidate_pass_rate']}%",
                "Improved": rep["improved_count"],
                "Regressed": rep["regressed_count"],
                "Critical": rep["critical_regression_count"],
                "Errored": rep.get("errored_count", 0),
                "Status": rep["overall_status"],
            }
            for rep in regressions
        ]
    )
    st.dataframe(df_reg, use_container_width=True, hide_index=True)
else:
    st.info("No regression reports yet. Compare two evaluation runs in **Regression Analysis**.")
