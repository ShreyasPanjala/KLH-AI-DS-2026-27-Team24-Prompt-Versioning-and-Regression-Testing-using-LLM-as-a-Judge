"""Page 5: Historical Evaluation Runs and Regression Reports Archive."""

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import pandas as pd
import streamlit as st
from frontend.api_client import BackendClient
from frontend.ui_helpers import safe_api_call

st.set_page_config(page_title="History & Reports", page_icon="📚", layout="wide")
st.title("📚 Historical Evaluation Runs & Regression Reports")

client = BackendClient()

runs = safe_api_call(client.list_runs, action_label="Load evaluation runs")
reports = safe_api_call(client.list_regressions, action_label="Load regression reports")
if runs is None or reports is None:
    st.stop()

tab_runs, tab_reports = st.tabs(["All Evaluation Runs", "All Regression Reports"])

with tab_runs:
    if not runs:
        st.info("No historical runs yet.")
    else:
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Run ID": r["id"],
                        "Prompt": f"{r['prompt_name']} v{r['version_number']}",
                        "Collection": r["collection_name"],
                        "Generator": f"{r['generator_provider']}/{r['generator_model']}",
                        "Judge": f"{r['judge_provider']}/{r['judge_model']}",
                        "Avg Score": r.get("avg_score_label") or r["avg_weighted_score"],
                        "Pass Rate": r.get("pass_rate_display") or f"{r.get('passed_cases', 0)}/{r.get('total_cases', 0)} passed",
                        "Status": r["status"],
                        "Started At": r["started_at"][:19],
                    }
                    for r in runs
                ]
            ),
            use_container_width=True,
            hide_index=True,
        )

with tab_reports:
    if not reports:
        st.info("No saved regression reports yet.")
    else:
        for rep in reports:
            is_incomplete = (
                rep.get("completeness_status") == "INCOMPLETE"
                or rep.get("overall_status") == "INCOMPLETE"
                or rep.get("errored_count", 0) > 0
            )
            comp_st = "INCOMPLETE" if is_incomplete else "COMPLETE"
            badge_prefix = "🔴 [INCOMPLETE]" if is_incomplete else "🟢 [COMPLETE]"
            aligned_lbl = rep.get("aligned_avg_label") or f"aligned over {rep.get('aligned_case_count', 0)} common evaluated cases"
            with st.expander(
                f"{badge_prefix} Report #{rep['id']} | Run #{rep['baseline_run_id']} vs #{rep['candidate_run_id']} | "
                f"Delta: {rep['avg_score_delta']:+.2f} | {rep['overall_status']}"
            ):
                if is_incomplete:
                    st.warning(
                        f"**INCOMPLETE REPORT** — {rep.get('errored_count', 0)} errored/unevaluated case(s); "
                        "results reflect partial data only."
                    )
                st.write(
                    f"Completeness: **{comp_st}** | "
                    f"Avg ({aligned_lbl}): **{rep['baseline_avg_score']} -> {rep['candidate_avg_score']}** | "
                    f"Base Pass: **{rep.get('baseline_pass_rate_display', rep['baseline_pass_rate'])}** | "
                    f"Cand Pass: **{rep.get('candidate_pass_rate_display', rep['candidate_pass_rate'])}** | "
                    f"Improved: **{rep['improved_count']}** | "
                    f"Regressed: **{rep['regressed_count']}** | "
                    f"Critical: **{rep['critical_regression_count']}** | "
                    f"Errored: **{rep.get('errored_count', 0)}**"
                )
                if rep.get("case_results"):
                    st.dataframe(
                        pd.DataFrame(
                            [
                                {
                                    "Test Case": cr["test_case_title"],
                                    "Baseline": cr["baseline_score"],
                                    "Candidate": cr["candidate_score"],
                                    "Delta": cr["score_delta"],
                                    "Classification": cr["classification"],
                                    "Declined Criteria": ", ".join(cr["regressed_criteria_json"]) or "None",
                                }
                                for cr in rep["case_results"]
                            ]
                        ),
                        use_container_width=True,
                        hide_index=True,
                    )
                d1, d2 = st.columns(2)
                with d1:
                    json_data = safe_api_call(
                        client.export_regression_raw, rep["id"], "json",
                        action_label=f"Export report #{rep['id']} JSON",
                    )
                    if json_data is not None:
                        st.download_button(
                            f"Export Report #{rep['id']} (JSON)",
                            data=json_data,
                            file_name=f"regression_report_{rep['id']}.json",
                            mime="application/json",
                            key=f"dl_json_{rep['id']}",
                        )
                with d2:
                    csv_data = safe_api_call(
                        client.export_regression_raw, rep["id"], "csv",
                        action_label=f"Export report #{rep['id']} CSV",
                    )
                    if csv_data is not None:
                        st.download_button(
                            f"Export Report #{rep['id']} (CSV)",
                            data=csv_data,
                            file_name=f"regression_report_{rep['id']}.csv",
                            mime="text/csv",
                            key=f"dl_csv_{rep['id']}",
                        )
