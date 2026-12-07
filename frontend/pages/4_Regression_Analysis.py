"""Page 4: Regression Comparison Engine & Diagnostic Visualizations."""

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from frontend.api_client import BackendClient
from frontend.ui_helpers import safe_api_call

st.set_page_config(page_title="Regression Analysis", page_icon="📉", layout="wide")
st.title("📉 Regression Detection & Version Comparison")

client = BackendClient()

runs = safe_api_call(client.list_runs, action_label="Load evaluation runs")
if runs is None:
    st.stop()

running_runs = [r for r in runs if r["status"] in ("RUNNING", "PENDING")]
if running_runs:
    running_ids = ", ".join(f"#{r['id']}" for r in running_runs)
    st.info(f"Evaluation run(s) {running_ids} are currently in progress and will be available for comparison once completed.")

completed_runs = [
    r for r in runs
    if r["completed_cases"] > 0 and r["status"] not in ("RUNNING", "PENDING")
]
if len(completed_runs) < 2:
    st.info("At least two finished evaluation runs are required before comparing versions in **Regression Analysis**.")
    st.stop()

run_map = {
    f"Run #{r['id']} | {r['prompt_name']} v{r['version_number']} | {r['collection_name']} | Avg {r['avg_weighted_score']}": r
    for r in completed_runs
}
run_labels = list(run_map.keys())

col1, col2 = st.columns(2)
with col1:
    base_label = st.selectbox("Baseline Run (Older / Reference)", run_labels, index=min(1, len(run_labels) - 1))
with col2:
    cand_label = st.selectbox("Candidate Run (Newer Version)", run_labels, index=0)

base_run = run_map[base_label]
cand_run = run_map[cand_label]

with st.expander("Regression Threshold Settings", expanded=False):
    t1, t2, t3, t4 = st.columns(4)
    overall_drop = t1.number_input("Overall Drop Threshold", value=-0.5, max_value=0.0, step=0.1)
    criterion_drop = t2.number_input("Criterion Drop Threshold", value=-2, max_value=0, step=1)
    min_pass = t3.number_input("Minimum Pass Score", value=7.0, min_value=0.0, max_value=10.0, step=0.5)
    fail_crit = t4.checkbox("Fail on New Critical Error", value=True)

if st.button("Compare Runs & Detect Regressions", type="primary"):
    new_report = safe_api_call(
        client.compare_runs,
        baseline_run_id=base_run["id"],
        candidate_run_id=cand_run["id"],
        thresholds={
            "overall_drop_threshold": overall_drop,
            "criterion_drop_threshold": int(criterion_drop),
            "fail_on_new_critical_error": fail_crit,
            "min_pass_score": min_pass,
        },
        action_label="Compare runs",
    )
    if new_report is not None:
        st.session_state["active_report"] = new_report

report = st.session_state.get("active_report")
if not report:
    existing_reports = safe_api_call(client.list_regressions, action_label="Load regression reports")
    if existing_reports:
        report = existing_reports[0]

if not report:
    st.stop()

st.divider()
status = report["overall_status"]
completeness = report.get("completeness_status", "COMPLETE" if report.get("errored_count", 0) == 0 else "INCOMPLETE")
if status == "PASS":
    st.success(f"Overall Regression Gate: **{status}** (`{completeness}`)")
elif status == "INCOMPLETE":
    st.error(
        f"Overall Regression Gate: **{status}** (`{completeness}`) — "
        f"{report.get('errored_count', 0)} errored/incomplete case(s) across compared runs; cannot mark COMPLETE or PASS."
    )
elif "CRITICAL" in status:
    st.error(f"Overall Regression Gate: **{status}** (`{completeness}`)")
else:
    st.warning(f"Overall Regression Gate: **{status}** (`{completeness}`)")

errored_count = report.get("errored_count", 0)
errored_case_ids = report.get("errored_case_ids", [])
if errored_count > 0:
    st.warning(
        f"**Errored / Incomplete Cases Detected (`{errored_count}`):** "
        f"Test Case ID(s): `{errored_case_ids}` | "
        f"Baseline errored: `{report.get('baseline_errored_count', 0)}` "
        f"(`{report.get('baseline_errored_case_ids', [])}`), "
        f"Candidate errored: `{report.get('candidate_errored_count', 0)}` "
        f"(`{report.get('candidate_errored_case_ids', [])}`)."
    )

parity_warnings = report.get("parity_warnings", [])
if parity_warnings:
    st.warning("**Comparison Parity Warnings:**\n" + "\n".join(f"- {pw}" for pw in parity_warnings))

parity_set = set(parity_warnings)
for warn in report.get("warnings_json", []):
    if warn not in parity_set:
        st.warning(warn)

aligned_k = report.get("aligned_case_count", len(report.get("case_results", [])))
aligned_label = report.get("aligned_avg_label") or f"aligned over {aligned_k} common evaluated cases"
base_pass_disp = report.get("baseline_pass_rate_display") or f"{report['baseline_pass_rate']}%"
cand_pass_disp = report.get("candidate_pass_rate_display") or f"{report['candidate_pass_rate']}%"

k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Baseline Avg", f"{report['baseline_avg_score']}/10", help=aligned_label)
k2.metric("Candidate Avg", f"{report['candidate_avg_score']}/10", delta=f"{report['avg_score_delta']:+.2f}", help=aligned_label)
k3.metric(
    "Candidate Pass (All Cases)",
    f"{report.get('candidate_passed_count', 0)}/{report.get('candidate_total_cases', aligned_k)} passed",
    delta=f"{report['candidate_pass_rate'] - report['baseline_pass_rate']:+.1f}%",
)
k4.metric("Improved Cases", report["improved_count"])
k5.metric(
    "Regressed / Crit / Errored",
    f"{report['regressed_count']} / {report['critical_regression_count']} / {errored_count}",
)
st.caption(
    f"Completeness: **{completeness}** | Averages are **{aligned_label}** (`K={aligned_k}`) | "
    f"Baseline Pass: **{base_pass_disp}** | Candidate Pass: **{cand_pass_disp}**"
)

case_results = report.get("case_results", [])
if case_results:
    c_left, c_right = st.columns(2)

    with c_left:
        bar_rows = []
        for cr in case_results:
            bar_rows.append({"Test Case": cr["test_case_title"][:25], "Version": "Baseline", "Score": cr["baseline_score"]})
            bar_rows.append({"Test Case": cr["test_case_title"][:25], "Version": "Candidate", "Score": cr["candidate_score"]})
        fig_bar = px.bar(
            pd.DataFrame(bar_rows),
            x="Test Case",
            y="Score",
            color="Version",
            barmode="group",
            range_y=[0, 10.5],
            title="Per-Test-Case Score Comparison",
        )
        st.plotly_chart(fig_bar, use_container_width=True)

    with c_right:
        crit_names = list(case_results[0]["criterion_deltas_json"].keys())
        base_crit_avgs = []
        cand_crit_avgs = []
        for c in crit_names:
            b_vals = [
                cr["criterion_deltas_json"][c]["baseline"]
                for cr in case_results
                if isinstance(cr["criterion_deltas_json"].get(c, {}).get("baseline"), (int, float))
            ]
            c_vals = [
                cr["criterion_deltas_json"][c]["candidate"]
                for cr in case_results
                if isinstance(cr["criterion_deltas_json"].get(c, {}).get("candidate"), (int, float))
            ]
            base_crit_avgs.append(round(sum(b_vals) / len(b_vals), 2) if b_vals else 0.0)
            cand_crit_avgs.append(round(sum(c_vals) / len(c_vals), 2) if c_vals else 0.0)
        pretty_names = [c.replace("_", " ").title() for c in crit_names]
        fig_radar = go.Figure()
        fig_radar.add_trace(go.Scatterpolar(r=base_crit_avgs, theta=pretty_names, fill="toself", name="Baseline"))
        fig_radar.add_trace(go.Scatterpolar(r=cand_crit_avgs, theta=pretty_names, fill="toself", name="Candidate"))
        fig_radar.update_layout(
            polar=dict(radialaxis=dict(visible=True, range=[0, 10])),
            title="5-Criterion Average Radar Comparison",
        )
        st.plotly_chart(fig_radar, use_container_width=True)

    st.subheader("Per-Test-Case Regression Breakdown")
    df_cases = pd.DataFrame(
        [
            {
                "Test Case": cr["test_case_title"],
                "Baseline": cr["baseline_score"],
                "Candidate": cr["candidate_score"],
                "Delta": cr["score_delta"],
                "Base Pass": cr["baseline_passed"],
                "Cand Pass": cr["candidate_passed"],
                "Classification": cr["classification"],
                "Declined Criteria": ", ".join(cr["regressed_criteria_json"]) or "None",
            }
            for cr in case_results
        ]
    )
    st.dataframe(df_cases, use_container_width=True, hide_index=True)

    st.subheader("Drill-Down Inspector: Side-by-Side Response & Judge Comparison")
    base_detail = safe_api_call(client.get_run, report["baseline_run_id"], action_label="Load baseline run")
    cand_detail = safe_api_call(client.get_run, report["candidate_run_id"], action_label="Load candidate run")
    if base_detail is None or cand_detail is None:
        st.stop()
    base_resp_map = {r["test_case_id"]: r for r in base_detail["responses"]}
    cand_resp_map = {r["test_case_id"]: r for r in cand_detail["responses"]}

    case_pick_map = {f"{cr['test_case_title']} [{cr['classification']}]": cr for cr in case_results}
    picked = case_pick_map[st.selectbox("Inspect Test Case", list(case_pick_map.keys()))]
    tc_id = picked["test_case_id"]
    b_resp = base_resp_map.get(tc_id)
    c_resp = cand_resp_map.get(tc_id)

    st.markdown(f"**Score Delta:** `{picked['score_delta']:+.2f}` | **Classification:** `{picked['classification']}`")
    crit_df = pd.DataFrame(
        [
            {
                "Criterion": k.replace("_", " ").title(),
                "Baseline": str(v["baseline"]),
                "Candidate": str(v["candidate"]),
                "Delta": "MISSING" if v["delta"] is None else str(v["delta"]),
            }
            for k, v in picked["criterion_deltas_json"].items()
        ]
    )
    st.dataframe(crit_df, use_container_width=True, hide_index=True)

    s_left, s_right = st.columns(2)
    with s_left:
        st.markdown("**Baseline Response**")
        if b_resp:
            st.info(b_resp["response_text"])
            if b_resp.get("evaluation"):
                st.caption(f"Judge Reason: {b_resp['evaluation']['summary_reason']}")
    with s_right:
        st.markdown("**Candidate Response**")
        if c_resp:
            st.info(c_resp["response_text"])
            if c_resp.get("evaluation"):
                st.caption(f"Judge Reason: {c_resp['evaluation']['summary_reason']}")

st.divider()
e1, e2 = st.columns(2)
with e1:
    json_export = safe_api_call(client.export_regression_raw, report["id"], "json", action_label="Export JSON")
    if json_export is not None:
        st.download_button(
            "Download Regression Report (JSON)",
            data=json_export,
            file_name=f"regression_report_{report['id']}.json",
            mime="application/json",
        )
with e2:
    csv_export = safe_api_call(client.export_regression_raw, report["id"], "csv", action_label="Export CSV")
    if csv_export is not None:
        st.download_button(
            "Download Regression Report (CSV)",
            data=csv_export,
            file_name=f"regression_report_{report['id']}.csv",
            mime="text/csv",
        )
