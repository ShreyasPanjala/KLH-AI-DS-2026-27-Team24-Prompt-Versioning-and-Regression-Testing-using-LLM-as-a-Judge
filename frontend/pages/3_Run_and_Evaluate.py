"""Page 3: Batch LLM Execution and LLM-as-a-Judge Evaluation."""

import sys
import time
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import pandas as pd
import plotly.express as px
import streamlit as st
from frontend.api_client import BackendClient
from frontend.ui_helpers import safe_api_call

TERMINAL_CASE_STATUSES = {"COMPLETED", "GENERATION_ERROR", "JUDGE_ERROR"}
POLL_INTERVAL_SECONDS = 3.0

st.set_page_config(page_title="Run & Evaluate", page_icon="🚀", layout="wide")
st.title("🚀 Execute Prompt Version & Evaluate with LLM-as-a-Judge")

client = BackendClient()

try:
    prompts = client.list_prompts()
    collections = client.list_collections()
    runs = client.list_runs()
except Exception as exc:
    st.error(f"Backend connection failed: {exc}")
    st.stop()

if not prompts or not collections:
    st.warning("Ensure at least one Prompt Version and one Test Collection exist before running.")
    st.stop()

st.subheader("Launch New Evaluation Run")

p_map = {p["name"]: p for p in prompts if p.get("versions")}
has_runnable_prompts = bool(p_map)
if not has_runnable_prompts:
    st.warning("No prompt versions found. Create at least one prompt version in **Prompts & Diffs** before running.")

c1, c2 = st.columns(2)
with c1:
    if has_runnable_prompts:
        sel_prompt = p_map[st.selectbox("Prompt Family", list(p_map.keys()))]
        v_map = {f"v{v['version_number']} — {v['change_note']}": v for v in sel_prompt["versions"]}
        sel_version = v_map[st.selectbox("Prompt Version", list(v_map.keys()))]
    else:
        st.selectbox("Prompt Family", ["(No prompt versions available)"], disabled=True)
        st.selectbox("Prompt Version", ["(No versions)"], disabled=True)
        sel_version = None

    col_map = {f"{c['name']} ({sum(1 for t in c['test_cases'] if t['is_active'])} active cases)": c for c in collections}
    sel_collection = col_map[st.selectbox("Test Collection", list(col_map.keys()))]

with c2:
    gen_provider = st.selectbox("Generator Provider", ["groq", "gemini"], index=0)
    default_gen_model = "openai/gpt-oss-20b" if gen_provider == "groq" else "gemini-3.5-flash-lite"
    gen_model = st.text_input("Generator Model", value=default_gen_model)

    judge_provider = st.selectbox("Judge Provider (Independent)", ["groq", "gemini"], index=0)
    default_judge_model = "qwen/qwen3.8-27b" if judge_provider == "groq" else "gemini-3.5-flash-lite"
    judge_model = st.text_input("Judge Model", value=default_judge_model)
    temperature = st.slider("Generator Temperature", min_value=0.0, max_value=1.0, value=0.2, step=0.1)
    default_include_ctx = any(
        (t.get("reference_context") or "").strip()
        for t in sel_collection.get("test_cases", [])
        if t.get("is_active")
    )
    include_ref_ctx = st.checkbox(
        "Ground generator with Reference Context",
        value=default_include_ctx,
    )
    st.caption(
        "Appends each test case's reference context to the user message identically across prompt versions."
    )

if gen_model.strip() == judge_model.strip() and gen_provider == judge_provider:
    st.warning("Recommended: use a different model for the Judge to prevent self-enhancement bias.")

if st.button("Execute & Judge Batch Run", type="primary", disabled=not has_runnable_prompts):
    try:
        active_case_count = sum(1 for t in sel_collection["test_cases"] if t["is_active"])
        run_result = client.create_run(
            {
                "prompt_version_id": sel_version["id"],
                "collection_id": sel_collection["id"],
                "generator_provider": gen_provider,
                "generator_model": gen_model.strip(),
                "judge_provider": judge_provider,
                "judge_model": judge_model.strip(),
                "temperature": temperature,
                "include_reference_context": include_ref_ctx,
                "run_async": True,
            }
        )
        st.session_state["selected_run_id"] = run_result["id"]
        st.session_state["polling_run_id"] = run_result["id"]
        st.session_state["polling_total_cases"] = active_case_count
        st.info(f"Started Run #{run_result['id']} in background. Polling progress every {int(POLL_INTERVAL_SECONDS)}s...")
    except Exception as exc:
        st.error(f"Failed to start run: {exc}")

polling_run_id = st.session_state.get("polling_run_id")
if polling_run_id is not None:
    collection_case_counts = {
        c["id"]: sum(1 for t in c["test_cases"] if t["is_active"])
        for c in collections
    }
    status_placeholder = st.empty()
    progress_bar = st.progress(0.0)
    live_cases_placeholder = st.empty()

    while True:
        try:
            live_run = client.get_run(polling_run_id)
        except Exception as exc:
            status_placeholder.error(f"Polling error for Run #{polling_run_id}: {exc}")
            break

        total_cases = st.session_state.get("polling_total_cases") or collection_case_counts.get(
            live_run["collection_id"], len(live_run.get("responses", []))
        )
        responses = live_run.get("responses", [])
        completed_cases = sum(1 for r in responses if r["status"] in TERMINAL_CASE_STATUSES)
        progress_val = min(completed_cases / total_cases, 1.0) if total_cases > 0 else 0.0

        progress_bar.progress(progress_val)
        status_placeholder.info(
            f"Run #{polling_run_id} | Status: **{live_run['status']}** | Progress: **{completed_cases}/{total_cases}** cases"
        )

        if responses:
            live_rows = [
                {
                    "Test Case ID": r["test_case_id"],
                    "Query": r["test_input_snapshot"][:70] + ("..." if len(r["test_input_snapshot"]) > 70 else ""),
                    "Status": r["status"],
                    "Weighted Score": r["evaluation"]["weighted_score"] if r.get("evaluation") else None,
                    "Latency (ms)": r["latency_ms"],
                    "Error": r["error_message"][:80] if r.get("error_message") else "",
                }
                for r in responses
            ]
            live_cases_placeholder.dataframe(pd.DataFrame(live_rows), use_container_width=True, hide_index=True)

        if live_run["status"] != "RUNNING":
            st.session_state.pop("polling_run_id", None)
            st.session_state.pop("polling_total_cases", None)
            if live_run["status"] == "FAILED":
                status_placeholder.error(f"Run #{polling_run_id} finished with status: {live_run['status']}")
            elif live_run["status"] == "COMPLETED_WITH_ERRORS":
                status_placeholder.warning(f"Run #{polling_run_id} finished with status: {live_run['status']}")
            else:
                status_placeholder.success(f"Run #{polling_run_id} finished with status: {live_run['status']}")
            runs = client.list_runs()
            break

        time.sleep(POLL_INTERVAL_SECONDS)

st.divider()
st.subheader("Inspect Evaluation Run Results")

if not runs:
    st.info("No runs available yet.")
    st.stop()

run_map = {
    f"Run #{r['id']} | {r['prompt_name']} v{r['version_number']} | {r['collection_name']} | {r.get('pass_rate_display') or r['status']} | Avg: {r.get('avg_score_label') or r['avg_weighted_score']} ({r['status']})": r
    for r in runs
}
run_keys = list(run_map.keys())
default_idx = 0
if "selected_run_id" in st.session_state:
    for idx, k in enumerate(run_keys):
        if run_map[k]["id"] == st.session_state["selected_run_id"]:
            default_idx = idx
            break

selected_run_summary = run_map[st.selectbox("Select Run to Inspect", run_keys, index=default_idx)]
run_detail = client.get_run(selected_run_summary["id"])

m1, m2, m3, m4 = st.columns(4)
m1.metric("Status", run_detail["status"])
m2.metric(
    "Average Weighted Score",
    f"{selected_run_summary['avg_weighted_score'] or 0}/10",
    help=selected_run_summary.get("avg_score_label", ""),
)
m3.metric(
    "Pass Rate (All Cases)",
    f"{selected_run_summary.get('passed_cases', 0)}/{selected_run_summary.get('total_cases', 0)} passed",
    delta=f"{selected_run_summary.get('errored_cases', 0)} not evaluated" if selected_run_summary.get("errored_cases", 0) else None,
    delta_color="off",
)
m4.metric(
    "Evaluated Cases",
    f"{selected_run_summary.get('evaluated_cases', selected_run_summary['completed_cases'])}/{selected_run_summary['total_cases']}",
)
st.caption(
    f"Pass Summary: **{selected_run_summary.get('pass_rate_display', '')}** | "
    f"Avg: **{selected_run_summary.get('avg_score_label', '')}** | "
    f"Generator: `{run_detail.get('generator_provider', '')}/{run_detail.get('generator_model', '')}` | "
    f"Judge: `{run_detail.get('judge_provider', '')}/{run_detail.get('judge_model', '')}` | "
    f"Temperature: `{run_detail.get('temperature', '')}` | "
    f"Include Reference Context: `{run_detail.get('include_reference_context', True)}`"
)

if run_detail["status"] == "RUNNING" and st.button("Resume Live Polling"):
    st.session_state["polling_run_id"] = run_detail["id"]
    st.rerun()

if run_detail.get("error_summary"):
    st.error(f"Run Error Details:\n{run_detail['error_summary']}")

rejudgeable_cases = [
    r
    for r in run_detail.get("responses", [])
    if r["status"] == "JUDGE_ERROR"
    or (
        r.get("evaluation") is None
        and r["status"] not in ("RUNNING", "PENDING", "GENERATION_ERROR")
        and (r.get("response_text") or "").strip()
    )
]
if rejudgeable_cases:
    st.warning(
        f"{len(rejudgeable_cases)} case(s) have missing/errored judge evaluations and can be re-judged without regenerating responses."
    )
    if st.button("Re-judge errored cases", type="secondary"):
        with st.spinner(f"Re-judging {len(rejudgeable_cases)} errored case(s) for Run #{run_detail['id']}..."):
            rejudged = safe_api_call(
                client.rejudge_run_errors,
                run_detail["id"],
                action_label="Re-judge errored cases",
            )
            if rejudged is not None:
                st.success(f"Re-judging finished. Run status is now: {rejudged['status']}")
                st.rerun()

rows = []
criterion_totals: dict[str, list[int]] = {}
default_judge_label = f"{run_detail.get('judge_provider', '')}/{run_detail.get('judge_model', '')}".strip("/")
for resp in run_detail.get("responses", []):
    ev = resp.get("evaluation")
    c_scores = {cs["criterion_name"]: cs["score"] for cs in ev["criterion_scores"]} if ev else {}
    for k, val in c_scores.items():
        criterion_totals.setdefault(k, []).append(val)
    rows.append(
        {
            "Test Case ID": resp["test_case_id"],
            "Query": resp["test_input_snapshot"][:70] + "...",
            "Weighted": ev["weighted_score"] if ev else None,
            "Accuracy": c_scores.get("accuracy"),
            "Compliance": c_scores.get("instruction_compliance"),
            "Critical Errors": c_scores.get("critical_errors"),
            "Relevance": c_scores.get("relevance"),
            "Clarity": c_scores.get("clarity"),
            "Crit Fail": ev["critical_failure"] if ev else None,
            "Passed": ev["passed"] if ev else None,
            "Judge Used": (
                f"{ev.get('judge_model_used') or default_judge_label} [FALLBACK]"
                if ev and ev.get("used_fallback")
                else ((ev.get("judge_model_used") or default_judge_label) if ev else None)
            ),
            "Latency (ms)": resp["latency_ms"],
            "Status": resp["status"],
        }
    )

if rows:
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

if criterion_totals:
    avg_criteria = [
        {"Criterion": k.replace("_", " ").title(), "Average Score": round(sum(v) / len(v), 2)}
        for k, v in criterion_totals.items()
    ]
    fig = px.bar(
        pd.DataFrame(avg_criteria),
        x="Criterion",
        y="Average Score",
        range_y=[0, 10],
        title="Average Score by Evaluation Criterion",
        text="Average Score",
    )
    st.plotly_chart(fig, use_container_width=True)

st.subheader("Detailed Response & Judge Reasoning")
for resp in run_detail.get("responses", []):
    ev = resp.get("evaluation")
    badge = "✅ PASS" if (ev and ev["passed"]) else "❌ FAIL"
    with st.expander(f"Test Case #{resp['test_case_id']} — {badge} (Score: {ev['weighted_score'] if ev else 'N/A'})"):
        st.markdown(f"**Input Query:** {resp['test_input_snapshot']}")
        st.markdown("**Generated Response:**")
        st.info(resp["response_text"] or resp["error_message"])
        if ev:
            used_lbl = ev.get("judge_model_used") or default_judge_label
            fb_note = " (FALLBACK USED)" if ev.get("used_fallback") else ""
            st.caption(f"Judge Model Used: `{used_lbl}`{fb_note}")
            st.markdown(f"**Judge Summary:** {ev['summary_reason']}")
            if ev["issues_json"]:
                st.error("Issues Detected:\n" + "\n".join(f"- {i}" for i in ev["issues_json"]))
            for cs in ev["criterion_scores"]:
                st.write(f"- **{cs['criterion_name']}**: `{cs['score']}/10` (weight {cs['weight']}) — {cs['justification']}")
