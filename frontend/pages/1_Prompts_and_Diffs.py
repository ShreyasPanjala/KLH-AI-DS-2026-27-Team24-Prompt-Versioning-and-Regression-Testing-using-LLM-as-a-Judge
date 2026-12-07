"""Page 1: Prompt Management, Immutable Versioning, and Diff Viewer."""

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import streamlit as st
from frontend.api_client import BackendClient
from frontend.ui_helpers import safe_api_call

st.set_page_config(page_title="Prompts & Diffs", page_icon="📝", layout="wide")
st.title("📝 Prompt Management & Version Diffs")

client = BackendClient()

tab_browse, tab_new_prompt, tab_new_version, tab_diff = st.tabs(
    ["Prompt Library", "Create New Prompt", "Add New Version", "Compare Two Versions (Diff)"]
)

try:
    prompts = client.list_prompts()
except Exception as exc:
    st.error(f"Backend connection failed: {exc}")
    st.stop()

with tab_browse:
    if not prompts:
        st.info("No prompts found. Create a prompt or run the demo seed script.")
    for p in prompts:
        with st.expander(f"**{p['name']}** — {len(p['versions'])} version(s)", expanded=True):
            st.caption(p.get("description") or "No description")
            with st.form(f"edit_prompt_form_{p['id']}"):
                e_col1, e_col2 = st.columns([1, 2])
                new_p_name = e_col1.text_input("Prompt Name", value=p["name"], key=f"pname_{p['id']}")
                new_p_desc = e_col2.text_input("Description", value=p.get("description", ""), key=f"pdesc_{p['id']}")
                btn_save, btn_del = st.columns([1, 1])
                save_clicked = btn_save.form_submit_button("Save Prompt Details")
                del_clicked = btn_del.form_submit_button("Delete Prompt Family")
                if save_clicked:
                    updated_p = safe_api_call(
                        client.update_prompt,
                        p["id"],
                        {"name": new_p_name, "description": new_p_desc},
                        action_label="Update prompt",
                    )
                    if updated_p is not None:
                        st.success("Prompt updated.")
                        st.rerun()
                if del_clicked:
                    deleted_p = safe_api_call(
                        client.delete_prompt,
                        p["id"],
                        action_label="Delete prompt",
                    )
                    if deleted_p is not None:
                        st.success("Prompt deleted.")
                        st.rerun()
            for v in p["versions"]:
                st.markdown(f"**v{v['version_number']}** — _{v['change_note']}_ (`{v['created_at'][:19]}`)")
                st.code(v["content"], language="text")

with tab_new_prompt:
    with st.form("create_prompt_form"):
        name = st.text_input("Prompt Family Name", placeholder="e.g., ShopEase Refund Assistant")
        description = st.text_area("Description", height=70)
        initial_content = st.text_area("Initial System Prompt (v1)", height=180)
        change_note = st.text_input("Change Note", value="Initial version (v1)")
        submitted = st.form_submit_button("Create Prompt", type="primary")
        if submitted:
            if not name.strip() or not initial_content.strip():
                st.error("Prompt name and initial content are required.")
            else:
                created = safe_api_call(
                    client.create_prompt, name, description, initial_content, change_note,
                    action_label="Create prompt",
                )
                if created is not None:
                    st.success(f"Created prompt '{created['name']}' with v1.")
                    st.rerun()

with tab_new_version:
    if not prompts:
        st.info("Create a prompt family first.")
    else:
        prompt_map = {p["name"]: p for p in prompts}
        selected_name = st.selectbox("Select Prompt Family", list(prompt_map.keys()))
        selected_prompt = prompt_map[selected_name]
        latest_content = selected_prompt["versions"][-1]["content"] if selected_prompt["versions"] else ""

        with st.form("create_version_form"):
            new_content = st.text_area("New Version System Prompt (previous versions stay immutable)", value=latest_content, height=200)
            note = st.text_input("Change Note", placeholder="Describe what changed in this version")
            sub_ver = st.form_submit_button("Save as Next Version", type="primary")
            if sub_ver:
                if not new_content.strip():
                    st.error("Prompt content cannot be empty.")
                else:
                    ver = safe_api_call(
                        client.create_version, selected_prompt["id"], new_content, note,
                        action_label="Create prompt version",
                    )
                    if ver is not None:
                        st.success(f"Created immutable version v{ver['version_number']}!")
                        st.rerun()

with tab_diff:
    comparable = [p for p in prompts if len(p.get("versions", [])) >= 2]
    if not comparable:
        st.info("Create at least two versions of a prompt to compare diffs.")
    else:
        p_map = {p["name"]: p for p in comparable}
        sel_p = p_map[st.selectbox("Prompt to Compare", list(p_map.keys()), key="diff_prompt")]
        ver_map = {f"v{v['version_number']} — {v['change_note'][:40]}": v for v in sel_p["versions"]}
        ver_labels = list(ver_map.keys())

        c1, c2 = st.columns(2)
        with c1:
            v1_label = st.selectbox("Baseline Version", ver_labels, index=0)
        with c2:
            v2_label = st.selectbox("Candidate Version", ver_labels, index=len(ver_labels) - 1)

        v1_obj = ver_map[v1_label]
        v2_obj = ver_map[v2_label]

        diff_data = safe_api_call(
            client.diff_versions, sel_p["id"], v1_obj["id"], v2_obj["id"],
            action_label="Compare prompt versions",
        )
        if diff_data is None:
            st.stop()
        m1, m2 = st.columns(2)
        m1.metric("Lines Added (+)", diff_data["added_lines"])
        m2.metric("Lines Removed (-)", diff_data["removed_lines"])

        col_a, col_b = st.columns(2)
        with col_a:
            st.markdown(f"**v{v1_obj['version_number']}**")
            st.code(v1_obj["content"], language="text")
        with col_b:
            st.markdown(f"**v{v2_obj['version_number']}**")
            st.code(v2_obj["content"], language="text")

        st.subheader("Unified Diff")
        if diff_data["unified_diff"]:
            st.code(diff_data["unified_diff"], language="diff")
        else:
            st.info("The two selected versions have identical text.")
