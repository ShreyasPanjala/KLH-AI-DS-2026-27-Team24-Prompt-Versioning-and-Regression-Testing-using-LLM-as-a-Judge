"""Page 2: Test Collection and Test Case Management."""

import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import pandas as pd
import streamlit as st
from frontend.api_client import BackendClient
from frontend.ui_helpers import safe_api_call

st.set_page_config(page_title="Test Collections", page_icon="📋", layout="wide")
st.title("📋 Test Collections & Cases")

client = BackendClient()

try:
    collections = client.list_collections()
except Exception as exc:
    st.error(f"Backend connection failed: {exc}")
    st.stop()

tab_view, tab_new_col, tab_add_case, tab_import = st.tabs(
    ["Browse Collections", "Create Collection", "Add Test Case", "Bulk JSON Import"]
)

with tab_view:
    if not collections:
        st.info("No test collections found.")
    else:
        col_map = {f"{c['name']} ({len(c['test_cases'])} cases)": c for c in collections}
        selected = col_map[st.selectbox("Select Collection", list(col_map.keys()))]
        st.caption(selected.get("description") or "")

        with st.expander("Edit or Delete Collection", expanded=False):
            with st.form(f"edit_col_form_{selected['id']}"):
                ec_name = st.text_input("Collection Name", value=selected["name"])
                ec_desc = st.text_area("Collection Description", value=selected.get("description", ""), height=70)
                c_save_col, c_del_col = st.columns(2)
                save_col_btn = c_save_col.form_submit_button("Save Collection")
                del_col_btn = c_del_col.form_submit_button("Delete Collection")
                if save_col_btn:
                    upd_c = safe_api_call(
                        client.update_collection,
                        selected["id"],
                        {"name": ec_name, "description": ec_desc},
                        action_label="Update collection",
                    )
                    if upd_c is not None:
                        st.success("Collection updated.")
                        st.rerun()
                if del_col_btn:
                    del_c = safe_api_call(
                        client.delete_collection,
                        selected["id"],
                        action_label="Delete collection",
                    )
                    if del_c is not None:
                        st.success("Collection deleted.")
                        st.rerun()

        cases = selected.get("test_cases", [])
        if cases:
            df = pd.DataFrame(
                [
                    {
                        "ID": tc["id"],
                        "Title": tc["title"],
                        "Query": tc["input_query"][:90] + ("..." if len(tc["input_query"]) > 90 else ""),
                        "Tags": ", ".join(tc.get("tags_json", [])),
                        "Active": tc["is_active"],
                    }
                    for tc in cases
                ]
            )
            st.dataframe(df, use_container_width=True, hide_index=True)

            st.subheader("Inspect, Edit, Toggle, or Delete Test Case")
            case_map = {f"#{tc['id']} — {tc['title']}": tc for tc in cases}
            tc_obj = case_map[st.selectbox("Select Case", list(case_map.keys()))]
            with st.form(f"edit_case_form_{tc_obj['id']}"):
                et_title = st.text_input("Title", value=tc_obj["title"])
                et_query = st.text_area("Input Query", value=tc_obj["input_query"], height=80)
                et_ctx = st.text_area("Reference Context", value=tc_obj.get("reference_context", ""), height=90)
                et_exp = st.text_area("Expected Output / Behaviour", value=tc_obj.get("expected_output", ""), height=70)
                et_crit = st.text_area("Evaluation Criteria", value=tc_obj.get("evaluation_criteria", ""), height=70)
                et_tags = st.text_input("Tags (comma-separated)", value=", ".join(tc_obj.get("tags_json", [])))
                b1, b2, b3 = st.columns(3)
                save_case_btn = b1.form_submit_button("Save Case Changes", type="primary")
                toggle_case_btn = b2.form_submit_button("Deactivate Case" if tc_obj["is_active"] else "Activate Case")
                del_case_btn = b3.form_submit_button("Delete Case")

                if save_case_btn:
                    tags_list = [t.strip() for t in et_tags.split(",") if t.strip()]
                    upd_tc = safe_api_call(
                        client.update_test_case,
                        tc_obj["id"],
                        {
                            "title": et_title,
                            "input_query": et_query,
                            "reference_context": et_ctx,
                            "expected_output": et_exp,
                            "evaluation_criteria": et_crit,
                            "tags": tags_list,
                        },
                        action_label="Update test case",
                    )
                    if upd_tc is not None:
                        st.success("Test case updated.")
                        st.rerun()
                if toggle_case_btn:
                    toggled = safe_api_call(client.toggle_test_case, tc_obj["id"], action_label="Toggle test case")
                    if toggled is not None:
                        st.rerun()
                if del_case_btn:
                    del_tc = safe_api_call(client.delete_test_case, tc_obj["id"], action_label="Delete test case")
                    if del_tc is not None:
                        st.success("Test case deleted.")
                        st.rerun()
        else:
            st.info("This collection has no test cases yet.")

with tab_new_col:
    with st.form("create_col_form"):
        c_name = st.text_input("Collection Name", placeholder="e.g., Refund Edge Cases")
        c_desc = st.text_area("Description")
        if st.form_submit_button("Create Collection", type="primary"):
            if not c_name.strip():
                st.error("Collection name is required.")
            else:
                created_col = safe_api_call(client.create_collection, c_name, c_desc, action_label="Create collection")
                if created_col is not None:
                    st.success("Collection created.")
                    st.rerun()

with tab_add_case:
    if not collections:
        st.info("Create a collection first.")
    else:
        col_map = {c["name"]: c for c in collections}
        target_col = col_map[st.selectbox("Target Collection", list(col_map.keys()), key="add_case_col")]
        with st.form("add_case_form"):
            title = st.text_input("Title", placeholder="TC-11: Gift Card Expiration")
            query = st.text_area("User Input Query")
            context = st.text_area("Reference Context (Facts & Policies)")
            expected = st.text_area("Expected Output / Behaviour")
            criteria = st.text_area("Evaluation Criteria")
            tags_raw = st.text_input("Tags (comma-separated)", value="policy")
            if st.form_submit_button("Add Test Case", type="primary"):
                if not title.strip() or not query.strip():
                    st.error("Title and Input Query are required.")
                else:
                    tags = [t.strip() for t in tags_raw.split(",") if t.strip()]
                    created_case = safe_api_call(
                        client.add_test_case,
                        target_col["id"],
                        {
                            "title": title,
                            "input_query": query,
                            "reference_context": context,
                            "expected_output": expected,
                            "evaluation_criteria": criteria,
                            "tags": tags,
                        },
                        action_label="Add test case",
                    )
                    if created_case is not None:
                        st.success("Test case added.")
                        st.rerun()

with tab_import:
    if not collections:
        st.info("Create a collection first.")
    else:
        col_map = {c["name"]: c for c in collections}
        target_col = col_map[st.selectbox("Target Collection", list(col_map.keys()), key="imp_col")]
        uploaded = st.file_uploader("Upload JSON file (`{\"cases\": [...]}` or list of case objects)", type=["json"])
        if uploaded is not None and st.button("Import Cases", type="primary"):
            try:
                data = json.loads(uploaded.read().decode("utf-8"))
                cases = data["cases"] if isinstance(data, dict) and "cases" in data else data
                imported = safe_api_call(client.import_test_cases, target_col["id"], cases, action_label="Import test cases")
                if imported is not None:
                    st.success(f"Imported {len(imported)} test cases!")
                    st.rerun()
            except Exception as exc:
                st.error(f"Import failed: {exc}")
