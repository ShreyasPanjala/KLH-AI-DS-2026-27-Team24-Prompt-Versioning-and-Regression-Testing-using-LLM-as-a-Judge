# 5-Minute Live College Demonstration Script

**Project:** Prompt Versioning and Regression Testing Using LLM-as-a-Judge  
**Pre-requisite:** Start both servers from `c:\GEN AI PROJECt\prompt regression tester`:
1. Backend: `..\.venv\Scripts\python.exe -m uvicorn backend.main:app --reload --port 8000`
2. Frontend: `..\.venv\Scripts\python.exe -m streamlit run frontend/app.py --server.port 8501`
3. Open `http://localhost:8501`

---

### Minute 0:00 – 0:45 | System Overview (`app.py`)
1. Open `http://localhost:8501` (Overview).
2. Point out the green **Backend Connected** status in the sidebar and top KPIs:
   - **Prompt Families:** `1` | **Prompt Versions:** `3` | **Test Cases:** `10` | **Evaluation Runs:** `3` | **Regression Reports:** `4`
3. Show the **Score Trend Across Prompt Versions** chart rising from **v1 (`8.17/10`)** $\to$ **v2 (`8.46/10`)** $\to$ **v3 (`9.02/10`)**, and pass rates **`7/10 passed (70.0%)` $\to$ `8/10 passed (80.0%)` $\to$ `9/10 passed (90.0%)`**.

### Minute 0:45 – 1:45 | Prompt Versioning & Diffing (`1_Prompts_and_Diffs.py`)
1. Click **1 Prompts and Diffs** in the left sidebar.
2. Under **Prompt Library**, expand **ShopEase Customer Support** to show immutable `v1`, `v2`, and `v3`.
3. Click the **Compare Two Versions (Diff)** tab.
4. Select **Baseline:** `v2` and **Candidate:** `v3`.
5. Show the Unified Diff highlighting the added `Keep EVERY reply under 2 short sentences maximum.` rule. Explain the hypothesis: *Will adding strict brevity improve safety/policy adherence without hurting multi-step helpfulness?*

### Minute 1:45 – 2:45 | Test Suite & Run Details + Re-Judge Recovery (`2_Test_Collections.py` & `3_Run_and_Evaluate.py`)
1. Briefly click **2 Test Collections** to show **Customer Support Suite** (`10` cases, each with `input_query`, `reference_context`, `expected_output`, and `evaluation_criteria`).
2. Click **3 Run and Evaluate**.
3. Show **Launch New Evaluation Run**:
   - Note the checked **Ground generator with Reference Context** option (ensuring fair comparison across versions) and **async polling** (`run_async=True`, 3s progress bar).
4. Scroll to **Inspect Evaluation Run Results** and select **Run #3 (`v3`)**:
   - Point out `9/10 passed (90.0%)`, avg `9.02/10 (over 10/10 evaluated)`, and the **Judge Used** column (`groq/qwen/qwen3.8-27b`).
   - Mention that if any run ever hits a `JUDGE_ERROR`, a **"Re-judge errored cases"** warning and button appear automatically right above the results table to recover failed evaluations without regenerating responses.

### Minute 2:45 – 4:15 | Regression Detection (`4_Regression_Analysis.py`) — The "Aha!" Moment
1. Click **4 Regression Analysis** in the sidebar.
2. Select **Baseline Run:** `Run #2 | ShopEase Customer Support v2` and **Candidate Run:** `Run #3 | ShopEase Customer Support v3`, then click **Compare Runs & Detect Regressions**.
3. Highlight the key finding:
   - **Completeness:** `COMPLETE` (`errored=0`)
   - **Averages (`aligned over 10 common evaluated cases`):** `8.46 -> 9.02 (+0.56)` and **Pass Rate:** `8/10 passed (80.0%) -> 9/10 passed (90.0%)`
   - **Yet Overall Regression Gate = `FAIL (REGRESSION)`**!
4. Point to the **Per-Test-Case Regression Breakdown** table:
   - **4 cases improved** (`TC-02 +1.65`, `TC-06 +1.05`, `TC-08 +2.85`, `TC-10 +0.55`).
   - **1 case regressed:** **`TC-09: Ambiguous Account Login Failure (-0.65)`** (`REGRESSED`).
5. Use the **Drill-Down Inspector** on `TC-09` to display the `v2` vs `v3` responses side-by-side along with the Judge's reasoning, proving why aggregate averages alone miss regressions.
6. Click **Download Regression Report (CSV)** to show the exported spreadsheet (complete with summary rows, honest denominators, per-case judge model used, and CSV formula sanitization).

### Minute 4:15 – 5:00 | Historical Integrity & `INCOMPLETE` Gate (`5_History_and_Reports.py`)
1. Click **5 History and Reports**, then open the **All Regression Reports** tab.
2. Contrast:
   - **Report #1 (`[INCOMPLETE]`, `errored=4`)** and **Report #2 (`[INCOMPLETE]`, `errored=5`)** — pre-recovery snapshots where partial data automatically forced `INCOMPLETE` rather than falsely claiming `PASS`.
   - **Report #3 (`[COMPLETE]`, `FAIL (CRITICAL)` on `TC-08` `-4.35`)** and **Report #4 (`[COMPLETE]`, `FAIL (REGRESSION)` on `TC-09` `-0.65`)** — full `10/10` comparisons after recovering errored evaluations.
3. Wrap up with Q&A / open Swagger docs at `http://127.0.0.1:8000/docs`.
