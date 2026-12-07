# Prompt Versioning & Regression Testing Using LLM-as-a-Judge

A self-hosted evaluation harness, prompt registry, and CI/CD regression gate for LLM prompts built with **FastAPI**, **Streamlit**, **SQLite (WAL)**, and multi-provider **LLM-as-a-Judge** scoring (**Groq** + **Google Gemini**).

[![CI](.github/workflows/ci.yml/badge.svg)](.github/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

---

## Problem Statement

Prompt edits are deceptively brittle: adding a rule to fix one failure mode (for example, tightening brevity or prohibiting policy promises) frequently breaks edge cases elsewhere in your test suite. Most teams either eyeball a handful of examples or track a single **mean score** across runs — both of which hide localized regressions, silent generation/judge errors, and non-comparable runs (different temperatures, models, or context flags).

This system treats prompt changes like code deployments:
- **Immutable Prompt Versioning & Unified Diffs:** Track `v1`, `v2`, `v3`... with line-level diffs before executing runs.
- **Structured 5-Criterion LLM-as-a-Judge:** Scores every response (`0–10`) on `accuracy` (0.30), `relevance` (0.20), `clarity` (0.15), `instruction_compliance` (0.20), and `critical_errors` (0.15) with strict Pydantic validation (`JudgeResult`) and automatic critical-failure gating.
- **Trustworthy Regression Engine:** Refuses to emit `PASS` when any candidate case fails generation or judging (`INCOMPLETE`), computes aligned averages strictly over common evaluated cases (`K`), catches per-case or per-criterion declines independently of the aggregate mean, and flags run parity mismatches (generator model, temperature, judge model, `include_reference_context`).
- **Idempotent Reporting & CI/CD CLI Gate:** Re-running identical comparisons returns the stored report instead of cluttering history, and `scripts/regression_gate.py` returns exit code `0` (`PASS`) or `1` (`FAIL` / `INCOMPLETE`) for automated pipelines.

---

## Architecture

```mermaid
flowchart LR
    UI["Streamlit UI<br/>(frontend/:8501)"] -->|REST JSON| API["FastAPI Backend<br/>(backend/:8000)"]
    CLI["CI/CD Gate<br/>(scripts/regression_gate.py)"] --> REG
    API --> EXEC["Batch Executor<br/>(executor.py)"]
    API --> REG["Regression Engine<br/>(regression_service.py)"]
    EXEC -->|ThreadPool| LLM["Unified LLM Client<br/>(llm_client.py)"]
    EXEC --> JUDGE["Judge Service + Retries<br/>(judge_service.py)"]
    JUDGE --> LLM
    LLM -->|Generator / Primary Judge| GROQ["Groq API"]
    LLM -->|Generator / Fallback Judge| GEMINI["Google Gemini API"]
    API <--> DB[("SQLite WAL<br/>prompt_eval.db")]
    REG <--> DB
```

---

## Screenshots

| Overview & Setup | Prompt Registry & Unified Diffs |
|---|---|
| ![Overview](docs/screenshots/overview.png) | ![Prompts and Diffs](docs/screenshots/prompts_and_diffs.png) |

| Regression Analysis & Parity Warnings | Run History & Judge Audit |
|---|---|
| ![Regression Analysis](docs/screenshots/regression_analysis.png) | ![History and Reports](docs/screenshots/history_reports.png) |

---

## Why Average Score Hides Regressions (Case Study: Report #4)

Comparing **ShopEase Customer Support `v2` (Run #2)** against **`v3` (Run #3)** on the 10-case `Customer Support Suite` (`Report #4`, judged `10/10` with `COMPLETE` status by `groq/qwen/qwen3.8-27b`):

| Metric | Baseline (`v2`, Run #2) | Candidate (`v3`, Run #3) | Delta |
|---|---|---|---|
| **Aligned Average** *(10 common cases)* | `8.46 / 10` | `9.02 / 10` | **`+0.56`** |
| **Pass Rate** *(min score 7.0, no critical)* | `8/10 (80.0%)` | `9/10 (90.0%)` | **`+10.0%`** |
| **Overall Regression Gate** | — | — | **`FAIL (REGRESSION)`** |

Look at what happened underneath that `+0.56` headline average gain:
- **4 cases improved significantly:** `TC-02` (`+1.65`), `TC-06` (`+1.05`), `TC-08` (`+2.85`), and `TC-10` (`+0.55`).
- **1 case regressed:** **`TC-09: Ambiguous Account Login Failure`** dropped from **`9.25 -> 8.60` (`-0.65`)** — breaching the `-0.50` case-drop threshold (`relevance` fell `10 -> 8`, `clarity` `10 -> 9`, `instruction_compliance` `7 -> 6`).

Why? `v3` added *"Keep EVERY reply under 2 short sentences maximum"*, which stopped over-promising on edge cases like price matching (`TC-08`) but squeezed out clarifying questions when a customer query was intentionally underspecified (`TC-09`). A naive pipeline gating on mean score (`+0.56`) or pass rate (`80% -> 90%`) would have promoted `v3` directly to production.

---

## Quickstart

### Option 1: Docker Compose (Recommended)

1. Configure environment variables:
   ```bash
   cp .env.example .env
   # Edit .env and add your GROQ_API_KEY and/or GEMINI_API_KEY
   ```
2. Build and launch backend (`:8000`) + frontend (`:8501`) with automatic demo seeding:
   ```bash
   docker compose up --build
   ```
3. Open **http://localhost:8501** in your browser (API docs at **http://localhost:8000/docs**). SQLite state persists in the `prompt_eval_data` Docker volume.

### Option 2: Local Development

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux:        source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env
# Add your GROQ_API_KEY / GEMINI_API_KEY in .env

# Initialize SQLite schema & seed 2 prompt families + 2 test suites (18 cases)
python scripts/seed_demo_data.py

# Terminal 1: FastAPI backend
uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload

# Terminal 2: Streamlit dashboard
streamlit run frontend/app.py
```

### CI/CD CLI Regression Gate

Run the gate directly against any two completed run IDs in CI or pre-release scripts:

```bash
python scripts/regression_gate.py --baseline-run 2 --candidate-run 3
```

Optional overrides:
```bash
python scripts/regression_gate.py \
  --baseline-run 2 \
  --candidate-run 3 \
  --overall-drop-threshold -0.5 \
  --criterion-drop-threshold -2 \
  --min-pass-score 7.0 \
  --json
```
Exit codes: **`0`** on `PASS`, **`1`** on `FAIL (REGRESSION)`, `FAIL (CRITICAL)`, `INCOMPLETE`, or invalid arguments.

---

## Seeded Domains & Test Suites

Running `scripts/seed_demo_data.py` populates two independent domains out of the box:
1. **`ShopEase Customer Support` (`v1`, `v2`, `v3`) + `Customer Support Suite` ([`dataset/support_tests.json`](dataset/support_tests.json)):** 10 customer-support scenarios covering refund guarantees, damaged deliveries, shipping tiers, prompt injection, and policy compliance.
2. **`Executive Technical Summarizer` (`v1`, `v2`) + `Document Summarization Suite` ([`dataset/summarization_tests.json`](dataset/summarization_tests.json)):** 8 technical & business summarization cases (postmortems, earnings briefs, CVEs, clinical abstracts, vendor contracts) checking numeric accuracy and non-extrapolation.

---

## Comparison with Existing Tools

| Dimension | This Project | promptfoo | LangSmith | Braintrust | DeepEval |
|---|---|---|---|---|---|
| **Deployment** | Self-hosted FastAPI + Streamlit + SQLite | Node CLI / self-hosted | Managed SaaS (+ Enterprise VPC) | Managed SaaS (+ Hybrid) | Python library + Confident AI SaaS |
| **Primary Focus** | Prompt versioning + A/B regression gate | Config-driven evals & red-teaming | Full LLM tracing + observability | Production evals, datasets & playground | Pytest-style LLM unit testing metrics |
| **Aligned & Incomplete Gate** | Built-in (`INCOMPLETE` blocks `PASS`, `K`-aligned avgs) | Threshold assertions in YAML | UI experiment comparison | UI scoring & diff views | Assertion pass/fail per metric |
| **Run Parity Checks** | Automatic model, temp, judge & context mismatch warnings | Manual config diffs | Metadata filters | Experiment comparison | Manual test setup |
| **CI Gate Script** | `scripts/regression_gate.py` (exit 0/1) | `npx promptfoo eval` | SDK / API automation | GitHub Action / SDK | `deepeval test run` |
| **Setup Weight** | Zero external infra (single SQLite file) | Node.js + YAML | Cloud account / API token | Cloud account / API token | Python package + OpenAI/custom LLM |

---

## Known Limitations

- **Single-judge evaluation per case:** Each test case defaults to one primary LLM judge (`JUDGE_PROVIDER` / `GROQ_JUDGE_MODEL`, falling back to `JUDGE_FALLBACK_MODEL` only when retries fail). While judge-model usage is recorded per row (`judge_model_used`) and the generator (`openai/gpt-oss-20b`) is separated from the judge family (`qwen/qwen3.8-27b`), single-judge scoring does not use multi-judge ensembling or human calibration.
- **Small suite sizes (8–10 cases):** The seeded `Customer Support Suite` (10 cases) and `Document Summarization Suite` (8 cases) are fast, deterministic demo benchmarks, not statistically powered production test sets — a single flipped case moves pass rate by `10–12.5%`.
- **Generator & judge stochasticity:** Even at `temperature=0.2`, generator sampling variance can move borderline responses by `±0.3` to `±0.6` points between runs. Repeatability measurements on stored Run #3 responses (`N=3` judge repeats via `scripts/judge_repeatability.py`) are saved in [`results/judge_repeatability.md`](results/judge_repeatability.md) (`0/10` verdict flips, overall score std `0.012`).
- **Single-turn scope:** Evaluates single-turn system prompt + user query (+ optional `reference_context`), without multi-turn conversation state or tool-call trajectory grading.

---

## Verification & Testing

```bash
python -m compileall -q backend frontend scripts tests
pytest -v
```

See [DEMO_SCRIPT.md](DEMO_SCRIPT.md) for a guided 5-minute walkthrough script.

---

## Project Structure

```text
.
├── .github/workflows/ci.yml      # GitHub Actions CI (compileall + pytest)
├── backend/
│   ├── main.py                   # FastAPI entrypoint, CORS allowlist & lifespan
│   ├── config.py                 # Env-driven Settings (Groq, Gemini, SQLite, CORS)
│   ├── database.py               # SQLAlchemy engine, WAL mode & lightweight migrations
│   ├── models.py                 # ORM tables (prompts, runs, evaluations, reports)
│   ├── schemas.py                # Pydantic v2 request/response & JudgeResult schemas
│   ├── routers/                  # REST API routes (prompts, test_cases, runs, regressions)
│   └── services/
│       ├── llm_client.py         # Unified Groq + Gemini client (timeout, schema sanitize)
│       ├── executor.py           # Threaded batch execution, grounding & async tracking
│       ├── judge_service.py      # 5-criterion scoring, retries & fallback model tracking
│       ├── prompt_service.py     # Immutable prompt versioning & unified diffs
│       └── regression_service.py # Aligned K comparison, parity warnings & idempotency
├── frontend/
│   ├── app.py                    # Streamlit overview dashboard
│   ├── api_client.py             # Typed HTTPX client wrapper
│   ├── ui_helpers.py             # Shared safe API call error banner helper
│   └── pages/                    # Prompts & Diffs, Collections, Run, Regression, History
├── dataset/
│   ├── support_tests.json        # 10-case ShopEase Customer Support benchmark
│   └── summarization_tests.json  # 8-case Document Summarization benchmark
├── docs/screenshots/             # Live UI screenshots embedded in README
├── prompts/                      # Seed prompt templates (v1.txt, v2.txt)
├── results/                      # Stored Run #3 N=3 judge repeatability study
├── scripts/
│   ├── seed_demo_data.py         # Idempotent DB seeder (2 prompt families, 18 cases)
│   ├── regression_gate.py        # CI/CD CLI regression gate (exit 0 on PASS, 1 else)
│   └── judge_repeatability.py    # N=3 judge variance evaluation harness
├── tests/                        # Unit, regression-engine, judge, UI & API E2E tests
├── Dockerfile
├── docker-compose.yml
├── .env.example
├── LICENSE
└── requirements.txt
```

---

## License

Released under the [MIT License](LICENSE).
