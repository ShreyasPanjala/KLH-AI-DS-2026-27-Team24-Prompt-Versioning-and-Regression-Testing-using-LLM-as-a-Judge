"""Repeatability audit script: re-judges stored Run #3 responses N=3 times without regenerating or overwriting DB."""

import json
import statistics
import sys
from pathlib import Path

from sqlalchemy.orm import selectinload

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from backend.database import SessionLocal  # noqa: E402
from backend.models import ExecutionRun, GeneratedResponse  # noqa: E402
from backend.services.judge_service import evaluate_response  # noqa: E402

CRITERIA = [
    "accuracy",
    "instruction_compliance",
    "critical_errors",
    "relevance",
    "clarity",
]


def run_repeatability(run_id: int = 3, repeats: int = 3) -> dict:
    db = SessionLocal()
    try:
        run = (
            db.query(ExecutionRun)
            .options(selectinload(ExecutionRun.responses).selectinload(GeneratedResponse.test_case))
            .filter(ExecutionRun.id == run_id)
            .first()
        )
        if not run:
            raise LookupError(f"ExecutionRun {run_id} not found.")

        per_case = []
        criterion_spreads: dict[str, list[float]] = {c: [] for c in CRITERIA}
        criterion_stds: dict[str, list[float]] = {c: [] for c in CRITERIA}
        criterion_all_values: dict[str, list[float]] = {c: [] for c in CRITERIA}

        overall_spreads: list[float] = []
        overall_stds: list[float] = []
        overall_all_values: list[float] = []
        verdict_flips = 0

        for resp in sorted(run.responses, key=lambda r: r.test_case_id):
            tc = resp.test_case
            repeat_records = []
            for rep_idx in range(1, repeats + 1):
                scored = evaluate_response(
                    user_question=resp.test_input_snapshot,
                    candidate_answer=resp.response_text,
                    reference_context=tc.reference_context if tc else "",
                    expected_output=tc.expected_output if tc else "",
                    evaluation_criteria=tc.evaluation_criteria if tc else "",
                    judge_provider=run.judge_provider,
                    judge_model=run.judge_model,
                )
                crit_vals = {c: scored["criterion_scores"][c][0] for c in CRITERIA}
                repeat_records.append(
                    {
                        "repeat": rep_idx,
                        "weighted_score": scored["weighted_score"],
                        "passed": scored["passed"],
                        "critical_failure": scored["critical_failure"],
                        "judge_model_used": scored["judge_model_used"],
                        "used_fallback": scored["used_fallback"],
                        "criteria": crit_vals,
                    }
                )

            w_vals = [r["weighted_score"] for r in repeat_records]
            w_mean = round(statistics.mean(w_vals), 3)
            w_std = round(statistics.pstdev(w_vals), 3)
            w_spread = round(max(w_vals) - min(w_vals), 3)
            overall_all_values.extend(w_vals)
            overall_stds.append(w_std)
            overall_spreads.append(w_spread)

            passed_set = {r["passed"] for r in repeat_records}
            flipped = len(passed_set) > 1
            if flipped:
                verdict_flips += 1

            case_crit_stats = {}
            for c in CRITERIA:
                vals = [r["criteria"][c] for r in repeat_records]
                c_mean = round(statistics.mean(vals), 3)
                c_std = round(statistics.pstdev(vals), 3)
                c_spread = round(max(vals) - min(vals), 3)
                criterion_all_values[c].extend(vals)
                criterion_stds[c].append(c_std)
                criterion_spreads[c].append(c_spread)
                case_crit_stats[c] = {"mean": c_mean, "std_dev": c_std, "spread": c_spread, "values": vals}

            per_case.append(
                {
                    "test_case_id": resp.test_case_id,
                    "title": tc.title if tc else f"TC-{resp.test_case_id}",
                    "repeats": repeat_records,
                    "overall_mean": w_mean,
                    "overall_std_dev": w_std,
                    "overall_spread": w_spread,
                    "verdict_flipped": flipped,
                    "criteria_stats": case_crit_stats,
                }
            )
            print(
                f"TC-{resp.test_case_id:02d} ({tc.title if tc else ''}): "
                f"scores={w_vals} mean={w_mean} std={w_std} spread={w_spread} flipped={flipped}",
                flush=True,
            )

        n_cases = len(per_case)
        flip_pct = round((verdict_flips / n_cases) * 100.0, 1) if n_cases else 0.0

        summary = {
            "run_id": run_id,
            "repeats_per_case": repeats,
            "total_cases": n_cases,
            "judge_model": f"{run.judge_provider}/{run.judge_model}",
            "verdict_flip_count": verdict_flips,
            "verdict_flip_pct": flip_pct,
            "overall": {
                "mean": round(statistics.mean(overall_all_values), 3),
                "mean_within_case_std_dev": round(statistics.mean(overall_stds), 3),
                "max_spread": round(max(overall_spreads), 3),
                "mean_spread": round(statistics.mean(overall_spreads), 3),
            },
            "per_criterion": {
                c: {
                    "mean": round(statistics.mean(criterion_all_values[c]), 3),
                    "mean_within_case_std_dev": round(statistics.mean(criterion_stds[c]), 3),
                    "max_spread": round(max(criterion_spreads[c]), 3),
                    "mean_spread": round(statistics.mean(criterion_spreads[c]), 3),
                }
                for c in CRITERIA
            },
            "cases": per_case,
        }

        results_dir = BASE_DIR / "results"
        results_dir.mkdir(parents=True, exist_ok=True)
        json_path = results_dir / "judge_repeatability.json"
        md_path = results_dir / "judge_repeatability.md"
        json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

        md_lines = [
            f"# Judge Repeatability Report (Run #{run_id}, N={repeats} Repeats)",
            "",
            f"- **Judge Model:** `{summary['judge_model']}`",
            f"- **Cases Tested:** {n_cases} stored responses (no regeneration, DB untouched)",
            f"- **Pass/Fail Verdict Flips:** **{verdict_flips}/{n_cases} ({flip_pct}%)**",
            "",
            "## Summary Statistics (Across All Cases)",
            "",
            "| Metric | Mean | Mean Within-Case Std Dev | Mean Spread | Max Spread |",
            "| :--- | :---: | :---: | :---: | :---: |",
            (
                f"| **Overall Weighted Score** | {summary['overall']['mean']} | "
                f"{summary['overall']['mean_within_case_std_dev']} | "
                f"{summary['overall']['mean_spread']} | {summary['overall']['max_spread']} |"
            ),
        ]
        for c in CRITERIA:
            cs = summary["per_criterion"][c]
            md_lines.append(
                f"| `{c}` | {cs['mean']} | {cs['mean_within_case_std_dev']} | {cs['mean_spread']} | {cs['max_spread']} |"
            )

        md_lines.extend(
            [
                "",
                "## Per-Case Repeatability",
                "",
                "| Case | Repeat Scores | Mean | Std Dev | Max Spread | Verdict Flipped? |",
                "| :--- | :--- | :---: | :---: | :---: | :---: |",
            ]
        )
        for item in per_case:
            scores_str = ", ".join(str(r["weighted_score"]) for r in item["repeats"])
            md_lines.append(
                f"| {item['title']} | `{scores_str}` | {item['overall_mean']} | "
                f"{item['overall_std_dev']} | {item['overall_spread']} | {item['verdict_flipped']} |"
            )

        md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
        print(f"\nSaved {json_path} and {md_path}")
        return summary
    finally:
        db.close()


if __name__ == "__main__":
    run_repeatability()
