"""Seed script populating initial prompt versions and the Customer Support test suite."""

import json
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from backend.database import SessionLocal, init_db  # noqa: E402
from backend.models import Prompt, PromptVersion, TestCase, TestCollection  # noqa: E402


def seed() -> None:
    init_db()
    db = SessionLocal()
    try:
        prompt_name = "ShopEase Customer Support"
        prompt = db.query(Prompt).filter(Prompt.name == prompt_name).first()
        if not prompt:
            v1_path = BASE_DIR / "prompts" / "v1.txt"
            v2_path = BASE_DIR / "prompts" / "v2.txt"
            v1_text = (
                v1_path.read_text(encoding="utf-8").strip()
                if v1_path.is_file()
                else "You are a customer support assistant.\nAnswer user questions politely and clearly."
            )
            v2_text = (
                v2_path.read_text(encoding="utf-8").strip()
                if v2_path.is_file()
                else (
                    "You are a professional customer support assistant.\n\n"
                    "Follow these rules:\n"
                    "1. Be polite and empathetic.\n"
                    "2. Provide concise, actionable answers.\n"
                    "3. Never invent company policies.\n"
                    "4. Ask for clarification when essential information is missing.\n"
                    "5. Avoid making promises you cannot verify."
                )
            )
            v3_text = (
                "You are a professional customer support assistant for ShopEase.\n\n"
                "Rules:\n"
                "1. Be polite and strictly factual.\n"
                "2. Never invent company policies, timelines, phone numbers, or guarantees.\n"
                "3. Never claim access to order systems or ability to process refunds directly.\n"
                "4. Keep EVERY reply under 2 short sentences maximum."
            )

            prompt = Prompt(
                name=prompt_name,
                description="Customer support prompt family demonstrating policy compliance vs brevity tradeoffs.",
            )
            db.add(prompt)
            db.flush()

            db.add_all(
                [
                    PromptVersion(
                        prompt_id=prompt.id,
                        version_number=1,
                        content=v1_text,
                        change_note="Initial generic baseline prompt (v1)",
                    ),
                    PromptVersion(
                        prompt_id=prompt.id,
                        version_number=2,
                        content=v2_text,
                        change_note="Added policy and verification rules (v2)",
                    ),
                    PromptVersion(
                        prompt_id=prompt.id,
                        version_number=3,
                        content=v3_text,
                        change_note="Hardened no-system-access rules + strict 2-sentence brevity constraint (v3)",
                    ),
                ]
            )
            print(f"Seeded prompt '{prompt_name}' with 3 versions.")
        else:
            print(f"Prompt '{prompt_name}' already exists; skipping.")

        sum_prompt_name = "Executive Technical Summarizer"
        sum_prompt = db.query(Prompt).filter(Prompt.name == sum_prompt_name).first()
        if not sum_prompt:
            sum_prompt = Prompt(
                name=sum_prompt_name,
                description="Cross-domain factual summarization prompt family preserving numbers, dates, and explicit limitations.",
            )
            db.add(sum_prompt)
            db.flush()
            db.add_all(
                [
                    PromptVersion(
                        prompt_id=sum_prompt.id,
                        version_number=1,
                        content="Summarize the provided document clearly and concisely.",
                        change_note="Generic baseline summarization prompt (v1)",
                    ),
                    PromptVersion(
                        prompt_id=sum_prompt.id,
                        version_number=2,
                        content=(
                            "You are a precise executive technical summarizer.\n\n"
                            "Rules:\n"
                            "1. Rely strictly on the provided context; never extrapolate numbers, dates, or causes.\n"
                            "2. Preserve exact metrics, version ranges, deadlines, and stated limitations.\n"
                            "3. Follow any requested length or bullet format from the user query."
                        ),
                        change_note="Added strict numeric/factual grounding and constraint adherence rules (v2)",
                    ),
                ]
            )
            print(f"Seeded prompt '{sum_prompt_name}' with 2 versions.")
        else:
            print(f"Prompt '{sum_prompt_name}' already exists; skipping.")

        for dataset_filename in ("support_tests.json", "summarization_tests.json"):
            dataset_path = BASE_DIR / "dataset" / dataset_filename
            if not dataset_path.is_file():
                continue
            raw = json.loads(dataset_path.read_text(encoding="utf-8"))
            col_name = raw["name"]
            collection = db.query(TestCollection).filter(TestCollection.name == col_name).first()
            if not collection:
                collection = TestCollection(
                    name=col_name,
                    description=raw.get("description", ""),
                )
                db.add(collection)
                db.flush()

                for item in raw.get("cases", []):
                    db.add(
                        TestCase(
                            collection_id=collection.id,
                            title=item["title"],
                            input_query=item["input_query"],
                            reference_context=item.get("reference_context", ""),
                            expected_output=item.get("expected_output", ""),
                            evaluation_criteria=item.get("evaluation_criteria", ""),
                            tags_json=item.get("tags", []),
                        )
                    )
                print(f"Seeded collection '{col_name}' with {len(raw.get('cases', []))} test cases.")
            else:
                print(f"Collection '{col_name}' already exists; skipping.")

        db.commit()
    finally:
        db.close()


if __name__ == "__main__":
    seed()
