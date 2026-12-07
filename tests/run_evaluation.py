import json
import sys
import time
from pathlib import Path

from fastapi.testclient import TestClient

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.main import app
from tests.eval_questions import EVAL_QUESTIONS


def evaluate_item(item: dict, resp_json: dict) -> tuple[bool, str]:
    answer = str(resp_json.get("answer", "")).strip()
    ans_low = answer.lower()
    sources = resp_json.get("sources") or []

    if item.get("expect_empty_sources"):
        has_abstention = any(kw in ans_low for kw in item["required_any"])
        if has_abstention and sources == []:
            return True, "Correctly abstained with empty sources"
        return False, f"Expected abstention & empty sources, got sources={sources}"

    keyword_ok = any(kw.lower() in ans_low for kw in item["required_any"])
    if not keyword_ok:
        return False, f"Missing expected answer keywords {item['required_any']}"

    if not sources:
        return False, "Returned empty sources for an in-book question"

    pages_returned = {int(s.get("page", 0)) for s in sources}
    labels_returned = {str(s.get("label", "")) for s in sources}

    if "expected_label" in item and item["expected_label"] not in labels_returned:
        return False, f"Expected label {item['expected_label']}, got {labels_returned}"

    if "expected_pages" in item and not (pages_returned & set(item["expected_pages"])):
        return False, f"Expected page in {item['expected_pages']}, got {sorted(pages_returned)}"

    return True, "Passed"


def run_evaluation(output_path: Path = Path("tests/eval_results.json")) -> None:
    results = []
    category_stats: dict[str, list[bool]] = {}

    with TestClient(app) as client:
        for item in EVAL_QUESTIONS:
            t0 = time.perf_counter()
            resp = client.post("/ask", json={"question": item["question"]})
            latency = round(time.perf_counter() - t0, 2)

            if resp.status_code != 200:
                passed = False
                reason = f"HTTP {resp.status_code}: {resp.text}"
                resp_json = {"answer": "", "sources": []}
            else:
                resp_json = resp.json()
                passed, reason = evaluate_item(item, resp_json)

            cat = item["category"]
            category_stats.setdefault(cat, []).append(passed)
            results.append(
                {
                    "id": item["id"],
                    "category": cat,
                    "question": item["question"],
                    "expected_answer": item["expected_answer"],
                    "actual_answer": resp_json.get("answer", ""),
                    "actual_sources": resp_json.get("sources", []),
                    "passed": passed,
                    "reason": reason,
                    "latency_s": latency,
                }
            )
            status_tag = "PASS" if passed else "FAIL"
            print(f"[{status_tag}] {item['id']} ({cat}, {latency}s): {reason}", flush=True)
            time.sleep(0.6)

    output_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")

    total = len(results)
    passed_total = sum(1 for r in results if r["passed"])
    print(f"\n=== Summary: {passed_total}/{total} passed ({passed_total / total * 100:.1f}%) ===")
    for cat, flags in category_stats.items():
        print(f"  {cat:12s}: {sum(flags)}/{len(flags)}")


if __name__ == "__main__":
    run_evaluation()
