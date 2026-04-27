import argparse
import json
from typing import Any, Dict, List

from src.rag_pipeline import recommend


def _load_queries(path: str) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError("Input JSON must be a list of query objects")
    return data


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    queries = _load_queries(args.input)

    results = []
    for idx, item in enumerate(queries):
        query = str(item.get("query") or item.get("product_description") or "").strip()
        qid = item.get("id", idx)

        if not query:
            payload = {
                "id": qid,
                "retrieved_standards": [],
                "latency_seconds": 0.0,
            }
            if "expected_standards" in item:
                payload["expected_standards"] = item["expected_standards"]
            results.append(payload)
            print(f"[{qid}] empty query")
            continue

        result = recommend(query, include_answer=False, max_standards=5)

        payload = {
            "id": qid,
            "retrieved_standards": result["standards"],
            "latency_seconds": round(result["latency"], 3),
        }

        # Your provided evaluator reads expected_standards from the same results file.
        if "expected_standards" in item:
            payload["expected_standards"] = item["expected_standards"]

        results.append(payload)
        print(f"[{qid}] {result['standards']} ({result['latency']:.2f}s)")

    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print(f"\nDone. Results saved to {args.output}")


if __name__ == "__main__":
    main()
