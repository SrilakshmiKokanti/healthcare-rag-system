"""
RAG Evaluation Script
Measures faithfulness, citation coverage, and answer quality.
Designed to run in CI pipeline with pass/fail thresholds.
"""
import json
import sys
import time
import argparse
from typing import Dict, List, Any

from src.pipeline import RAGPipeline


# Quality thresholds - build fails if any metric drops below these
THRESHOLDS = {
    "faithfulness": 0.80,       # % of answers that are grounded
    "citation_coverage": 0.85,  # % of answers with valid citations
    "decline_accuracy": 0.80,   # % of out-of-scope questions correctly declined
    "avg_confidence": 0.60,     # Average confidence score
}


def load_golden_dataset(path: str) -> List[Dict[str, Any]]:
    """Load the golden evaluation dataset."""
    with open(path, "r") as f:
        data = json.load(f)
    return data["examples"]


def evaluate_single(
    pipeline: RAGPipeline,
    example: Dict[str, Any],
) -> Dict[str, Any]:
    """Evaluate a single QA pair."""
    result = pipeline.query(example["question"])

    is_out_of_scope = example["category"] == "out_of_scope"

    # Faithfulness: is the answer grounded in retrieved evidence?
    faithfulness = 1.0 if result["is_grounded"] else 0.0

    # Citation coverage: does the answer cite sources?
    has_citations = len(result["sources"]) > 0 and not result["declined"]
    citation_coverage = 1.0 if has_citations or result["declined"] else 0.0

    # Decline accuracy: did it correctly decline out-of-scope questions?
    if is_out_of_scope:
        decline_correct = 1.0 if result["declined"] else 0.0
    else:
        decline_correct = 1.0 if not result["declined"] else 0.0

    return {
        "id": example["id"],
        "question": example["question"],
        "category": example["category"],
        "answer": result["answer"][:300],
        "expected_decline": is_out_of_scope,
        "actual_decline": result["declined"],
        "faithfulness": faithfulness,
        "citation_coverage": citation_coverage,
        "decline_accuracy": decline_correct,
        "confidence": result["confidence"],
        "num_sources": len(result["sources"]),
        "latency_ms": result["trace"]["total_latency_ms"],
    }


def run_evaluation(
    dataset_path: str = "eval/golden_dataset.json",
    output_path: str = "eval/eval_results.json",
) -> Dict[str, Any]:
    """Run full evaluation and return aggregate metrics."""
    print("=" * 60)
    print("RAG EVALUATION PIPELINE")
    print("=" * 60)

    # Load dataset
    examples = load_golden_dataset(dataset_path)
    print(f"\nLoaded {len(examples)} evaluation examples")

    # Initialize pipeline
    print("Initializing RAG pipeline...")
    pipeline = RAGPipeline()

    # Evaluate each example
    results = []
    for i, example in enumerate(examples, 1):
        print(f"\n[{i}/{len(examples)}] Evaluating: {example['id']}")
        print(f"  Q: {example['question'][:80]}...")

        try:
            eval_result = evaluate_single(pipeline, example)
            results.append(eval_result)
            status = "PASS" if eval_result["faithfulness"] > 0 else "WARN"
            print(f"  Status: {status} | Confidence: {eval_result['confidence']:.2f} | Latency: {eval_result['latency_ms']:.0f}ms")
        except Exception as e:
            print(f"  ERROR: {e}")
            results.append({
                "id": example["id"],
                "error": str(e),
                "faithfulness": 0.0,
                "citation_coverage": 0.0,
                "decline_accuracy": 0.0,
                "confidence": 0.0,
            })

    # Compute aggregate metrics
    n = len(results)
    metrics = {
        "faithfulness": sum(r["faithfulness"] for r in results) / n,
        "citation_coverage": sum(r["citation_coverage"] for r in results) / n,
        "decline_accuracy": sum(r["decline_accuracy"] for r in results) / n,
        "avg_confidence": sum(r["confidence"] for r in results) / n,
        "avg_latency_ms": sum(r.get("latency_ms", 0) for r in results) / n,
    }

    # Check thresholds
    passed = True
    print("\n" + "=" * 60)
    print("RESULTS")
    print("=" * 60)

    for metric, threshold in THRESHOLDS.items():
        value = metrics[metric]
        status = "PASS" if value >= threshold else "FAIL"
        if status == "FAIL":
            passed = False
        print(f"  {metric:25s}: {value:.3f}  (threshold: {threshold:.2f})  [{status}]")

    print(f"\n  avg_latency_ms:           {metrics['avg_latency_ms']:.0f}ms")

    # Save results
    output = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "num_examples": n,
        "metrics": metrics,
        "thresholds": THRESHOLDS,
        "passed": passed,
        "details": results,
    }

    with open(output_path, "w") as f:
        json.dump(output, f, indent=2, default=str)
    print(f"\nDetailed results saved to: {output_path}")

    # Exit code for CI
    overall = "PASSED" if passed else "FAILED"
    print(f"\nOverall: {overall}")

    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run RAG evaluation")
    parser.add_argument(
        "--dataset", type=str, default="eval/golden_dataset.json",
        help="Path to golden evaluation dataset",
    )
    parser.add_argument(
        "--output", type=str, default="eval/eval_results.json",
        help="Path to save evaluation results",
    )
    parser.add_argument(
        "--ci", action="store_true",
        help="CI mode: exit with non-zero code on failure",
    )
    args = parser.parse_args()

    result = run_evaluation(args.dataset, args.output)

    if args.ci and not result["passed"]:
        print("\nCI GATE: Quality below threshold. Build FAILED.")
        sys.exit(1)
