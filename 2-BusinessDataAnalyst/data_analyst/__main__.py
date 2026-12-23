"""CLI: ask questions, run the benchmark, watch the agent learn.

    python -m data_analyst                      # demo on sample data
    python -m data_analyst --csv my_sales.csv --question "Top product?"
    python -m data_analyst --csv my_sales.csv --benchmark
    python -m data_analyst --learn              # score journey
    python -m data_analyst --json               # machine-readable (CI)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import analyst, benchmark, learning
from .dataset import load_csv

SAMPLE = Path(__file__).resolve().parent.parent / "data" / "sample_sales.csv"
DEMO_QUESTIONS = [
    "What is the total revenue?",
    "Which product has the highest revenue?",
    "Who is the best customer by revenue?",
    "How much did revenue grow in the latest month?",
    "What is the returns rate?",
]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="data_analyst", description="Business data analyst agent")
    parser.add_argument("--csv", default=str(SAMPLE), help="sales CSV to analyse (default: bundled sample)")
    parser.add_argument("--question", help="ask one question about the CSV")
    parser.add_argument("--benchmark", action="store_true", help="run Benchmark v1")
    parser.add_argument("--learn", action="store_true", help="run the learning loop and show the score journey")
    parser.add_argument("--json", action="store_true", help="JSON output")
    args = parser.parse_args(argv)

    ds = load_csv(args.csv)
    if not ds.records:
        print(f"No records found in {args.csv}", file=sys.stderr)
        return 2

    if args.question:
        answer = analyst.answer_question(ds, args.question)
        print(json.dumps({"question": args.question, "answer": answer.text}, indent=2) if args.json else answer.text)
        return 0

    report = benchmark.run_benchmark(ds, "analyst-agent", lambda q: analyst.answer_question(ds, q))
    journey = learning.run_learning_loop(ds) if (args.learn or not args.benchmark) else []

    if args.json:
        print(json.dumps({"benchmark": report.to_dict(), "learning_journey": [r.to_dict() for r in journey]}, indent=2))
        return 0 if report.passed else 1

    print(f"Business data analyst agent - {args.csv} ({len(ds.records)} records)\n")
    for question in DEMO_QUESTIONS:
        print(f"Q: {question}\nA: {analyst.answer_question(ds, question).text}\n")

    print(f"Benchmark {report.version} (pass standard {benchmark.PASS_STANDARD:.2f}, not perfection):")
    for result in report.results:
        mark = "PASS" if result.passed else "FAIL"
        print(f"  [{mark}] {result.id}: {result.score:.2f}")
    print(f"  Mean score: {report.mean_score:.2f} - {'passed' if report.passed else 'below standard'}\n")

    if journey:
        print("Learning loop (flawed agent improves from its mistakes):")
        for r in journey:
            print(f"  Round {r.round}: {r.mean_score:.3f} {'- standard met, stopping' if r.passed else '- below standard'}")
            for lesson in r.lessons_learned:
                print(f"    Lesson learned: {lesson}")
    return 0 if report.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
