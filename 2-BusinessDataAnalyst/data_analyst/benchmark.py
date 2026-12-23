"""A fixed benchmark for the analyst agent.

Numbers can never be perfect - real data moves, rounding differs, sources
disagree - so instead of chasing 1.00 we *choose a benchmark*: a fixed set
of questions whose correct answers are computed from the data itself, a
pass standard (0.80), and a version. Scores are only compared within the
same benchmark version; when the data or questions change, that is
Benchmark v2, not a silent edit.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from . import analyst
from .dataset import Dataset

BENCHMARK_VERSION = "v1"
PASS_STANDARD = 0.80  # good enough against the benchmark, not perfection

_NUMBER_RE = re.compile(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?")


def extract_numbers(text: str) -> list[float]:
    # Month labels like 2025-06 are identifiers, not numeric claims.
    text = re.sub(r"\b\d{4}-\d{2}\b", " ", text)
    return [float(m.replace(",", "")) for m in _NUMBER_RE.findall(text)]


@dataclass
class BenchmarkQuestion:
    id: str
    question: str
    expected_entity: str | None
    expected_value: float


@dataclass
class QuestionResult:
    id: str
    score: float
    passed: bool
    mistakes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {"id": self.id, "score": round(self.score, 4), "passed": self.passed, "mistakes": self.mistakes}


@dataclass
class BenchmarkReport:
    version: str
    agent: str
    mean_score: float
    passed: bool
    results: list[QuestionResult]

    def to_dict(self) -> dict:
        return {
            "benchmark": self.version,
            "agent": self.agent,
            "mean_score": round(self.mean_score, 4),
            "pass_standard": PASS_STANDARD,
            "passed": self.passed,
            "results": [r.to_dict() for r in self.results],
        }


def build_benchmark(ds: Dataset) -> list[BenchmarkQuestion]:
    """Benchmark v1: known-correct answers computed from the dataset."""
    questions = [
        BenchmarkQuestion("total-revenue", "What is the total revenue?", "total revenue", analyst.total_revenue(ds)),
    ]
    products = analyst.revenue_by(ds, "product")
    if products:
        name, value = next(iter(products.items()))
        questions.append(BenchmarkQuestion("top-product", "Which product has the highest revenue?", name, value))
    customers = analyst.revenue_by(ds, "customer")
    if customers:
        name, value = next(iter(customers.items()))
        questions.append(BenchmarkQuestion("top-customer", "Who is the best customer by revenue?", name, value))
    months = analyst.revenue_by_month(ds)
    if months:
        latest = list(months)[-1]
        questions.append(BenchmarkQuestion("monthly-revenue", "Show revenue by month.", latest, months[latest]))
    growth = analyst.growth_latest_month(ds)
    if growth:
        questions.append(BenchmarkQuestion("growth", "How much did revenue grow in the latest month?", growth[0], growth[4]))
    if ds.has_returns:
        questions.append(BenchmarkQuestion("returns-rate", "What is the returns rate?", "returns", analyst.returns_rate(ds)))
    return questions


def _value_score(expected: float, claimed: list[float]) -> float:
    if not claimed:
        return 0.0
    best = min(abs(c - expected) / max(abs(expected), 1e-9) for c in claimed)
    if best <= 0.01:
        return 1.0
    if best <= 0.10:
        return 0.5
    return 0.0


def _is_supported(value: float, evidence: list[float]) -> bool:
    for ev in evidence:
        if abs(value - ev) <= max(0.5, abs(ev) * 0.01):
            return True
        # Honest rounding of a computed value (share %, growth %) is fine.
        if abs(value - round(ev, 1)) < 1e-9 or abs(value - round(ev)) < 1e-9:
            return True
    return False


def score_answer(ds: Dataset, bq: BenchmarkQuestion, answer_text: str, tool_calls: tuple[str, ...] = ()) -> QuestionResult:
    mistakes: list[str] = []
    claimed = extract_numbers(answer_text)

    # Entity: did it name the right product/customer/month?
    if bq.expected_entity and bq.expected_entity.lower() in answer_text.lower():
        entity_score = 1.0
    else:
        entity_score = 0.0
        mistakes.append(f"did not name the correct answer entity ({bq.expected_entity})")

    # Numeric accuracy against the known-correct value.
    value_score = _value_score(bq.expected_value, claimed)
    if value_score < 1.0:
        mistakes.append(
            f"quoted value does not match the computed value {bq.expected_value:,.2f} "
            "(compute from the CSV and quote the exact figure)"
        )

    # Grounding: every number must be traceable to a computed aggregate.
    evidence = analyst.evidence_numbers(ds)
    # Shares/percentages derived from aggregates are also legitimate.
    total = analyst.total_revenue(ds)
    if total:
        evidence += [v / total * 100 for v in evidence]
    unsupported = [c for c in claimed if not _is_supported(c, evidence)]
    grounding_score = 1.0 - len(unsupported) / len(claimed) if claimed else 0.0
    if unsupported:
        mistakes.append(f"invented/unsupported number(s) {unsupported} - not traceable to the data")

    if "compute" not in tool_calls:
        mistakes.append("answered without computing from the data")

    score = 0.40 * entity_score + 0.40 * value_score + 0.20 * grounding_score
    return QuestionResult(bq.id, score, score >= PASS_STANDARD, mistakes)


def run_benchmark(ds: Dataset, agent_name: str, answer_fn) -> BenchmarkReport:
    """answer_fn(question_text) -> analyst.Answer (or object with .text/.tool_calls)."""
    results = []
    for bq in build_benchmark(ds):
        answer = answer_fn(bq.question)
        results.append(score_answer(ds, bq, answer.text, getattr(answer, "tool_calls", ())))
    mean = sum(r.score for r in results) / len(results) if results else 0.0
    return BenchmarkReport(BENCHMARK_VERSION, agent_name, mean, mean >= PASS_STANDARD, results)
