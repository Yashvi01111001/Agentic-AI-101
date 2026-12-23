"""Learning from mistakes: attempt -> feedback -> retry -> improve.

This is behaviour-level learning, honestly framed: the model's weights do
not change (that would be retraining). What changes is behaviour - the
agent receives its *specific* mistakes from the benchmark, turns them into
lessons, reuses those lessons on the next attempt, and stops as soon as it
meets the benchmark standard. Never perfect, always measured.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from . import analyst, benchmark
from .dataset import Dataset

LESSON_COMPUTE = "Always compute from the CSV; never answer business numbers from memory."
LESSON_EXACT = "Quote the exact computed figure; rough rounding fails the benchmark."
LESSON_ENTITY = "Name the entity the aggregation actually ranked first."


@dataclass
class RoundResult:
    round: int
    mean_score: float
    passed: bool
    lessons_learned: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "round": self.round,
            "mean_score": round(self.mean_score, 4),
            "passed": self.passed,
            "lessons_learned": self.lessons_learned,
        }


class LearningAgent:
    """A deliberately flawed demo agent that improves from feedback.

    Round 1 guesses from memory (the classic LLM failure). Feedback turns
    into lessons; each lesson removes one class of mistake. The same loop
    wraps a real LLM agent unchanged: attempt, score, feed mistakes back.
    """

    def __init__(self, ds: Dataset):
        self.ds = ds
        self.lessons: list[str] = []

    def attempt(self, question: str) -> analyst.Answer:
        correct = analyst.answer_question(self.ds, question)
        if LESSON_COMPUTE not in self.lessons:
            # Guessing: plausible-sounding, wrong, no computation.
            value = correct.facts.get("value", 0.0)
            guessed = value * 1.35 + 500
            return analyst.Answer(
                question,
                f"Based on typical performance, the answer is about {guessed:,.0f}.",
                {},
                tool_calls=(),
            )
        if LESSON_EXACT not in self.lessons:
            # Computes now, but rounds so roughly the benchmark rejects it.
            value = correct.facts.get("value", 0.0)
            rough = round(value * 1.06, -2) if abs(value) >= 1000 else round(value * 1.06)
            entity = correct.facts.get("entity", "")
            return analyst.Answer(
                question,
                f"The answer is {entity}, roughly {rough:,.0f}.",
                {},
                tool_calls=("load_csv", "compute"),
            )
        return correct

    def learn_from(self, report: benchmark.BenchmarkReport) -> list[str]:
        """Turn specific mistakes into reusable lessons."""
        new: list[str] = []
        all_mistakes = " ".join(m for r in report.results for m in r.mistakes)
        checks = [
            (LESSON_COMPUTE, "without computing" in all_mistakes or "invented" in all_mistakes),
            (LESSON_EXACT, "exact figure" in all_mistakes),
            (LESSON_ENTITY, "correct answer entity" in all_mistakes),
        ]
        for lesson, triggered in checks:
            if triggered and lesson not in self.lessons:
                # One new lesson per round keeps the journey readable;
                # lessons already learned are reused, never relearned.
                self.lessons.append(lesson)
                new.append(lesson)
                break
        return new


def run_learning_loop(ds: Dataset, max_rounds: int = 5) -> list[RoundResult]:
    agent = LearningAgent(ds)
    journey: list[RoundResult] = []
    for round_no in range(1, max_rounds + 1):
        report = benchmark.run_benchmark(ds, "learning-agent", agent.attempt)
        learned = [] if report.passed else agent.learn_from(report)
        journey.append(RoundResult(round_no, report.mean_score, report.passed, learned))
        if report.passed:
            break  # Standard met - stop. Perfection is not the target.
    return journey
