"""The business data analyst agent.

Real job: a business has a spreadsheet and questions. This agent answers
by *computing from the data* - never from memory - so every number it
quotes is traceable to the CSV. Deterministic and standard-library only,
which makes it usable as the reference implementation that an LLM-backed
version (see README adapter sketch) is benchmarked against.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

from .dataset import Dataset


def money(value: float) -> str:
    return f"{value:,.2f}"


@dataclass
class Answer:
    question: str
    text: str
    facts: dict = field(default_factory=dict)
    tool_calls: tuple[str, ...] = ("load_csv", "compute")


# --- Aggregations (also used by the benchmark as known-correct answers) ---

def total_revenue(ds: Dataset) -> float:
    return sum(r.revenue for r in ds.records)


def revenue_by(ds: Dataset, key: str) -> dict[str, float]:
    totals: dict[str, float] = defaultdict(float)
    for r in ds.records:
        totals[getattr(r, key) or "Unknown"] += r.revenue
    return dict(sorted(totals.items(), key=lambda kv: kv[1], reverse=True))


def revenue_by_month(ds: Dataset) -> dict[str, float]:
    totals: dict[str, float] = defaultdict(float)
    for r in ds.records:
        if r.date:
            totals[r.date.strftime("%Y-%m")] += r.revenue
    return dict(sorted(totals.items()))


def growth_latest_month(ds: Dataset) -> tuple[str, str, float, float, float] | None:
    """(latest, previous, latest_rev, previous_rev, pct_change) or None."""
    months = revenue_by_month(ds)
    if len(months) < 2:
        return None
    keys = list(months)
    latest, previous = keys[-1], keys[-2]
    if months[previous] == 0:
        return None
    pct = (months[latest] - months[previous]) / months[previous] * 100
    return latest, previous, months[latest], months[previous], pct


def returns_rate(ds: Dataset) -> float:
    units = sum(r.quantity for r in ds.records)
    returned = sum(r.returns for r in ds.records)
    return returned / units * 100 if units else 0.0


def most_returned_product(ds: Dataset) -> tuple[str, float]:
    totals: dict[str, float] = defaultdict(float)
    for r in ds.records:
        totals[r.product] += r.returns
    return max(totals.items(), key=lambda kv: kv[1]) if totals else ("", 0.0)


def evidence_numbers(ds: Dataset) -> list[float]:
    """Every aggregate a correct answer may legitimately quote."""
    values = [total_revenue(ds), float(len(ds.records))]
    for key in ("product", "customer", "region", "category"):
        values.extend(revenue_by(ds, key).values())
    values.extend(revenue_by_month(ds).values())
    growth = growth_latest_month(ds)
    if growth:
        values.append(growth[4])
    if ds.has_returns:
        values.append(returns_rate(ds))
        values.append(most_returned_product(ds)[1])
    if ds.records:
        values.append(total_revenue(ds) / len(ds.records))
    return values


# --- Question answering ---

def _top_answer(ds: Dataset, question: str, key: str, label: str, worst: bool = False) -> Answer:
    totals = revenue_by(ds, key)
    if not totals:
        return Answer(question, f"No {label} data in this file.")
    items = list(totals.items())
    name, value = items[-1] if worst else items[0]
    share = value / total_revenue(ds) * 100 if total_revenue(ds) else 0.0
    word = "lowest" if worst else "top"
    text = (
        f"The {word} {label} by revenue is {name} with {money(value)} "
        f"({share:.1f}% of total revenue {money(total_revenue(ds))})."
    )
    return Answer(question, text, {"entity": name, "value": value, "share_pct": share})


def answer_question(ds: Dataset, question: str) -> Answer:
    q = question.lower()
    worst = any(w in q for w in ("worst", "lowest", "least", "bottom"))

    if "return" in q:
        if not ds.has_returns:
            return Answer(question, "This file has no returns column, so returns cannot be computed from it.")
        rate = returns_rate(ds)
        name, count = most_returned_product(ds)
        text = (
            f"The returns rate is {rate:.2f}% of units sold. "
            f"The most returned product is {name} with {count:,.0f} returns."
        )
        return Answer(question, text, {"entity": name, "value": rate, "returns": count})

    if "growth" in q or "grow" in q or "change" in q:
        growth = growth_latest_month(ds)
        if not growth:
            return Answer(question, "Need at least two months of dated sales to compute growth.")
        latest, previous, latest_rev, previous_rev, pct = growth
        direction = "up" if pct >= 0 else "down"
        text = (
            f"Revenue in {latest} was {money(latest_rev)}, {direction} {abs(pct):.1f}% "
            f"from {money(previous_rev)} in {previous} (growth {pct:.1f}%)."
        )
        return Answer(question, text, {"entity": latest, "value": pct})

    if "month" in q or "monthly" in q or "trend" in q:
        months = revenue_by_month(ds)
        if not months:
            return Answer(question, "No dated records, so monthly revenue cannot be computed.")
        rows = "\n".join(f"| {m} | {money(v)} |" for m, v in months.items())
        latest = list(months)[-1]
        text = f"Revenue by month:\n\n| Month | Revenue |\n|---|---|\n{rows}\n\nLatest month {latest}: {money(months[latest])}."
        return Answer(question, text, {"entity": latest, "value": months[latest]})

    if "average" in q and ("order" in q or "sale" in q or "transaction" in q):
        avg = total_revenue(ds) / len(ds.records) if ds.records else 0.0
        text = f"Average order value is {money(avg)} across {len(ds.records)} records (total revenue {money(total_revenue(ds))})."
        return Answer(question, text, {"entity": "average order", "value": avg})

    if "product" in q or "item" in q:
        return _top_answer(ds, question, "product", "product", worst)
    if "customer" in q or "client" in q or "buyer" in q:
        return _top_answer(ds, question, "customer", "customer", worst)
    if "region" in q and ds.has_region:
        return _top_answer(ds, question, "region", "region", worst)
    if "category" in q and ds.has_category:
        return _top_answer(ds, question, "category", "category", worst)

    if "total" in q or "revenue" in q or "sales" in q:
        total = total_revenue(ds)
        text = f"Total revenue is {money(total)} across {len(ds.records)} records."
        return Answer(question, text, {"entity": "total revenue", "value": total})

    top_product = _top_answer(ds, question, "product", "product")
    text = (
        "I can answer questions about total revenue, top/worst product, "
        "best customer, revenue by month, growth, average order value and "
        f"returns. For example: {top_product.text}"
    )
    return Answer(question, text, top_product.facts)
