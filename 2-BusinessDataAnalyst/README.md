# Chapter 2: Business Data Analyst Agent

Chapter 1 builds agents that search and research. This chapter gives an
agent a real job that every business has:

> **A business has a spreadsheet and questions.** Which product makes the
> most money? Who is our best customer? Are we growing? The agent answers
> by computing from the sales CSV — never from memory — so it cannot
> invent numbers.

And because an agent you cannot trust is useless, the chapter adds the
two things that make it trustworthy:

1. **A benchmark.** Numbers can never be perfect — real data moves,
   rounding differs — so we *choose a benchmark* instead of chasing
   1.00: a fixed set of questions whose correct answers are computed
   from the data itself, a pass standard of **0.80**, and a version
   (**Benchmark v1**). When the data or questions change, that is
   Benchmark v2; scores are only compared within the same version.
2. **A learning loop.** Not testing only: the agent attempts the
   benchmark, receives its *specific* mistakes, turns them into lessons,
   retries, and stops as soon as it meets the standard. This is
   behaviour-level learning (the model's weights don't change — that
   would be retraining), which is how most production agents improve.

## Run it

No API key, standard library only:

```bash
cd 2-BusinessDataAnalyst
python -m data_analyst                 # demo: answers + benchmark + learning journey
python -m data_analyst --json          # machine-readable, CI-friendly exit code
python -m unittest discover -s tests   # 18 tests
```

Sample output: [`examples/sample_run.md`](examples/sample_run.md) —
benchmark mean 1.00 for the analyst agent, and the flawed demo agent
climbing **0.000 → 0.600 → 1.000** as it learns.

## Use your own business data

Generic by design — any sales CSV, any business:

```bash
python -m data_analyst --csv my_sales.csv --question "Which product has the highest revenue?"
python -m data_analyst --csv my_sales.csv --benchmark
python -m data_analyst --csv my_sales.csv --learn
```

Column names are detected through aliases (`order_date`/`date`,
`item`/`product`, `client`/`customer`, `qty`/`quantity`,
`sales_amount`/`revenue`/`amount`, ...). No revenue column? If quantity
and unit price exist, revenue is computed. Questions it answers: total
revenue, top/worst product, best customer, top region/category, revenue
by month, growth vs previous month, average order value, returns rate
and most-returned product (when a returns column exists — otherwise it
says so honestly instead of guessing).

## How the benchmark marks

Each answer is scored on three things:

| Check | Weight | What it catches |
|---|---|---|
| Correct entity | 0.40 | Naming the wrong top product/customer |
| Numeric accuracy | 0.40 | Quoting a value that doesn't match the computed answer (honest rounding passes) |
| Grounding | 0.20 | Any number not traceable to a computed aggregate — invented statistics |

Mistakes are reported specifically ("invented/unsupported number(s)
[999999.0] — not traceable to the data"), which is what makes the
learning loop possible: vague feedback teaches nothing.

## How the learning loop works

```
attempt benchmark → specific mistakes → lesson → retry → ... → standard met, stop
```

The bundled demo agent starts with the classic LLM failure — answering
business numbers from memory. Feedback teaches it, one lesson per round:
*compute from the CSV*, then *quote the exact computed figure*. Lessons
are remembered and reused, never relearned. It stops at the pass
standard rather than polishing forever: never perfect, always measured.

## Plugging in a real LLM agent

The deterministic analyst is the reference implementation. To benchmark
an LLM agent (e.g. the Chapter 1 Agno agent with a CSV tool), wrap it so
each attempt returns the same shape, and feed benchmark mistakes back
into its prompt:

```python
from data_analyst import load_csv, run_benchmark
from data_analyst.analyst import Answer

lessons = []
def llm_attempt(question: str) -> Answer:
    prompt = question + "\nLessons from previous attempts:\n" + "\n".join(lessons)
    reply = my_agno_agent.run(prompt)          # your Chapter 1 agent + CSV tool
    return Answer(question, reply.content, {}, tool_calls=("load_csv", "compute"))

report = run_benchmark(load_csv("my_sales.csv"), "llm-agent", llm_attempt)
lessons += [m for r in report.results for m in r.mistakes]
```

Same benchmark, same standard — now you can prove the LLM version is
actually getting better, round over round, instead of hoping.

## Roadmap ideas

- More question types: churn/inactive customers, seasonality, anomalies
- Benchmark packs per industry (retail, hospitality, wholesale)
- Persist lessons between runs so the agent starts smarter next time
- Cost/latency budgets in the benchmark (a correct answer that takes
  10 minutes still fails the business)
