import csv
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data_analyst import analyst, benchmark, learning
from data_analyst.dataset import detect_schema, load_csv, parse_date, parse_number

SAMPLE = Path(__file__).resolve().parent.parent / "data" / "sample_sales.csv"


def write_csv(rows, headers):
    fh = tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False, newline="")
    writer = csv.writer(fh)
    writer.writerow(headers)
    writer.writerows(rows)
    fh.close()
    return fh.name


class TestDataset(unittest.TestCase):
    def test_sample_loads(self):
        ds = load_csv(SAMPLE)
        self.assertEqual(len(ds.records), 84)
        self.assertTrue(ds.has_returns)
        self.assertTrue(ds.has_region)

    def test_schema_aliases(self):
        schema = detect_schema(["Order Date", "Item", "Client", "Qty", "Price"])
        self.assertEqual(schema["date"], "Order Date")
        self.assertEqual(schema["product"], "Item")
        self.assertEqual(schema["customer"], "Client")
        self.assertEqual(schema["quantity"], "Qty")
        self.assertEqual(schema["unit_price"], "Price")

    def test_revenue_computed_from_qty_times_price(self):
        path = write_csv(
            [["2025-01-05", "Widget", "Acme", 10, 25], ["2025-01-06", "Gadget", "Acme", 2, 100]],
            ["order_date", "item", "client", "qty", "price"],
        )
        ds = load_csv(path)
        self.assertEqual(analyst.total_revenue(ds), 450.0)

    def test_generic_business_csv(self):
        # A completely different business: bakery, different column names.
        path = write_csv(
            [
                ["05/01/2025", "Sourdough", "Cafe One", 20, 300],
                ["06/01/2025", "Croissant", "Cafe Two", 50, 200],
                ["05/02/2025", "Sourdough", "Cafe One", 30, 450],
            ],
            ["sale_date", "product_name", "buyer", "units_sold", "sales_amount"],
        )
        ds = load_csv(path)
        answer = analyst.answer_question(ds, "Which product has the highest revenue?")
        self.assertIn("Sourdough", answer.text)
        self.assertIn("750", answer.text)

    def test_parse_helpers(self):
        self.assertEqual(parse_number("1,234.50"), 1234.50)
        self.assertEqual(parse_number(""), 0.0)
        self.assertIsNotNone(parse_date("2025-03-04"))
        self.assertIsNotNone(parse_date("04/03/2025"))
        self.assertIsNone(parse_date("not a date"))


class TestAnalyst(unittest.TestCase):
    def setUp(self):
        self.ds = load_csv(SAMPLE)

    def test_total_revenue_matches_manual_sum(self):
        manual = sum(r.revenue for r in self.ds.records)
        answer = analyst.answer_question(self.ds, "What is the total revenue?")
        self.assertAlmostEqual(answer.facts["value"], manual)

    def test_top_product_and_customer(self):
        product = analyst.answer_question(self.ds, "Which product has the highest revenue?")
        customer = analyst.answer_question(self.ds, "Who is the best customer?")
        self.assertEqual(product.facts["entity"], max(analyst.revenue_by(self.ds, "product"), key=analyst.revenue_by(self.ds, "product").get))
        self.assertIn(customer.facts["entity"], customer.text)

    def test_monthly_table_and_growth(self):
        monthly = analyst.answer_question(self.ds, "Show revenue by month")
        self.assertIn("| Month | Revenue |", monthly.text)
        growth = analyst.answer_question(self.ds, "How much did revenue grow?")
        self.assertIn("%", growth.text)

    def test_returns(self):
        answer = analyst.answer_question(self.ds, "What is the returns rate?")
        self.assertAlmostEqual(answer.facts["value"], analyst.returns_rate(self.ds))

    def test_returns_without_column_is_honest(self):
        path = write_csv([["2025-01-01", "Widget", "Acme", 5, 50]], ["date", "product", "customer", "quantity", "revenue"])
        answer = analyst.answer_question(load_csv(path), "What is the returns rate?")
        self.assertIn("no returns column", answer.text)

    def test_unknown_question_offers_supported_ones(self):
        answer = analyst.answer_question(self.ds, "What is the weather?")
        self.assertIn("I can answer", answer.text)


class TestBenchmark(unittest.TestCase):
    def setUp(self):
        self.ds = load_csv(SAMPLE)

    def test_benchmark_is_versioned_with_standard(self):
        self.assertEqual(benchmark.BENCHMARK_VERSION, "v1")
        self.assertEqual(benchmark.PASS_STANDARD, 0.80)
        self.assertGreaterEqual(len(benchmark.build_benchmark(self.ds)), 5)

    def test_analyst_passes_benchmark(self):
        report = benchmark.run_benchmark(self.ds, "analyst", lambda q: analyst.answer_question(self.ds, q))
        self.assertTrue(report.passed)
        self.assertGreaterEqual(report.mean_score, benchmark.PASS_STANDARD)

    def test_invented_numbers_fail_with_specific_mistakes(self):
        bq = benchmark.build_benchmark(self.ds)[0]
        result = benchmark.score_answer(self.ds, bq, "Total revenue is about 999,999.", tool_calls=())
        self.assertFalse(result.passed)
        self.assertTrue(any("invented" in m for m in result.mistakes))
        self.assertTrue(any("without computing" in m for m in result.mistakes))

    def test_honest_rounding_passes_value_check(self):
        bq = benchmark.build_benchmark(self.ds)[1]  # top product
        rounded = round(bq.expected_value)
        result = benchmark.score_answer(
            self.ds, bq, f"{bq.expected_entity} made {rounded:,}.", tool_calls=("load_csv", "compute")
        )
        self.assertGreaterEqual(result.score, benchmark.PASS_STANDARD)


class TestLearningLoop(unittest.TestCase):
    def setUp(self):
        self.ds = load_csv(SAMPLE)

    def test_score_climbs_and_stops_at_standard(self):
        journey = learning.run_learning_loop(self.ds)
        scores = [r.mean_score for r in journey]
        self.assertEqual(scores, sorted(scores))  # never gets worse
        self.assertLess(scores[0], benchmark.PASS_STANDARD)
        self.assertTrue(journey[-1].passed)
        self.assertLessEqual(len(journey), 5)

    def test_lessons_are_specific_and_reused(self):
        agent = learning.LearningAgent(self.ds)
        report = benchmark.run_benchmark(self.ds, "flawed", agent.attempt)
        learned = agent.learn_from(report)
        self.assertEqual(learned, [learning.LESSON_COMPUTE])
        # Lesson is remembered, not relearned next round.
        report2 = benchmark.run_benchmark(self.ds, "flawed", agent.attempt)
        self.assertNotIn(learning.LESSON_COMPUTE, agent.learn_from(report2))

    def test_flawed_agent_starts_below_standard(self):
        agent = learning.LearningAgent(self.ds)
        report = benchmark.run_benchmark(self.ds, "flawed", agent.attempt)
        self.assertFalse(report.passed)


if __name__ == "__main__":
    unittest.main()
