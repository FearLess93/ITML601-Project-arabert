import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

EXAMPLES_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(EXAMPLES_DIR))

from tier1_stats import bootstrap_metrics, exact_mcnemar, metric_pair


class Tier1StatsTests(unittest.TestCase):
    def setUp(self):
        self.frame = pd.DataFrame(
            {
                "row_id": range(8),
                "true_label": ["A", "A", "A", "A", "B", "B", "B", "B"],
                "arabert_pred": ["A", "A", "A", "B", "B", "B", "B", "B"],
                "tfidf_pred": ["A", "A", "B", "B", "A", "B", "B", "B"],
            }
        )

    def test_observed_metrics_are_computed(self):
        metrics = metric_pair(self.frame, ["A", "B"])
        self.assertGreater(metrics["arabert"]["accuracy"], 0.8)
        self.assertGreater(metrics["tfidf"]["accuracy"], 0.6)

    def test_bootstrap_is_seeded_and_returns_intervals(self):
        first = bootstrap_metrics(self.frame, ["A", "B"], resamples=500, seed=123)
        second = bootstrap_metrics(self.frame, ["A", "B"], resamples=500, seed=123)
        self.assertEqual(
            first["paired_difference_arabert_minus_tfidf"]["macro_f1"]["observed"],
            second["paired_difference_arabert_minus_tfidf"]["macro_f1"]["observed"],
        )
        interval = first["arabert"]["accuracy"]["confidence_interval_95"]
        self.assertLessEqual(interval["lower"], interval["upper"])

    def test_exact_mcnemar_contingency_and_two_sided_p(self):
        result = exact_mcnemar(self.frame)
        table = result["table"]
        self.assertEqual(table["arabert_correct_tfidf_correct"], 5)
        self.assertEqual(table["arabert_correct_tfidf_incorrect"], 2)
        self.assertEqual(table["arabert_incorrect_tfidf_correct"], 0)
        self.assertEqual(table["arabert_incorrect_tfidf_incorrect"], 1)
        self.assertEqual(result["p_value_two_sided"], 0.5)


if __name__ == "__main__":
    unittest.main()
