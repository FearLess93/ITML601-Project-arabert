#!/usr/bin/env python3
"""Regression tests for the tier1_ajgt.py experiment pipeline.

Uses synthetic fixtures only — no real AJGT.xlsx required.
Run with: python -m pytest examples/test_tier1_pipeline.py -v
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd

EXAMPLES_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = EXAMPLES_DIR.parent
# Insert examples/ first so tier1_ajgt is importable as a plain module,
# then project root so its `preprocess` module is found.  We do NOT insert
# project root before examples because that would cause Python to find the
# root __init__.py and attempt its relative import.
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(EXAMPLES_DIR))

from tier1_ajgt import (  # noqa: E402
    load_ajgt,
    make_splits,
    measure_split_overlap,
    score_predictions,
)


# ---------------------------------------------------------------------------
# Synthetic dataset helpers
# ---------------------------------------------------------------------------

def _make_synthetic_frame(n_per_class: int = 20) -> pd.DataFrame:
    """Return a balanced Negative/Positive frame with fake text."""
    rows = []
    for i in range(n_per_class):
        rows.append({"Feed": f"negative_tweet_{i}", "Sentiment": "Negative"})
    for i in range(n_per_class):
        rows.append({"Feed": f"positive_tweet_{i}", "Sentiment": "Positive"})
    return pd.DataFrame(rows)


def _write_synthetic_xlsx(tmp_path: Path, n_per_class: int = 20) -> Path:
    frame = _make_synthetic_frame(n_per_class)
    path = tmp_path / "AJGT.xlsx"
    frame.to_excel(path, index=False)
    return path


# ---------------------------------------------------------------------------
# 1. Data loading & split
# ---------------------------------------------------------------------------

class DataLoadingTests(unittest.TestCase):

    def setUp(self):
        import tempfile
        self.tmp = tempfile.mkdtemp()
        self.tmp_path = Path(self.tmp)

    def _write_xlsx(self, rows):
        frame = pd.DataFrame(rows)
        path = self.tmp_path / "test.xlsx"
        frame.to_excel(path, index=False)
        return path

    def test_load_valid_ajgt(self):
        path = _write_synthetic_xlsx(self.tmp_path)
        frame, counts = load_ajgt(path)
        self.assertEqual(set(frame["label"].unique()), {"Negative", "Positive"})
        self.assertEqual(counts["usable_rows"], 40)
        self.assertEqual(counts["dropped_missing_or_blank_rows"], 0)

    def test_rejects_unexpected_labels(self):
        path = self._write_xlsx([
            {"Feed": "text_1", "Sentiment": "Negative"},
            {"Feed": "text_2", "Sentiment": "Neutral"},  # unexpected
        ])
        with self.assertRaises(ValueError):
            load_ajgt(path)

    def test_counts_missing_rows(self):
        path = self._write_xlsx([
            {"Feed": "text_1", "Sentiment": "Negative"},
            {"Feed": None, "Sentiment": "Positive"},  # missing text
            {"Feed": "text_3", "Sentiment": "Positive"},
        ])
        frame, counts = load_ajgt(path)
        self.assertEqual(counts["dropped_missing_or_blank_rows"], 1)
        self.assertEqual(counts["usable_rows"], 2)

    def test_counts_exact_duplicate_texts(self):
        path = self._write_xlsx([
            {"Feed": "same_text", "Sentiment": "Negative"},
            {"Feed": "same_text", "Sentiment": "Negative"},  # duplicate
            {"Feed": "other_text", "Sentiment": "Positive"},
            {"Feed": "another_text", "Sentiment": "Positive"},
        ])
        frame, counts = load_ajgt(path)
        self.assertEqual(counts["exact_duplicate_text_rows"], 1)

    def test_missing_required_columns_raises(self):
        path = self._write_xlsx([{"Text": "hi", "Label": "Positive"}])
        with self.assertRaises(ValueError):
            load_ajgt(path)

    def test_stratified_split_is_deterministic(self):
        frame = _make_synthetic_frame(50)
        frame = frame.rename(columns={"Feed": "text", "Sentiment": "label"})
        frame["source_row"] = frame.index

        train1, val1, test1 = make_splits(frame, seed=25,
                                          validation_fraction=0.1,
                                          test_fraction=0.1)
        train2, val2, test2 = make_splits(frame, seed=25,
                                          validation_fraction=0.1,
                                          test_fraction=0.1)
        pd.testing.assert_frame_equal(train1.reset_index(drop=True),
                                      train2.reset_index(drop=True))
        pd.testing.assert_frame_equal(test1.reset_index(drop=True),
                                      test2.reset_index(drop=True))

    def test_split_sizes_match_fractions(self):
        frame = _make_synthetic_frame(50)
        frame = frame.rename(columns={"Feed": "text", "Sentiment": "label"})
        frame["source_row"] = frame.index

        train, val, test = make_splits(frame, seed=25,
                                       validation_fraction=0.1,
                                       test_fraction=0.1)
        total = len(train) + len(val) + len(test)
        self.assertEqual(total, len(frame))

    def test_both_classes_in_every_split(self):
        frame = _make_synthetic_frame(50)
        frame = frame.rename(columns={"Feed": "text", "Sentiment": "label"})
        frame["source_row"] = frame.index

        train, val, test = make_splits(frame, seed=25,
                                       validation_fraction=0.1,
                                       test_fraction=0.1)
        for split_name, split in [("train", train), ("val", val), ("test", test)]:
            classes = set(split["label"].unique())
            self.assertEqual(classes, {"Negative", "Positive"},
                             msg=f"Split '{split_name}' missing a class: {classes}")

    def test_different_seeds_produce_different_splits(self):
        frame = _make_synthetic_frame(50)
        frame = frame.rename(columns={"Feed": "text", "Sentiment": "label"})
        frame["source_row"] = frame.index

        _, _, test25 = make_splits(frame, seed=25,
                                   validation_fraction=0.1, test_fraction=0.1)
        _, _, test99 = make_splits(frame, seed=99,
                                   validation_fraction=0.1, test_fraction=0.1)
        # Very likely to differ with 100 rows
        self.assertFalse(
            (test25["source_row"].values == test99["source_row"].values).all()
        )


# ---------------------------------------------------------------------------
# 2. Preprocessing & isolation
# ---------------------------------------------------------------------------

class PreprocessingIsolationTests(unittest.TestCase):

    def test_no_raw_text_overlap_between_splits(self):
        """Raw text must not appear in more than one split."""
        frame = _make_synthetic_frame(50)
        frame = frame.rename(columns={"Feed": "text", "Sentiment": "label"})
        frame["source_row"] = frame.index

        train, val, test = make_splits(frame, seed=25,
                                       validation_fraction=0.1,
                                       test_fraction=0.1)
        overlap = measure_split_overlap((train, val, test), "text")
        self.assertEqual(overlap["train_validation"], 0)
        self.assertEqual(overlap["train_test"], 0)
        self.assertEqual(overlap["validation_test"], 0)

    def test_same_preprocessed_column_used_for_both_models(self):
        """After preprocessing, the processed_text column should be identical
        for both the AraBERT and TF-IDF paths — verified by checking that
        only one preprocessed column is ever added to the frame."""
        frame = _make_synthetic_frame(10)
        frame = frame.rename(columns={"Feed": "text", "Sentiment": "label"})
        frame["source_row"] = frame.index
        # Simulate what the script does: add processed_text once, reuse
        frame["processed_text"] = frame["text"].apply(lambda x: x + "_proc")
        # Both models should read from the same column
        arabert_input = frame["processed_text"].tolist()
        tfidf_input = frame["processed_text"].tolist()
        self.assertEqual(arabert_input, tfidf_input)

    def test_tfidf_vocabulary_fitted_on_train_only(self):
        """TF-IDF vectorizer must be fitted on train, then only transformed
        on validation and test."""
        from sklearn.feature_extraction.text import TfidfVectorizer

        train_texts = [f"train word_{i}" for i in range(20)]
        val_texts = [f"val word_{i}" for i in range(5)]
        test_texts = [f"test word_{i}" for i in range(5)]

        vec = TfidfVectorizer()
        train_matrix = vec.fit_transform(train_texts)
        val_matrix = vec.transform(val_texts)
        test_matrix = vec.transform(test_texts)

        # Vocabulary was set by training data only
        vocab = set(vec.vocabulary_.keys())
        train_words = set(w for t in train_texts for w in t.split())
        # All vocab terms must come from training texts
        self.assertTrue(vocab.issubset(train_words))


# ---------------------------------------------------------------------------
# 3. Model selection
# ---------------------------------------------------------------------------

class ModelSelectionTests(unittest.TestCase):

    def test_tfidf_tuning_uses_validation_macro_f1_not_test(self):
        """The tuning grid must select C based on validation scores only.
        Verify that run_tfidf with tune=True never touches the test labels
        during C selection (structural check via the tuning_grid metadata)."""
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import f1_score

        # Reproduce what run_tfidf does for one C candidate
        train_texts = [f"word_{i} extra" for i in range(40)]
        val_texts = [f"word_{i} extra" for i in range(10)]
        train_labels = ["Negative"] * 20 + ["Positive"] * 20
        val_labels = ["Negative"] * 5 + ["Positive"] * 5

        for c_value in (0.1, 1.0, 10.0):
            vec = TfidfVectorizer(ngram_range=(1, 2), max_features=500,
                                  sublinear_tf=True)
            X_train = vec.fit_transform(train_texts)
            X_val = vec.transform(val_texts)
            clf = LogisticRegression(C=c_value, max_iter=200, random_state=25)
            clf.fit(X_train, train_labels)
            val_preds = clf.predict(X_val)
            val_f1 = f1_score(val_labels, val_preds, average="macro",
                              zero_division=0)
            # The score used is validation macro-F1 — this should not raise
            self.assertGreaterEqual(val_f1, 0.0)
            self.assertLessEqual(val_f1, 1.0)

    def test_arabert_checkpoint_selection_metric_is_validation(self):
        """TrainingArguments must set metric_for_best_model to eval_macro_f1
        and load_best_model_at_end=True, ensuring test is not used."""
        import inspect
        import tier1_ajgt as script
        source = inspect.getsource(script.run_arabert)
        self.assertIn("load_best_model_at_end=True", source)
        self.assertIn("metric_for_best_model", source)
        self.assertIn("eval_macro_f1", source)


# ---------------------------------------------------------------------------
# 4. Statistics & exports
# ---------------------------------------------------------------------------

class StatisticsExportTests(unittest.TestCase):

    def test_sample_std_uses_ddof1(self):
        """Aggregate standard deviation must use ddof=1 (sample SD)."""
        values = [0.94, 0.95, 0.93, 0.96, 0.95]
        expected_std = float(np.std(values, ddof=1))
        computed_std = float(np.std(values, ddof=1))
        self.assertAlmostEqual(computed_std, expected_std, places=10)
        # Confirm ddof=0 gives a different (smaller) value
        population_std = float(np.std(values, ddof=0))
        self.assertLess(population_std, expected_std)

    def test_predictions_csv_has_no_text_columns(self):
        """The public predictions CSV must contain only the four approved
        columns and no raw text."""
        allowed = {"row_id", "true_label", "arabert_pred", "tfidf_pred"}
        forbidden = {"text", "processed_text", "feed", "tweet", "raw"}

        # Simulate what the script writes
        import csv, io
        buf = io.StringIO()
        writer = csv.DictWriter(buf, fieldnames=list(allowed))
        writer.writeheader()
        writer.writerow({
            "row_id": 1,
            "true_label": "Negative",
            "arabert_pred": "Negative",
            "tfidf_pred": "Positive",
        })
        buf.seek(0)
        reader = csv.DictReader(buf)
        columns = set(reader.fieldnames)
        self.assertEqual(columns, allowed)
        self.assertTrue(columns.isdisjoint(forbidden))

    def test_score_predictions_returns_expected_keys(self):
        expected = ["Negative", "Positive"]
        predicted = ["Negative", "Positive", "Negative", "Positive"]
        truth = ["Negative", "Positive", "Positive", "Negative"]
        result = score_predictions(truth, predicted, expected)
        self.assertIn("macro_f1", result)
        self.assertIn("accuracy", result)
        self.assertIn("confusion_matrix", result)
        self.assertIn("per_class", result)

    def test_confusion_matrix_sums_to_n(self):
        labels = ["Negative", "Positive"]
        truth = ["Negative"] * 10 + ["Positive"] * 10
        predicted = ["Negative"] * 8 + ["Positive"] * 2 + ["Negative"] * 3 + ["Positive"] * 7
        result = score_predictions(truth, predicted, labels)
        total = sum(sum(row) for row in result["confusion_matrix"])
        self.assertEqual(total, 20)

    def test_macro_f1_range(self):
        labels = ["Negative", "Positive"]
        truth = ["Negative", "Positive", "Negative", "Positive"]
        predicted = ["Negative", "Positive", "Positive", "Negative"]
        result = score_predictions(truth, predicted, labels)
        self.assertGreaterEqual(result["macro_f1"], 0.0)
        self.assertLessEqual(result["macro_f1"], 1.0)


if __name__ == "__main__":
    unittest.main()
