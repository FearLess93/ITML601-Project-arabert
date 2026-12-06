#!/usr/bin/env python3
"""Bootstrap confidence intervals and exact McNemar test for paired predictions."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-md", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=25)
    parser.add_argument("--resamples", type=int, default=10_000)
    return parser.parse_args()


def load_predictions(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    required = {"row_id", "true_label", "arabert_pred", "tfidf_pred"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Missing prediction columns: {sorted(missing)}")
    forbidden = {"text", "processed_text"}
    if forbidden.intersection(frame.columns):
        raise ValueError("Predictions CSV must not contain tweet text.")
    if frame.empty:
        raise ValueError("Predictions CSV is empty.")
    return frame


def metric_pair(frame: pd.DataFrame, labels: list[str]) -> dict[str, dict[str, float]]:
    truth = frame["true_label"].tolist()
    arabert = frame["arabert_pred"].tolist()
    tfidf = frame["tfidf_pred"].tolist()
    return {
        "arabert": {
            "macro_f1": float(
                f1_score(truth, arabert, labels=labels, average="macro", zero_division=0)
            ),
            "accuracy": float(accuracy_score(truth, arabert)),
        },
        "tfidf": {
            "macro_f1": float(
                f1_score(truth, tfidf, labels=labels, average="macro", zero_division=0)
            ),
            "accuracy": float(accuracy_score(truth, tfidf)),
        },
    }


def percentile_interval(values: np.ndarray, confidence: float = 0.95) -> dict[str, float]:
    alpha = (1.0 - confidence) / 2.0
    low, high = np.quantile(values, [alpha, 1.0 - alpha])
    return {"lower": float(low), "upper": float(high)}


def bootstrap_metrics(
    frame: pd.DataFrame,
    labels: list[str],
    resamples: int,
    seed: int,
) -> dict[str, object]:
    if resamples <= 0:
        raise ValueError("resamples must be positive.")
    rng = np.random.default_rng(seed)
    n = len(frame)
    arabert_f1 = np.empty(resamples)
    tfidf_f1 = np.empty(resamples)
    arabert_accuracy = np.empty(resamples)
    tfidf_accuracy = np.empty(resamples)
    difference_f1 = np.empty(resamples)
    difference_accuracy = np.empty(resamples)

    truth = frame["true_label"].to_numpy()
    arabert = frame["arabert_pred"].to_numpy()
    tfidf = frame["tfidf_pred"].to_numpy()
    for index in range(resamples):
        sample = rng.integers(0, n, size=n)
        arabert_f1[index] = f1_score(
            truth[sample], arabert[sample], labels=labels, average="macro", zero_division=0
        )
        tfidf_f1[index] = f1_score(
            truth[sample], tfidf[sample], labels=labels, average="macro", zero_division=0
        )
        arabert_accuracy[index] = accuracy_score(truth[sample], arabert[sample])
        tfidf_accuracy[index] = accuracy_score(truth[sample], tfidf[sample])
        difference_f1[index] = arabert_f1[index] - tfidf_f1[index]
        difference_accuracy[index] = arabert_accuracy[index] - tfidf_accuracy[index]

    observed = metric_pair(frame, labels)
    return {
        "arabert": {
            "macro_f1": {
                "observed": observed["arabert"]["macro_f1"],
                "confidence_interval_95": percentile_interval(arabert_f1),
            },
            "accuracy": {
                "observed": observed["arabert"]["accuracy"],
                "confidence_interval_95": percentile_interval(arabert_accuracy),
            },
        },
        "tfidf": {
            "macro_f1": {
                "observed": observed["tfidf"]["macro_f1"],
                "confidence_interval_95": percentile_interval(tfidf_f1),
            },
            "accuracy": {
                "observed": observed["tfidf"]["accuracy"],
                "confidence_interval_95": percentile_interval(tfidf_accuracy),
            },
        },
        "paired_difference_arabert_minus_tfidf": {
            "macro_f1": {
                "observed": observed["arabert"]["macro_f1"] - observed["tfidf"]["macro_f1"],
                "confidence_interval_95": percentile_interval(difference_f1),
            },
            "accuracy": {
                "observed": observed["arabert"]["accuracy"] - observed["tfidf"]["accuracy"],
                "confidence_interval_95": percentile_interval(difference_accuracy),
            },
        },
    }


def exact_mcnemar(frame: pd.DataFrame) -> dict[str, object]:
    truth = frame["true_label"].to_numpy()
    arabert_correct = frame["arabert_pred"].to_numpy() == truth
    tfidf_correct = frame["tfidf_pred"].to_numpy() == truth

    both_correct = int(np.sum(arabert_correct & tfidf_correct))
    arabert_only = int(np.sum(arabert_correct & ~tfidf_correct))
    tfidf_only = int(np.sum(~arabert_correct & tfidf_correct))
    neither_correct = int(np.sum(~arabert_correct & ~tfidf_correct))

    discordant = arabert_only + tfidf_only
    if discordant == 0:
        p_value = 1.0
    else:
        probability_observed = math.comb(discordant, arabert_only) / (2 ** discordant)
        tail_probability = 0.0
        for successes in range(discordant + 1):
            probability = math.comb(discordant, successes) / (2 ** discordant)
            if probability <= probability_observed + 1e-15:
                tail_probability += probability
        p_value = min(1.0, tail_probability)

    return {
        "table": {
            "arabert_correct_tfidf_correct": both_correct,
            "arabert_correct_tfidf_incorrect": arabert_only,
            "arabert_incorrect_tfidf_correct": tfidf_only,
            "arabert_incorrect_tfidf_incorrect": neither_correct,
        },
        "discordant_total": discordant,
        "p_value_two_sided": float(p_value),
        "method": "exact binomial McNemar",
    }


def format_interval(interval: dict[str, float]) -> str:
    return f"[{interval['lower']:.6f}, {interval['upper']:.6f}]"


def write_markdown(path: Path, result: dict[str, object]) -> None:
    bootstrap = result["bootstrap"]
    mcnemar = result["mcnemar"]
    table = mcnemar["table"]
    lines = [
        "# Paired AJGT uncertainty summary",
        "",
        "## Bootstrap 95% confidence intervals",
        "",
        "| Model / difference | Metric | Observed | 95% CI |",
        "|---|---|---:|---:|",
    ]
    for model_name in ("arabert", "tfidf"):
        for metric_name in ("macro_f1", "accuracy"):
            item = bootstrap[model_name][metric_name]
            lines.append(
                f"| {model_name} | {metric_name} | {item['observed']:.6f} | "
                f"{format_interval(item['confidence_interval_95'])} |"
            )
    for metric_name in ("macro_f1", "accuracy"):
        item = bootstrap["paired_difference_arabert_minus_tfidf"][metric_name]
        lines.append(
            f"| AraBERT minus TF-IDF | {metric_name} | {item['observed']:.6f} | "
            f"{format_interval(item['confidence_interval_95'])} |"
        )
    lines.extend(
        [
            "",
            "## Exact McNemar test",
            "",
            "|  | AraBERT correct | AraBERT incorrect |",
            "|---|---:|---:|",
            f"| TF-IDF correct | {table['arabert_correct_tfidf_correct']} | "
            f"{table['arabert_incorrect_tfidf_correct']} |",
            f"| TF-IDF incorrect | {table['arabert_correct_tfidf_incorrect']} | "
            f"{table['arabert_incorrect_tfidf_incorrect']} |",
            "",
            f"Two-sided exact p-value: `{mcnemar['p_value_two_sided']:.12g}`.",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    if args.resamples <= 0:
        raise ValueError("--resamples must be positive.")
    frame = load_predictions(args.predictions)
    labels = sorted(set(frame["true_label"].dropna()).union(
        set(frame["arabert_pred"].dropna()).union(set(frame["tfidf_pred"].dropna()))
    ))
    bootstrap = bootstrap_metrics(frame, labels, args.resamples, args.seed)
    mcnemar = exact_mcnemar(frame)
    result = {
        "input": str(args.predictions),
        "n_examples": len(frame),
        "labels": labels,
        "bootstrap": {
            "resamples": args.resamples,
            "seed": args.seed,
            "method": "paired percentile bootstrap over test-example indices",
            **bootstrap,
        },
        "mcnemar": mcnemar,
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    write_markdown(args.output_md, result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
