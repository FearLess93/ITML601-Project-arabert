#!/usr/bin/env python3
"""Compare AraBERT and TF-IDF + logistic regression on AJGT.

The script expects AJGT.xlsx as a local input and does not download or commit
the dataset. Install the project-compatible dependencies before running it.
"""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import platform
import subprocess
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import sklearn
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from preprocess import ArabertPreprocessor
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
    set_seed,
)
import transformers

DEFAULT_MODEL = "aubmindlab/bert-base-arabertv02-twitter"
DATASET_REPOSITORY = (
    "https://github.com/komari6/Arabic-twitter-corpus-AJGT/"
    "tree/19f8d21a400ee23d519ee71c59e556687e72f927"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-path", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model-name", default=DEFAULT_MODEL)
    parser.add_argument("--seed", type=int, default=25)
    parser.add_argument("--epochs", type=float, default=2)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=2)
    parser.add_argument("--validation-fraction", type=float, default=0.1)
    parser.add_argument("--test-fraction", type=float, default=0.1)
    parser.add_argument("--max-error-examples", type=int, default=5)
    parser.add_argument(
        "--save-predictions",
        action="store_true",
        help="Write row_id/true_label/arabert_pred/tfidf_pred with no text.",
    )
    parser.add_argument(
        "--tune-tfidf",
        action="store_true",
        help="Tune TF-IDF logistic-regression C on validation macro-F1 only.",
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=None,
        help="Repeat the experiment for these model-training seeds.",
    )
    parser.add_argument(
        "--vary-split",
        action="store_true",
        help="Use each model seed as the split seed when repeating runs.",
    )
    parser.add_argument(
        "--export-errors-full",
        action="store_true",
        help=(
            "Export every test misclassification once: a text-free public CSV "
            "and a separate private text CSV that must not be committed."
        ),
    )
    return parser.parse_args()


def load_ajgt(path: Path) -> tuple[pd.DataFrame, dict[str, int]]:
    frame = pd.read_excel(path)
    required = {"Feed", "Sentiment"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"{path} is missing required columns: {sorted(missing)}")

    original_rows = len(frame)
    frame = frame.loc[:, ["Feed", "Sentiment"]].rename(
        columns={"Feed": "text", "Sentiment": "label"}
    )
    frame = frame.dropna(subset=["text", "label"]).copy()
    frame["text"] = frame["text"].astype(str).str.strip()
    frame["label"] = frame["label"].astype(str).str.strip().str.title()
    frame = frame.loc[frame["text"].ne("") & frame["label"].ne("")].copy()
    frame["source_row"] = frame.index.astype(int)
    frame = frame.reset_index(drop=True)

    labels = set(frame["label"].unique())
    if labels != {"Negative", "Positive"}:
        raise ValueError(
            "Expected AJGT labels {'Negative', 'Positive'}, "
            f"found {sorted(labels)}"
        )
    counts = {
        "source_rows": original_rows,
        "usable_rows": len(frame),
        "dropped_missing_or_blank_rows": original_rows - len(frame),
        "exact_duplicate_text_rows": int(frame["text"].duplicated().sum()),
    }
    return frame, counts


def make_splits(
    frame: pd.DataFrame,
    seed: int,
    validation_fraction: float,
    test_fraction: float,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if validation_fraction <= 0 or test_fraction <= 0:
        raise ValueError("Validation and test fractions must both be positive.")
    if validation_fraction + test_fraction >= 1:
        raise ValueError("Validation and test fractions must sum to less than 1.")

    train_validation, test = train_test_split(
        frame,
        test_size=test_fraction,
        random_state=seed,
        stratify=frame["label"],
    )
    relative_validation_fraction = validation_fraction / (1 - test_fraction)
    train, validation = train_test_split(
        train_validation,
        test_size=relative_validation_fraction,
        random_state=seed,
        stratify=train_validation["label"],
    )
    return tuple(
        split.reset_index(drop=True) for split in (train, validation, test)
    )


def make_preprocessor(model_name: str) -> ArabertPreprocessor:
    return ArabertPreprocessor(
        model_name=model_name,
        remove_html_markup=True,
        replace_urls_emails_mentions=True,
        strip_tashkeel=True,
        strip_tatweel=True,
        insert_white_spaces=True,
        remove_non_digit_repetition=True,
        keep_emojis=True,
        replace_slash_with_dash=True,
        map_hindi_numbers_to_arabic=True,
        apply_farasa_segmentation=False,
    )


def preprocess_splits(
    splits: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame],
    preprocessor: ArabertPreprocessor,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    processed_splits = []
    for split in splits:
        result = split.copy()
        result["processed_text"] = result["text"].map(preprocessor.preprocess)
        if result["processed_text"].str.strip().eq("").any():
            raise ValueError("Preprocessing produced an empty tweet.")
        processed_splits.append(result)
    return tuple(processed_splits)


def measure_split_overlap(
    splits: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame], column: str
) -> dict[str, int]:
    train, validation, test = splits
    values = {
        "train": set(train[column]),
        "validation": set(validation[column]),
        "test": set(test[column]),
    }
    return {
        "train_validation": len(values["train"] & values["validation"]),
        "train_test": len(values["train"] & values["test"]),
        "validation_test": len(values["validation"] & values["test"]),
    }


def score_predictions(
    expected: list[str], predicted: list[str], labels: list[str]
) -> dict[str, Any]:
    return {
        "macro_f1": float(
            f1_score(expected, predicted, labels=labels, average="macro", zero_division=0)
        ),
        "accuracy": float(accuracy_score(expected, predicted)),
        "per_class": classification_report(
            expected,
            predicted,
            labels=labels,
            target_names=labels,
            output_dict=True,
            zero_division=0,
        ),
        "confusion_matrix": confusion_matrix(
            expected, predicted, labels=labels
        ).tolist(),
    }


def write_confusion_matrix(
    output_path: Path, matrix: list[list[int]], labels: list[str]
) -> None:
    with output_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["true_label/predicted_label", *labels])
        for label, row in zip(labels, matrix):
            writer.writerow([label, *row])


def collect_error_examples(
    model_name: str,
    split: pd.DataFrame,
    expected: list[str],
    predicted: list[str],
    limit: int,
) -> list[dict[str, Any]]:
    errors = []
    for row_index, (truth, guess) in enumerate(zip(expected, predicted)):
        if truth != guess and len(errors) < limit:
            row = split.iloc[row_index]
            errors.append(
                {
                    "model": model_name,
                    "source_row": int(row["source_row"]),
                    "true_label": truth,
                    "predicted_label": guess,
                    "processed_text": str(row["processed_text"])[:500],
                }
            )
    return errors


def collect_full_error_examples(
    split: pd.DataFrame,
    arabert_predictions: list[str],
    tfidf_predictions: list[str],
) -> list[dict[str, Any]]:
    rows = []
    for row_index, row in split.reset_index(drop=True).iterrows():
        arabert_pred = arabert_predictions[row_index]
        tfidf_pred = tfidf_predictions[row_index]
        if row["label"] == arabert_pred and row["label"] == tfidf_pred:
            continue
        rows.append(
            {
                "row_id": int(row["source_row"]),
                "text": str(row["text"]),
                "true_label": str(row["label"]),
                "arabert_pred": arabert_pred,
                "tfidf_pred": tfidf_pred,
                "category": "",
            }
        )
    return rows


class TweetDataset(torch.utils.data.Dataset):
    def __init__(
        self,
        texts: list[str],
        labels: list[str],
        tokenizer: Any,
        label_to_id: dict[str, int],
        max_length: int,
    ) -> None:
        self.encodings = tokenizer(
            texts,
            truncation=True,
            max_length=max_length,
            padding=False,
        )
        self.label_ids = [label_to_id[label] for label in labels]

    def __len__(self) -> int:
        return len(self.label_ids)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        item = {
            key: torch.tensor(values[index], dtype=torch.long)
            for key, values in self.encodings.items()
        }
        item["labels"] = torch.tensor(self.label_ids[index], dtype=torch.long)
        return item


def run_tfidf(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    test: pd.DataFrame,
    labels: list[str],
    seed: int,
    max_error_examples: int,
    tune: bool = False,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[str]]:
    selected_c = 1.0
    tuning_grid: list[dict[str, Any]] = []
    if tune:
        for c_value in (0.1, 0.3, 1.0, 3.0, 10.0, 30.0):
            candidate_vectorizer = TfidfVectorizer(
                ngram_range=(1, 2),
                max_features=50000,
                sublinear_tf=True,
            )
            train_features = candidate_vectorizer.fit_transform(train["processed_text"])
            validation_features = candidate_vectorizer.transform(
                validation["processed_text"]
            )
            candidate = LogisticRegression(
                C=c_value,
                max_iter=2000,
                random_state=seed,
            )
            candidate.fit(train_features, train["label"])
            validation_predictions = candidate.predict(validation_features).tolist()
            validation_score = score_predictions(
                validation["label"].tolist(),
                validation_predictions,
                labels,
            )
            tuning_grid.append(
                {
                    "C": c_value,
                    "ngram_range": [1, 2],
                    "validation_macro_f1": validation_score["macro_f1"],
                    "validation_accuracy": validation_score["accuracy"],
                }
            )
        selected_c = max(tuning_grid, key=lambda row: row["validation_macro_f1"])["C"]

    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        max_features=50000,
        sublinear_tf=True,
    )
    train_features = vectorizer.fit_transform(train["processed_text"])
    validation_features = vectorizer.transform(validation["processed_text"])
    test_features = vectorizer.transform(test["processed_text"])

    classifier = LogisticRegression(C=selected_c, max_iter=2000, random_state=seed)
    classifier.fit(train_features, train["label"])

    validation_predictions = classifier.predict(validation_features).tolist()
    test_predictions = classifier.predict(test_features).tolist()
    result = {
        "configuration": {
            "vectorizer": "TfidfVectorizer(ngram_range=(1, 2), max_features=50000, sublinear_tf=True)",
            "classifier": f"LogisticRegression(C={selected_c}, max_iter=2000)",
            "tfidf_tuning": {
                "enabled": tune,
                "selection_metric": "validation_macro_f1",
                "test_used_for_selection": False,
                "chosen_C": selected_c,
                "validation_grid": tuning_grid,
            },
        },
        "validation": score_predictions(
            validation["label"].tolist(), validation_predictions, labels
        ),
        "test": score_predictions(test["label"].tolist(), test_predictions, labels),
    }
    errors = collect_error_examples(
        "tfidf_logistic_regression",
        test,
        test["label"].tolist(),
        test_predictions,
        limit=max_error_examples,
    )
    return result, errors, test_predictions


def run_arabert(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    test: pd.DataFrame,
    labels: list[str],
    args: argparse.Namespace,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[str]]:
    label_to_id = {label: index for index, label in enumerate(labels)}
    id_to_label = {index: label for label, index in label_to_id.items()}
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name,
        num_labels=len(labels),
        label2id=label_to_id,
        id2label=id_to_label,
    )

    train_dataset = TweetDataset(
        train["processed_text"].tolist(),
        train["label"].tolist(),
        tokenizer,
        label_to_id,
        args.max_length,
    )
    validation_dataset = TweetDataset(
        validation["processed_text"].tolist(),
        validation["label"].tolist(),
        tokenizer,
        label_to_id,
        args.max_length,
    )
    test_dataset = TweetDataset(
        test["processed_text"].tolist(),
        test["label"].tolist(),
        tokenizer,
        label_to_id,
        args.max_length,
    )

    def compute_metrics(evaluation: Any) -> dict[str, float]:
        logits = evaluation.predictions
        if isinstance(logits, tuple):
            logits = logits[0]
        predicted_ids = np.argmax(logits, axis=-1)
        expected_ids = evaluation.label_ids
        return {
            "macro_f1": float(
                f1_score(
                    expected_ids,
                    predicted_ids,
                    labels=list(range(len(labels))),
                    average="macro",
                    zero_division=0,
                )
            ),
            "accuracy": float(accuracy_score(expected_ids, predicted_ids)),
        }

    training_args = TrainingArguments(
        output_dir=str(args.output_dir / "arabert_checkpoints"),
        learning_rate=args.learning_rate,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        num_train_epochs=args.epochs,
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="eval_macro_f1",
        greater_is_better=True,
        save_total_limit=1,
        seed=args.seed,
        data_seed=args.seed,
        report_to="none",
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=validation_dataset,
        data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
        compute_metrics=compute_metrics,
    )
    train_output = trainer.train()

    validation_output = trainer.predict(validation_dataset)
    validation_predictions = [
        id_to_label[int(index)]
        for index in np.argmax(validation_output.predictions, axis=-1)
    ]
    test_output = trainer.predict(test_dataset)
    test_predictions = [
        id_to_label[int(index)] for index in np.argmax(test_output.predictions, axis=-1)
    ]
    validation_history = [
        row for row in trainer.state.log_history if "eval_macro_f1" in row
    ]
    best_validation_row = max(
        validation_history, key=lambda row: row["eval_macro_f1"]
    )
    if getattr(trainer, "optimizer", None) is not None:
        optimizer_name = type(trainer.optimizer).__name__
    else:
        optimizer_name = getattr(training_args, "optim", None)
    if getattr(trainer, "lr_scheduler", None) is not None:
        scheduler_name = type(trainer.lr_scheduler).__name__
    else:
        scheduler_name = getattr(training_args, "lr_scheduler_type", None)
    result = {
        "configuration": {
            "model": args.model_name,
            "model_revision": getattr(
                getattr(model, "config", None), "_commit_hash", None
            ),
            "max_length": args.max_length,
            "learning_rate": args.learning_rate,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "gradient_accumulation_steps": args.gradient_accumulation_steps,
            "best_checkpoint": trainer.state.best_model_checkpoint,
            "best_validation_macro_f1": trainer.state.best_metric,
            "best_epoch": best_validation_row.get("epoch"),
            "optimizer": None if optimizer_name is None else str(optimizer_name),
            "learning_rate_scheduler": (
                None if scheduler_name is None else str(scheduler_name)
            ),
            "training_arguments": effective_training_arguments(training_args),
            "checkpoint_selection": "validation macro-F1; test evaluated afterward",
        },
        "validation": score_predictions(
            validation["label"].tolist(), validation_predictions, labels
        ),
        "test": score_predictions(test["label"].tolist(), test_predictions, labels),
        "training": {
            "global_step": trainer.state.global_step,
            **train_output.metrics,
        },
    }
    errors = collect_error_examples(
        "arabert",
        test,
        test["label"].tolist(),
        test_predictions,
        limit=args.max_error_examples,
    )
    return result, errors, test_predictions


PREDICTION_FIELDS = ["row_id", "true_label", "arabert_pred", "tfidf_pred"]
PUBLIC_ERROR_FIELDS = [
    "row_id",
    "true_label",
    "arabert_pred",
    "tfidf_pred",
    "error_category",
]
PRIVATE_TEXT_FIELDS = ["row_id", "text"]
DATASET_PINNED_REVISION = "19f8d21a400ee23d519ee71c59e556687e72f927"
TRAINING_ARGUMENT_KEYS = (
    "learning_rate",
    "per_device_train_batch_size",
    "per_device_eval_batch_size",
    "gradient_accumulation_steps",
    "num_train_epochs",
    "eval_strategy",
    "save_strategy",
    "logging_strategy",
    "load_best_model_at_end",
    "metric_for_best_model",
    "greater_is_better",
    "seed",
    "data_seed",
    "fp16",
    "bf16",
    "warmup_steps",
    "weight_decay",
    "lr_scheduler_type",
    "optim",
    "output_dir",
    "report_to",
)


def write_prediction_csv(
    path: Path,
    test: pd.DataFrame,
    arabert_predictions: list[str],
    tfidf_predictions: list[str],
) -> None:
    """Write paired predictions with no raw or processed text columns."""
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=PREDICTION_FIELDS)
        writer.writeheader()
        for row_index, (truth, arabert_pred, tfidf_pred) in enumerate(
            zip(test["label"].tolist(), arabert_predictions, tfidf_predictions)
        ):
            writer.writerow(
                {
                    "row_id": int(test.iloc[row_index]["source_row"]),
                    "true_label": truth,
                    "arabert_pred": arabert_pred,
                    "tfidf_pred": tfidf_pred,
                }
            )


def iter_misclassified_rows(
    split: pd.DataFrame,
    arabert_predictions: list[str],
    tfidf_predictions: list[str],
):
    """Yield each row missed by at least one model, once, in split order."""
    seen: set[int] = set()
    for row_index, row in split.reset_index(drop=True).iterrows():
        truth = str(row["label"])
        arabert_pred = arabert_predictions[row_index]
        tfidf_pred = tfidf_predictions[row_index]
        if truth == arabert_pred and truth == tfidf_pred:
            continue
        row_id = int(row["source_row"])
        if row_id in seen:
            continue
        seen.add(row_id)
        if arabert_pred != truth and tfidf_pred != truth:
            error_category = "both_wrong"
        elif arabert_pred != truth:
            error_category = "arabert_only_wrong"
        else:
            error_category = "tfidf_only_wrong"
        yield {
            "row_id": row_id,
            "text": str(row["text"]),
            "true_label": truth,
            "arabert_pred": arabert_pred,
            "tfidf_pred": tfidf_pred,
            "error_category": error_category,
        }


def write_error_exports(
    output_dir: Path,
    split: pd.DataFrame,
    arabert_predictions: list[str],
    tfidf_predictions: list[str],
) -> tuple[Path, Path]:
    """Write a text-free annotation file and a gitignored private text file."""
    public_path = output_dir / "error_annotation_public.csv"
    private_path = output_dir / "error_text_private.csv"
    rows = list(iter_misclassified_rows(split, arabert_predictions, tfidf_predictions))
    with public_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=PUBLIC_ERROR_FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row[key] for key in PUBLIC_ERROR_FIELDS})
    with private_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=PRIVATE_TEXT_FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row[key] for key in PRIVATE_TEXT_FIELDS})
    return public_path, private_path


def aggregate_seed_runs(per_seed_runs: list[dict[str, Any]]) -> dict[str, Any]:
    """Mean and sample standard deviation across completed seeds."""
    aggregate: dict[str, Any] = {}
    for model_name in ("tfidf_logistic_regression", "arabert"):
        macro_f1 = [
            run["models"][model_name]["test"]["macro_f1"] for run in per_seed_runs
        ]
        accuracy = [
            run["models"][model_name]["test"]["accuracy"] for run in per_seed_runs
        ]
        aggregate[model_name] = {
            "macro_f1": {
                "mean": float(np.mean(macro_f1)),
                "std": float(np.std(macro_f1, ddof=1)),
                "std_definition": (
                    "sample standard deviation (n-1) across completed seeds"
                ),
                "per_seed": macro_f1,
            },
            "accuracy": {
                "mean": float(np.mean(accuracy)),
                "std": float(np.std(accuracy, ddof=1)),
                "std_definition": (
                    "sample standard deviation (n-1) across completed seeds"
                ),
                "per_seed": accuracy,
            },
        }
    return aggregate


def distribution_version(name: str) -> str | None:
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_provenance(root: Path) -> dict[str, Any]:
    def capture(*args: str) -> str | None:
        completed = subprocess.run(
            ["git", "-C", str(root), *args],
            check=False,
            capture_output=True,
            text=True,
        )
        if completed.returncode != 0:
            return None
        return completed.stdout.strip()

    porcelain = capture("status", "--porcelain")
    return {
        "commit": capture("rev-parse", "HEAD"),
        "dirty": None if porcelain is None else bool(porcelain),
    }


def hardware_provenance() -> dict[str, str | None]:
    if torch.cuda.is_available():
        return {
            "accelerator": "cuda",
            "hardware_model": torch.cuda.get_device_name(0),
        }
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return {
            "accelerator": "mps",
            "hardware_model": platform.processor() or platform.machine(),
        }
    cpu_model = None
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        for line in cpuinfo.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.lower().startswith("model name"):
                cpu_model = line.split(":", 1)[1].strip()
                break
    return {
        "accelerator": "cpu",
        "hardware_model": cpu_model or platform.processor() or platform.machine(),
    }


def effective_training_arguments(training_args: Any) -> dict[str, Any]:
    recorded = {}
    for key in TRAINING_ARGUMENT_KEYS:
        if hasattr(training_args, key):
            recorded[key] = getattr(training_args, key)
    return recorded


def build_provenance(
    args: argparse.Namespace,
    model_revision: str | None,
    training_arguments: dict[str, Any] | None,
    optimizer: str | None,
    scheduler: str | None,
    split_seed: int,
    training_seed: int,
) -> dict[str, Any]:
    """Provenance for a new run. Missing historical facts stay explicit nulls."""
    hardware = hardware_provenance()
    return {
        "dataset": {
            "name": "AJGT",
            "source_repository": DATASET_REPOSITORY,
            "pinned_revision": DATASET_PINNED_REVISION,
            "local_sha256": file_sha256(args.data_path),
            "checksum_verified_against_pinned_source": False,
        },
        "model": {
            "name": args.model_name,
            "resolved_revision": model_revision,
        },
        "runtime": {
            "python": sys.version,
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "accelerate": distribution_version("accelerate"),
            "numpy": np.__version__,
            "scikit_learn": sklearn.__version__,
            "pandas": pd.__version__,
            **hardware,
        },
        "git": git_provenance(PROJECT_ROOT),
        "executed_command": list(sys.argv),
        "effective_training_arguments": training_arguments,
        "optimizer": optimizer,
        "learning_rate_scheduler": scheduler,
        "split_seed": split_seed,
        "training_seed": training_seed,
        "pending_until_evidence_exists": [
            "Verification of the local AJGT workbook against the pinned source revision",
            "Original AraBERT checkpoint revision for archived runs",
            "Original runtime metadata for archived runs",
            "Instructor approval of AJGT archived in this repository",
        ],
    }


def main() -> None:
    args = parse_args()
    if args.epochs <= 0 or args.max_length <= 0 or args.batch_size <= 0:
        raise ValueError("Epochs, max length, and batch size must be positive.")
    if args.gradient_accumulation_steps <= 0:
        raise ValueError("Gradient accumulation steps must be positive.")
    if args.max_error_examples < 0:
        raise ValueError("Maximum error examples cannot be negative.")
    if not args.data_path.is_file():
        raise FileNotFoundError(f"AJGT file not found: {args.data_path}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    frame, input_counts = load_ajgt(args.data_path)
    labels = sorted(frame["label"].unique())
    model_seeds = args.seeds if args.seeds is not None else [args.seed]
    per_seed_runs = []

    for model_seed in model_seeds:
        split_seed = model_seed if args.vary_split else args.seed
        set_seed(model_seed)
        train, validation, test = make_splits(
            frame,
            split_seed,
            args.validation_fraction,
            args.test_fraction,
        )
        preprocessor = make_preprocessor(args.model_name)
        train, validation, test = preprocess_splits(
            (train, validation, test), preprocessor
        )

        tfidf_result, tfidf_errors, tfidf_predictions = run_tfidf(
            train,
            validation,
            test,
            labels,
            model_seed,
            args.max_error_examples,
            tune=args.tune_tfidf,
        )
        seed_output_dir = args.output_dir
        if len(model_seeds) > 1:
            seed_output_dir = args.output_dir / f"seed-{model_seed}"
            seed_output_dir.mkdir(parents=True, exist_ok=True)
        seed_args = copy.copy(args)
        seed_args.seed = model_seed
        seed_args.output_dir = seed_output_dir
        arabert_result, arabert_errors, arabert_predictions = run_arabert(
            train, validation, test, labels, seed_args
        )

        for name, result in (
            ("tfidf_logistic_regression", tfidf_result),
            ("arabert", arabert_result),
        ):
            write_confusion_matrix(
                seed_output_dir / f"{name}_confusion_matrix.csv",
                result["test"]["confusion_matrix"],
                labels,
            )

        error_rows = tfidf_errors + arabert_errors
        with (seed_output_dir / "test_error_examples.csv").open(
            "w", newline="", encoding="utf-8"
        ) as file:
            fields = ["model", "source_row", "true_label", "predicted_label", "processed_text"]
            writer = csv.DictWriter(file, fieldnames=fields)
            writer.writeheader()
            writer.writerows(error_rows)

        if args.save_predictions:
            prediction_path = seed_output_dir / "test_predictions.csv"
            write_prediction_csv(
                prediction_path,
                test,
                arabert_predictions,
                tfidf_predictions,
            )
            print(f"Saved prediction pairs without text to {prediction_path}")

        if args.export_errors_full:
            public_path, private_path = write_error_exports(
                seed_output_dir,
                test,
                arabert_predictions,
                tfidf_predictions,
            )
            print(
                "WARNING: "
                f"{private_path.name} contains tweet text and must NOT be committed. "
                f"The text-free annotation file is {public_path.name}."
            )

        split_sizes = {
            "train": len(train),
            "validation": len(validation),
            "test": len(test),
        }
        run_result = {
            "model_seed": model_seed,
            "split_seed": split_seed,
            "split": {
                "method": "stratified train/validation/test",
                "fractions": {
                    "train": 1 - args.validation_fraction - args.test_fraction,
                    "validation": args.validation_fraction,
                    "test": args.test_fraction,
                },
                "seed": split_seed,
                "sizes": split_sizes,
                "class_counts": {
                    name: {
                        str(label): int(count)
                        for label, count in split["label"].value_counts().items()
                    }
                    for name, split in (
                        ("train", train),
                        ("validation", validation),
                        ("test", test),
                    )
                },
                "exact_text_overlap": {
                    "raw_text": measure_split_overlap(
                        (train, validation, test), "text"
                    ),
                    "preprocessed_text": measure_split_overlap(
                        (train, validation, test), "processed_text"
                    ),
                },
            },
            "models": {
                "tfidf_logistic_regression": tfidf_result,
                "arabert": arabert_result,
            },
        }
        per_seed_runs.append(run_result)

    aggregate = aggregate_seed_runs(per_seed_runs) if len(per_seed_runs) > 1 else None
    first_arabert = per_seed_runs[0]["models"]["arabert"]["configuration"]
    provenance = build_provenance(
        args,
        model_revision=first_arabert.get("model_revision"),
        training_arguments=first_arabert.get("training_arguments"),
        optimizer=first_arabert.get("optimizer"),
        scheduler=first_arabert.get("learning_rate_scheduler"),
        split_seed=per_seed_runs[0]["split_seed"],
        training_seed=per_seed_runs[0]["model_seed"],
    )

    results = {
        "dataset": {
            "name": "AJGT",
            "repository": DATASET_REPOSITORY,
            "license": "Academic Free License (AFL) 3.0 (dataset repository declaration)",
            **input_counts,
            "labels": labels,
            "class_counts": {
                str(label): int(count)
                for label, count in frame["label"].value_counts().items()
            },
        },
        "preprocessing": {
            "model": args.model_name,
            "remove_html_markup": True,
            "replace_urls_emails_mentions": True,
            "strip_tashkeel": True,
            "strip_tatweel": True,
            "insert_white_spaces": True,
            "remove_non_digit_repetition": True,
            "keep_emojis": True,
            "replace_slash_with_dash": True,
            "map_hindi_numbers_to_arabic": True,
            "apply_farasa_segmentation": False,
            "same_preprocessed_text_used_for_both_models": True,
        },
        "runtime": {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "scikit_learn": sklearn.__version__,
            "pandas": pd.__version__,
            "cuda_available": torch.cuda.is_available(),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        },
        "experiment": {
            "model_seeds": model_seeds,
            "vary_split": args.vary_split,
            "fixed_split_seed": args.seed if not args.vary_split else None,
            "tune_tfidf": args.tune_tfidf,
            "save_predictions": args.save_predictions,
            "export_errors_full": args.export_errors_full,
        },
        "models": per_seed_runs[0]["models"],
        "runs": per_seed_runs,
        "aggregate": aggregate,
        "provenance": provenance,
    }
    with (args.output_dir / "results.json").open("w", encoding="utf-8") as file:
        json.dump(results, file, ensure_ascii=False, indent=2, default=str)
    print(json.dumps(results["models"], ensure_ascii=False, indent=2, default=str))
    print(f"Saved metrics and error-analysis files to {args.output_dir}")


if __name__ == "__main__":
    main()
