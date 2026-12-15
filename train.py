"""Train a 62-class KNN classifier on EMNIST and evaluate held-out characters."""

import argparse
import json
import struct
from zipfile import BadZipFile

import joblib
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, classification_report
from sklearn.neighbors import KNeighborsClassifier

from dataset import CLASSES, read_split
from predict import MODEL, ROOT
from processing import features


def positive_int(argument):
    value = int(argument)
    if value < 1:
        raise argparse.ArgumentTypeError("Enter an integer of at least 1.")
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-per-class", type=positive_int, default=500)
    parser.add_argument("--test-per-class", type=positive_int, default=100)
    args = parser.parse_args()
    try:
        train_images, train_labels = read_split(ROOT / "data", "train", args.train_per_class, 42)
        test_images, test_labels = read_split(ROOT / "data", "test", args.test_per_class, 43)
    except (OSError, EOFError, ValueError, KeyError, struct.error, BadZipFile) as error:
        parser.exit(1, f"Could not read EMNIST ByClass. {error}\nSee README.md for manual setup.\n")

    print("Extracting features and training KNN...", flush=True)
    classifier = KNeighborsClassifier(n_neighbors=5, weights="distance")
    classifier.fit(np.stack([features(image) for image in train_images]), train_labels)
    predictions = classifier.predict(np.stack([features(image) for image in test_images]))
    accuracy = accuracy_score(test_labels, predictions)

    output = ROOT / "results"
    output.mkdir(exist_ok=True)
    labels = list(CLASSES)
    metrics = {
        "dataset": "EMNIST ByClass",
        "training_images": len(train_labels),
        "test_images": len(test_labels),
        "accuracy": accuracy,
        "classification_report": classification_report(
            test_labels, predictions, labels=labels, output_dict=True, zero_division=0
        ),
    }
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    figure = Figure(figsize=(14, 12), layout="constrained")
    FigureCanvasAgg(figure)
    axes = figure.subplots()
    ConfusionMatrixDisplay.from_predictions(
        test_labels, predictions, labels=labels, ax=axes,
        include_values=False, cmap="Blues", colorbar=True
    )
    axes.set_title("EMNIST ByClass confusion matrix")
    figure.savefig(output / "confusion_matrix.png", dpi=150)

    MODEL.parent.mkdir(exist_ok=True)
    temporary_model = MODEL.with_suffix(".tmp")
    joblib.dump({"classifier": classifier, "dataset": "EMNIST ByClass"}, temporary_model)
    temporary_model.replace(MODEL)
    print(f"EMNIST test accuracy: {accuracy:.2%} ({len(test_labels)} images)")
    print(f"Model saved to {MODEL}")
    print(f"Evaluation saved to {output}")


if __name__ == "__main__":
    main()
