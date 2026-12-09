"""Validate inputs and make an educational prediction with the saved pipeline."""

import argparse
import json
import math
import sys
from pathlib import Path

import joblib
import numpy as np


ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "model.joblib"
METADATA_PATH = ROOT / "model_metadata.json"


class InputValidationError(ValueError):
    """Raised when inference input is not exactly 30 finite numeric values."""


def validate_values(values):
    if not isinstance(values, (list, tuple, np.ndarray)):
        raise InputValidationError("Input must be a list of exactly 30 numeric values.")
    if len(values) != 30:
        raise InputValidationError(f"Expected exactly 30 values; received {len(values)}.")

    clean_values = []
    for index, value in enumerate(values, start=1):
        if value is None or (isinstance(value, str) and not value.strip()):
            raise InputValidationError(f"Value {index} is missing or empty.")
        if isinstance(value, (bool, np.bool_)):
            raise InputValidationError(f"Value {index} must be numeric, not a boolean.")
        try:
            number = float(value)
        except (TypeError, ValueError):
            raise InputValidationError(f"Value {index} is not numeric: {value!r}.") from None
        if not math.isfinite(number):
            raise InputValidationError(f"Value {index} must be finite; received {value!r}.")
        clean_values.append(number)
    return clean_values


def predict(values):
    """Return predicted label/name and both class probabilities."""
    clean_values = validate_values(values)
    if not MODEL_PATH.exists() or not METADATA_PATH.exists():
        raise FileNotFoundError("Model files are missing. Run `python train.py` first.")
    model = joblib.load(MODEL_PATH)
    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    if len(metadata["feature_names"]) != 30:
        raise RuntimeError("Saved model metadata does not contain 30 feature names.")

    # Training uses fixed-order numeric arrays; metadata documents that order.
    sample = np.asarray([clean_values], dtype=float)
    predicted_label = int(model.predict(sample)[0])
    probabilities = model.predict_proba(sample)[0]
    classes = list(model.classes_)
    return {
        "predicted_class": predicted_label,
        "predicted_name": metadata["class_mapping"][str(predicted_label)],
        "probabilities": {
            metadata["class_mapping"][str(int(label))]: float(probabilities[index])
            for index, label in enumerate(classes)
        },
    }


def read_file(path):
    try:
        content = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise InputValidationError(f"Could not read JSON input file: {error}") from None
    if isinstance(content, dict):
        if "values" not in content:
            raise InputValidationError("JSON object must contain a 'values' list.")
        return content["values"]
    return content


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--values", help="Exactly 30 comma-separated numeric values.")
    group.add_argument("--file", help="JSON file containing a 30-value list or a 'values' list.")
    parser.add_argument("--show-features", action="store_true", help="Print required feature order.")
    args = parser.parse_args()

    if args.show_features:
        try:
            metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            print(f"Error: cannot load feature metadata: {error}", file=sys.stderr)
            return 1
        for position, name in enumerate(metadata["feature_names"], start=1):
            print(f"{position:2}. {name}")
        if args.values is None and args.file is None:
            return 0

    if args.values is None and args.file is None:
        parser.error("provide --values or --file (or use --show-features alone)")
    try:
        values = args.values.split(",") if args.values is not None else read_file(args.file)
        result = predict(values)
    except (InputValidationError, FileNotFoundError, RuntimeError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 2

    print(f"Prediction: {result['predicted_name']} (class {result['predicted_class']})")
    print(f"P(malignant): {result['probabilities']['malignant']:.6f}")
    print(f"P(benign):    {result['probabilities']['benign']:.6f}")
    print("Educational tool only; this is not a clinical diagnosis.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
