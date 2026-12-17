"""Accept a new model only if it scores well enough and beats the current model."""

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

import joblib
import pandas as pd

from complaint_router.train import evaluate


def log_to_azure(current: float, new: float) -> None:
    """Log both scores to Azure ML, which sets this variable inside its jobs."""
    if not os.environ.get("MLFLOW_TRACKING_URI"):
        return
    import mlflow

    mlflow.log_metrics(
        {"current_macro_f1": current, "new_macro_f1": new, "accepted": float(new > current)}
    )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--candidate", type=Path, required=True, help="folder written by train")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--min-macro-f1", type=float, default=0.70)
    p.add_argument("--current", type=Path, help="folder with the model that is now in use")
    p.add_argument("--data", type=Path, help="prepared data, needed to score the current model")
    args = p.parse_args()

    metrics = json.loads((args.candidate / "metrics.json").read_text(encoding="utf-8"))
    score = metrics["macro_f1"]
    if score < args.min_macro_f1:
        sys.exit(f"Rejected: macro F1 {score:.3f} is below {args.min_macro_f1:.3f}")

    comparison = None
    if args.current:
        if not args.data:
            p.error("--current also needs --data")
        # Old scores came from another test set, so score the current model again on this one
        current = joblib.load(next(args.current.rglob("model.joblib")))
        test = pd.read_parquet(args.data / "test.parquet")
        old, _ = evaluate(current, test, metrics["auto_routing"]["threshold"])
        comparison = {"current_model": old, "new_model": metrics}
        print(f"Same {len(test)} complaints: current {old['macro_f1']:.4f}, new {score:.4f}")
        log_to_azure(old["macro_f1"], score)
        if score <= old["macro_f1"]:
            sys.exit("Rejected: the new model does not beat the current model")

    shutil.copytree(args.candidate, args.out, dirs_exist_ok=True)
    if comparison:
        text = json.dumps(comparison, indent=2)
        (args.out / "comparison.json").write_text(text, encoding="utf-8")
    print(f"Accepted: macro F1 {score:.3f}")


if __name__ == "__main__":
    main()
