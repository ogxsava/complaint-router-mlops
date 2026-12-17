"""Train the department classifier and evaluate it on newer complaints."""

import argparse
import json
import os
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.pipeline import Pipeline

from complaint_router.text import clean_text


def build_model(alpha: float = 1.0, max_features: int = 100_000, min_df: int = 5) -> Pipeline:
    return Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    preprocessor=clean_text,
                    ngram_range=(1, 2),
                    min_df=min_df,
                    max_features=max_features,
                    sublinear_tf=True,
                ),
            ),
            ("clf", LogisticRegression(alpha=alpha, class_weight="balanced", max_iter=1000)),
        ]
    )


def evaluate(model: Pipeline, test: pd.DataFrame, threshold: float) -> tuple[dict, pd.Series]:
    proba = model.predict_proba(test["text"])
    pred = pd.Series(model.classes_[proba.argmax(axis=1)], index=test.index)
    truth = test["department"]
    confident = proba.max(axis=1) >= threshold
    report = classification_report(truth, pred, output_dict=True, zero_division=0)

    def scores(mask) -> dict:
        return {
            "rows": int(mask.sum()),
            "accuracy": float(accuracy_score(truth[mask], pred[mask])),
            "macro_f1": float(f1_score(truth[mask], pred[mask], average="macro", zero_division=0)),
        }

    years = test["date"].dt.year
    majority = truth.value_counts(normalize=True).iloc[0]
    return {
        "accuracy": float(accuracy_score(truth, pred)),
        "macro_f1": float(f1_score(truth, pred, average="macro", zero_division=0)),
        "always_guess_biggest_accuracy": float(majority),
        "per_department": {
            k: v for k, v in report.items() if k in set(truth) | set(pred)
        },
        "per_year": {str(y): scores(years == y) for y in sorted(years.unique())},
        "auto_routing": {
            "threshold": threshold,
            "share_routed_automatically": float(confident.mean()),
            "accuracy_when_routed": (
                float(accuracy_score(truth[confident], pred[confident])) if confident.any() else None
            ),
        },
    }, pred


def save_confusion_matrix(truth: pd.Series, pred: pd.Series, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay

    fig, ax = plt.subplots(figsize=(9, 8))
    ConfusionMatrixDisplay.from_predictions(
        truth, pred, normalize="true", values_format=".2f", xticks_rotation=45, cmap="Blues", ax=ax
    )
    ax.set_title("Share of each department's complaints, by predicted department")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def log_to_azure(params: dict, metrics: dict, plot: Path) -> None:
    """Log the run to Azure ML, which sets this variable inside its jobs."""
    if not os.environ.get("MLFLOW_TRACKING_URI"):
        return
    import mlflow

    routing = metrics["auto_routing"]
    values = {
        "accuracy": metrics["accuracy"],
        "macro_f1": metrics["macro_f1"],
        "share_routed_automatically": routing["share_routed_automatically"],
        "accuracy_when_routed": routing["accuracy_when_routed"],
    }
    values |= {f"f1_{k}": v["f1-score"] for k, v in metrics["per_department"].items()}
    values |= {f"macro_f1_{year}": v["macro_f1"] for year, v in metrics["per_year"].items()}
    mlflow.log_params(params)
    mlflow.log_metrics({k: v for k, v in values.items() if v is not None})
    mlflow.log_artifact(str(plot))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True, help="folder written by prepare")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--alpha", type=float, default=1.0)
    p.add_argument("--max-features", type=int, default=100_000)
    p.add_argument("--min-df", type=int, default=5)
    p.add_argument("--threshold", type=float, default=0.6)
    args = p.parse_args()

    train = pd.read_parquet(args.data / "train.parquet")
    test = pd.read_parquet(args.data / "test.parquet")
    model = build_model(args.alpha, args.max_features, args.min_df)
    model.fit(train["text"], train["department"])
    metrics, pred = evaluate(model, test, args.threshold)

    args.out.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, args.out / "model.joblib", compress=3)
    (args.out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    plot = args.out / "confusion_matrix.png"
    save_confusion_matrix(test["department"], pred, plot)
    params = {"alpha": args.alpha, "max_features": args.max_features, "min_df": args.min_df}
    log_to_azure(params | {"train_rows": len(train), "test_rows": len(test)}, metrics, plot)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
