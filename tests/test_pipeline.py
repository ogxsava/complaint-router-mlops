import json
import sys
from importlib.metadata import version
from pathlib import Path

import joblib
import pandas as pd
import pytest

from complaint_router import prepare, quality_gate, train
from complaint_router.text import clean_text

TOPICS = {
    "Mortgage": "my mortgage escrow payment on the house was wrong",
    "Student loan": "the student loan servicer ignored my college repayment plan",
    "Credit card": "my credit card was charged an annual fee twice",
    "Credit card or prepaid card": "the credit card company refused my chargeback",
}


@pytest.fixture
def raw_csv(tmp_path):
    rows = []
    for year in (2021, 2022, 2023, 2024):
        for product, text in TOPICS.items():
            for i in range(12):
                word = chr(97 + i) * 3 + chr(97 + year - 2021)
                rows.append([f"{year}-03-{i + 1:02d}", product, f"{text} reference {word}"])
    rows.append(["2022-01-01", "Mortgage", None])
    rows.append(["2022-01-01", "Other financial service", "a complaint that fits no department at all"])
    # The same letter sent before and after the split date
    rows.append(["2022-05-01", "Mortgage", "identical mortgage letter sent on XX/XX/2022 by XXXX"])
    rows.append(["2024-05-01", "Mortgage", "identical mortgage letter sent on XX/XX/2024 by XXXX"])
    df = pd.DataFrame(rows, columns=["Date received", "Product", "Consumer complaint narrative"])
    df["Complaint ID"] = range(len(df))
    path = tmp_path / "raw.csv"
    df.to_csv(path, index=False)
    return path


def run(monkeypatch, module, *args):
    monkeypatch.setattr(sys, "argv", ["prog", *map(str, args)])
    module.main()


def test_clean_text_removes_masks_and_numbers():
    assert clean_text("On XX/XX/2022 XXXX took {$100.00} from acct 123") == (
        "on took amounttoken from acct"
    )


def test_clean_text_keeps_normal_words():
    assert clean_text("Exxon taxes") == "exxon taxes"


def test_full_run(monkeypatch, tmp_path, raw_csv):
    data, out = tmp_path / "data", tmp_path / "out"
    run(monkeypatch, prepare, "--raw", raw_csv, "--out", data, "--max-per-class", 20)
    tr, te = pd.read_parquet(data / "train.parquet"), pd.read_parquet(data / "test.parquet")
    stats = json.loads((data / "stats.json").read_text())

    assert tr["date"].max() < pd.Timestamp("2023-01-01") <= te["date"].min()
    assert tr["department"].value_counts().max() <= 20
    assert stats["unmapped_products"] == {"Other financial service": 1}
    assert stats["duplicates_removed"] == 1
    assert not te["text"].str.contains("identical").any()

    run(monkeypatch, train, "--data", data, "--out", out, "--min-df", 1)
    metrics = json.loads((out / "metrics.json").read_text())
    assert metrics["macro_f1"] > 0.9
    assert set(metrics["per_year"]) == {"2023", "2024"}
    assert (out / "confusion_matrix.png").exists()
    model = joblib.load(out / "model.joblib")
    assert model.predict(["problem with the escrow on my mortgage"])[0] == "mortgage"


@pytest.mark.parametrize("score, accepted", [(0.69, False), (0.70, True)])
def test_quality_gate(monkeypatch, tmp_path, score, accepted):
    candidate, out = tmp_path / "candidate", tmp_path / "model"
    candidate.mkdir()
    (candidate / "metrics.json").write_text(json.dumps({"macro_f1": score}))
    args = ("--candidate", candidate, "--out", out, "--min-macro-f1", 0.70)
    if accepted:
        run(monkeypatch, quality_gate, *args)
        assert (out / "metrics.json").exists()
    else:
        with pytest.raises(SystemExit, match="Rejected"):
            run(monkeypatch, quality_gate, *args)
        assert not out.exists()


def test_new_model_must_beat_current_model(monkeypatch, tmp_path, raw_csv):
    data, good, weak = tmp_path / "data", tmp_path / "good", tmp_path / "weak"
    run(monkeypatch, prepare, "--raw", raw_csv, "--out", data)
    run(monkeypatch, train, "--data", data, "--out", good, "--min-df", 1)
    labels = ["cards", "mortgage", "student_loan"]
    model = train.build_model(min_df=1).fit(["fee", "fee", "fee"], labels)
    weak.mkdir()
    joblib.dump(model, weak / "model.joblib")
    (weak / "metrics.json").write_text(
        json.dumps(train.evaluate(model, pd.read_parquet(data / "test.parquet"), 0.6)[0])
    )

    out = tmp_path / "accepted"
    run(monkeypatch, quality_gate, "--candidate", good, "--current", weak, "--data", data, "--out", out)
    comparison = json.loads((out / "comparison.json").read_text())
    assert comparison["new_model"]["macro_f1"] > comparison["current_model"]["macro_f1"]

    args = ("--candidate", weak, "--current", good, "--data", data, "--min-macro-f1", 0)
    with pytest.raises(SystemExit, match="does not beat"):
        run(monkeypatch, quality_gate, *args, "--out", tmp_path / "rejected")
    assert not (tmp_path / "rejected").exists()


def test_validation_period_ends_before_the_test_period(raw_csv):
    df, _ = prepare.load_index(raw_csv)
    train_set, validation = prepare.split(df, "2015-01-01", "2023-01-01", 99, 99, 42, "2024-01-01")
    assert train_set["date"].max().year == 2022
    assert set(validation["date"].dt.year) == {2023}


def test_azure_uses_the_locked_versions():
    """A model file should be trained and loaded with the same scikit-learn version."""
    pins = Path("azure/environment/requirements.txt").read_text().splitlines()
    for package in ("scikit-learn", "pandas", "joblib"):
        assert any(line.split(" ")[0] == f"{package}=={version(package)}" for line in pins)


def test_folder_with_several_files(tmp_path, raw_csv):
    folder = tmp_path / "raw"
    folder.mkdir()
    df = pd.read_csv(raw_csv)
    df.iloc[:50].to_csv(folder / "a.csv", index=False)
    df.iloc[50:].to_csv(folder / "b.zip", index=False)
    whole, _ = prepare.load_index(raw_csv)
    combined, stats = prepare.load_index(folder)
    assert stats["rows_raw"] == len(df)
    pd.testing.assert_frame_equal(whole, combined)


def test_empty_folder_is_rejected(tmp_path):
    with pytest.raises(FileNotFoundError):
        prepare.load_index(tmp_path)


def test_empty_split_is_rejected(raw_csv):
    df, _ = prepare.load_index(raw_csv)
    with pytest.raises(ValueError, match="empty"):
        prepare.split(df, "2015-01-01", "2030-01-01", 10, 10, 42)
