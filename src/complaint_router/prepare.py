"""Turn the raw complaint files into a training set (older) and a test set (newer)."""

import argparse
import json
from collections.abc import Iterator
from pathlib import Path

import pandas as pd

from complaint_router.labels import PRODUCT_TO_DEPARTMENT
from complaint_router.text import clean_text

TEXT = "Consumer complaint narrative"
COLUMNS = {
    "Complaint ID": "complaint_id",
    "Date received": "date",
    "Product": "product",
    TEXT: "text",
}


def find_raw_files(path: Path) -> list[Path]:
    """Accept one file or a folder of .csv/.zip files."""
    if path.is_file():
        return [path]
    files = sorted(f for f in path.glob("*") if f.suffix in {".csv", ".zip"})
    if not files:
        raise FileNotFoundError(f"No .csv or .zip files in {path}")
    return files


def read_chunks(path: Path, chunksize: int) -> Iterator[pd.DataFrame]:
    for file in find_raw_files(path):
        yield from pd.read_csv(file, usecols=list(COLUMNS), chunksize=chunksize, dtype=str)


def load_index(path: Path, chunksize: int = 100_000) -> tuple[pd.DataFrame, dict]:
    """Read everything except the texts, which would not fit in a laptop's memory together.

    Each row keeps its position, its text length and a fingerprint of the cleaned text.
    """
    parts = []
    stats = {"rows_raw": 0, "rows_with_text": 0, "unmapped_products": {}}
    for chunk in read_chunks(path, chunksize):
        chunk = chunk.rename(columns=COLUMNS)
        chunk["row"] = range(stats["rows_raw"], stats["rows_raw"] + len(chunk))
        stats["rows_raw"] += len(chunk)
        chunk = chunk.dropna(subset=["text", "product", "date"])
        stats["rows_with_text"] += len(chunk)
        chunk["department"] = chunk["product"].map(PRODUCT_TO_DEPARTMENT)
        for name, n in chunk.loc[chunk["department"].isna(), "product"].value_counts().items():
            stats["unmapped_products"][name] = stats["unmapped_products"].get(name, 0) + int(n)
        chunk = chunk.dropna(subset=["department"])
        chunk["length"] = chunk["text"].str.len()
        cleaned = chunk["text"].map(clean_text)
        chunk["fingerprint"] = pd.util.hash_pandas_object(cleaned, index=False)
        parts.append(chunk.drop(columns=["text", "product"]))
    df = pd.concat(parts, ignore_index=True)
    df["date"] = pd.to_datetime(df["date"], format="mixed")
    return df, stats


def add_texts(path: Path, sets: list[pd.DataFrame], chunksize: int = 100_000) -> None:
    """Read the files again and add the text of the chosen rows only."""
    wanted = set().union(*(s["row"] for s in sets))
    texts = {}
    start = 0
    for chunk in read_chunks(path, chunksize):
        for row, text in zip(range(start, start + len(chunk)), chunk[TEXT], strict=True):
            if row in wanted:
                texts[row] = text
        start += len(chunk)
    for s in sets:
        s["text"] = s["row"].map(texts)


def remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """Keep the first copy of each text, so template letters can't leak into the test set."""
    return df.sort_values("date", kind="stable").drop_duplicates("fingerprint")


def split(
    df: pd.DataFrame,
    train_start: str,
    split_date: str,
    max_per_class: int,
    test_size: int,
    seed: int,
    test_end: str = "2100-01-01",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Train is capped per department; test keeps the real department proportions."""
    older = df[(df["date"] >= train_start) & (df["date"] < split_date)]
    newer = df[(df["date"] >= split_date) & (df["date"] < test_end)]
    if older.empty or newer.empty:
        raise ValueError("The chosen dates leave the training or test set empty")
    shuffled = older.sample(frac=1, random_state=seed)
    train = shuffled.groupby("department").head(max_per_class)
    test = newer.sample(n=min(test_size, len(newer)), random_state=seed)
    return train.reset_index(drop=True), test.reset_index(drop=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw", type=Path, required=True, help="a .csv/.zip file or a folder of them")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--train-start", default="2015-01-01")
    p.add_argument("--split-date", default="2023-01-01")
    p.add_argument("--test-end", default="2100-01-01", help="end of the test or validation period")
    p.add_argument("--max-per-class", type=int, default=15_000)
    p.add_argument("--test-size", type=int, default=40_000)
    p.add_argument("--min-chars", type=int, default=30)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    df, stats = load_index(args.raw)
    df = df[df["length"] >= args.min_chars]
    before = len(df)
    df = remove_duplicates(df)
    stats["duplicates_removed"] = before - len(df)
    train, test = split(
        df,
        args.train_start,
        args.split_date,
        args.max_per_class,
        args.test_size,
        args.seed,
        args.test_end,
    )
    add_texts(args.raw, [train, test])
    columns = ["date", "text", "complaint_id", "department"]
    train, test = train[columns], test[columns]

    stats |= {
        "train_start": args.train_start,
        "split_date": args.split_date,
        "latest_train_date": str(train["date"].max().date()),
        "latest_test_date": str(test["date"].max().date()),
        "train_counts": train["department"].value_counts().to_dict(),
        "test_counts": test["department"].value_counts().to_dict(),
    }
    args.out.mkdir(parents=True, exist_ok=True)
    train.to_parquet(args.out / "train.parquet", index=False)
    test.to_parquet(args.out / "test.parquet", index=False)
    (args.out / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
