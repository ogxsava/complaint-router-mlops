"""Download selected periods of the CFPB's official complaint narratives archive.

The regular bulk export stopped including complaint texts in August 2026. The archive
keeps the texts published before that:
https://www.consumerfinance.gov/foia-requests/foia-electronic-reading-room/cfpb-consumer-complaint-database-narratives-archive/
"""

import argparse
import shutil
import urllib.request
from pathlib import Path

BASE_URL = "https://files.consumerfinance.gov/f/documents/"

# Never change an existing version: add a new one, so every model can be trained again
VERSION_1 = [
    "CCDB_Export_2_May_2018_through_April_2021.zip",
    "CCDB_Export_3_May_2021_through_October_2022.zip",
    "CCDB_Export_4_November_2022_through_August_2023.zip",
    "CCDB_Export_7_August_2024_through_October_2024.zip",
    "CCDB_Export_13_September_2025_through_October_2025.zip",
    "CCDB_Export_18_May_2026.zip",
]
DATA_VERSIONS = {
    "1": VERSION_1,
    # Adds every month from September 2023 to August 2025. Not registered yet: the CFPB's
    # file server returned 404 for every file on 15 December 2026. Number 2 was used by that
    # failed download and can't be used again in Azure.
    "3": VERSION_1
    + [
        "CCDB_Export_5_September_2023_through_March_2024.zip",
        "CCDB_Export_6_April_2024_through_July_2024.zip",
        "CCDB_Export_8_November_2024_through_December_2024.zip",
        "CCDB_Export_9_January_2025_through_February_2025.zip",
        "CCDB_Export_10_March_2025_through_April_2025.zip",
        "CCDB_Export_11_May_2025_through_June_2025.zip",
        "CCDB_Export_12_July_2025_through_August_2025.zip",
    ],
}


def download(name: str, out: Path) -> None:
    target = out / name
    if target.exists():
        print(f"Already present: {name}")
        return
    partial = target.with_suffix(".part")
    with urllib.request.urlopen(BASE_URL + name, timeout=60) as response, partial.open("wb") as f:
        shutil.copyfileobj(response, f)
        expected = int(response.headers["Content-Length"])
    if partial.stat().st_size != expected:
        raise OSError(f"Incomplete download: {name}")
    partial.rename(target)
    print(f"Downloaded: {name} ({expected / 1e6:.0f} MB)")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("data/raw"))
    p.add_argument("--version", choices=DATA_VERSIONS, default="1")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for name in DATA_VERSIONS[args.version]:
        download(name, args.out)


if __name__ == "__main__":
    main()
