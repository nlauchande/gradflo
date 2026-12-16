"""Download competition data: one interface, several sources.

    python data.py sample                       # a small built-in competition
    python data.py kaggle titanic               # every file of a Kaggle competition
    python data.py kaggle titanic --file train.csv
    python data.py numerai --list               # what Numerai offers right now
    python data.py numerai --file live.parquet --file features.json

Files land in `data/<source>/<name>/` at the top of the repo, which git
ignores. Files that are already there are not downloaded again.

Credentials never go in this repo:
- Kaggle: create an API token on your Kaggle settings page. Save it as
  `~/.kaggle/access_token`, or put `KAGGLE_API_TOKEN=...` in `.env` (which
  git ignores). You must also accept the competition's rules on its Kaggle
  page once.
- Numerai's data needs no account.

To add another source, write one function and decorate it with `@source`.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Callable

REPO = Path(__file__).resolve().parents[2]
DATA_DIR = REPO / "data"
EXTRA_HINT = "Install the competition tools first:  uv sync --extra compete"

# source -> function(name, files, dest) that puts the files in `dest`.
SOURCES: dict[str, Callable[[str, list[str] | None, Path], None]] = {}


class DownloadError(RuntimeError):
    """A download failed for a reason the user can fix; the message says how."""


def load_env_file() -> None:
    """Read KEY=VALUE lines from the repo's `.env`. Real environment variables win."""
    path = REPO / ".env"
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        key, equals, value = line.strip().partition("=")
        if equals and not key.startswith("#"):
            os.environ.setdefault(key.strip(), value.strip().strip("\"'"))


def source(key: str):
    """Register a function as the downloader for one source."""
    def register(function):
        SOURCES[key] = function
        return function
    return register


def download(source_name: str, name: str | None = None,
             files: list[str] | None = None) -> Path:
    """Fetch a competition's data and return the folder it is in.

    `name` is the competition (Kaggle) or dataset version (Numerai); leave it
    out for the source's default. `files` limits the download to some files.
    """
    if source_name not in SOURCES:
        raise DownloadError(f"Unknown source {source_name!r}. Choose from: {', '.join(SOURCES)}.")
    fetch = SOURCES[source_name]
    if name is None:
        if source_name not in DEFAULT_NAMES:
            raise DownloadError(f"Say which competition, for example: "
                                f"python data.py {source_name} titanic")
        name = DEFAULT_NAMES[source_name]()
    dest = DATA_DIR / source_name / name
    dest.mkdir(parents=True, exist_ok=True)
    fetch(name, files, dest)
    return dest


# ------------------------------------------------------------------ sample ---


@source("sample")
def _sample(name: str, files: list[str] | None, dest: Path) -> None:
    """A small made-up competition, so the template runs without an account.

    Predict which customers leave (`churned`). Like real competition data it
    has missing values and a text column. `solution.csv` holds the test
    answers, standing in for the leaderboard.
    """
    if all((dest / f).exists() for f in ("train.csv", "test.csv", "solution.csv")):
        return
    import numpy as np
    import pandas as pd
    from sklearn.datasets import make_classification

    rng = np.random.default_rng(0)
    features, churned = make_classification(
        n_samples=3000, n_features=8, n_informative=5, n_redundant=1,
        weights=[0.7], flip_y=0.08, random_state=0,
    )
    columns = ["tenure_months", "monthly_spend", "support_calls", "logins_per_week",
               "discount_rate", "late_payments", "devices", "satisfaction"]
    table = pd.DataFrame(features, columns=columns).round(3)
    plans = np.array(["basic", "plus", "premium"])
    table["plan"] = plans[np.clip((features[:, 1] + rng.normal(0, 1, len(table))).round(), 0, 2)
                          .astype(int)]
    for column in ("monthly_spend", "satisfaction", "plan"):  # some values are missing
        table.loc[rng.random(len(table)) < 0.06, column] = np.nan
    table.insert(0, "customer_id", np.arange(10001, 10001 + len(table)))
    table["churned"] = churned

    train, test = table.iloc[:2000], table.iloc[2000:]
    train.to_csv(dest / "train.csv", index=False)
    test.drop(columns="churned").to_csv(dest / "test.csv", index=False)
    test[["customer_id", "churned"]].to_csv(dest / "solution.csv", index=False)
    test[["customer_id"]].assign(churned=0).to_csv(dest / "sample_submission.csv", index=False)


# ------------------------------------------------------------------ kaggle ---


@source("kaggle")
def _kaggle(name: str, files: list[str] | None, dest: Path) -> None:
    try:
        import kagglehub
        from kagglehub import exceptions
    except ImportError as error:
        raise DownloadError(EXTRA_HINT) from error
    load_env_file()

    try:
        if files:
            for file in files:
                kagglehub.competition_download(name, path=file, output_dir=str(dest))
        else:
            kagglehub.competition_download(name, output_dir=str(dest))
    except exceptions.UnauthenticatedError as error:
        raise DownloadError(
            "Kaggle needs your API token. Create one on your Kaggle settings "
            "page, then save it as ~/.kaggle/access_token or set "
            "KAGGLE_API_TOKEN in .env."
        ) from error
    except FileExistsError as error:
        raise DownloadError(
            f"{dest} already holds files from a different or unfinished download. "
            "Delete that folder and run this again."
        ) from error
    except exceptions.KaggleApiHTTPError as error:
        status = getattr(getattr(error, "response", None), "status_code", None)
        if status == 401:
            raise DownloadError(
                "Kaggle did not accept your API token. Create a new one on your "
                "Kaggle settings page and replace the old one."
            ) from error
        if status == 403:
            raise DownloadError(
                f"Kaggle refused the download. Open https://www.kaggle.com/c/{name}/rules "
                "and accept the competition's rules, then try again."
            ) from error
        if status == 404:
            raise DownloadError(f"Kaggle has no competition or file called {name!r}.") from error
        raise DownloadError(f"Kaggle returned an error: {error}") from error


# ----------------------------------------------------------------- numerai ---

# What you need to train, validate and predict. Train and validation are
# several gigabytes; pass --file to fetch less.
NUMERAI_DEFAULT_FILES = ["features.json", "train.parquet", "validation.parquet", "live.parquet"]


def _numerai_api():
    try:
        from numerapi import NumerAPI
    except ImportError as error:
        raise DownloadError(EXTRA_HINT) from error
    return NumerAPI()


def numerai_files() -> list[str]:
    """Every file Numerai currently offers, as `version/file`."""
    return _numerai_api().list_datasets()


def _numerai_latest_version() -> str:
    versions = {path.split("/")[0] for path in numerai_files()}
    return max(versions, key=lambda v: [int(part) for part in v.lstrip("v").split(".")])


@source("numerai")
def _numerai(name: str, files: list[str] | None, dest: Path) -> None:
    api = _numerai_api()
    available = {path for path in api.list_datasets() if path.startswith(f"{name}/")}
    if not available:
        raise DownloadError(f"Numerai has no dataset version {name!r}. "
                            "Run `python data.py numerai --list` to see what exists.")
    for file in files or NUMERAI_DEFAULT_FILES:
        if f"{name}/{file}" not in available:
            raise DownloadError(f"Numerai {name} has no file {file!r}. "
                                "Run `python data.py numerai --list` to see what exists.")
        target = dest / file
        if not target.exists():
            api.download_dataset(f"{name}/{file}", str(target))


# What `name` means when it is left out. Kaggle has no sensible default.
DEFAULT_NAMES: dict[str, Callable[[], str]] = {
    "sample": lambda: "churn",
    "numerai": _numerai_latest_version,
}


# --------------------------------------------------------------------- CLI ---


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("source", choices=sorted(SOURCES))
    parser.add_argument("name", nargs="?",
                        help="competition (kaggle) or dataset version (numerai)")
    parser.add_argument("--file", action="append", dest="files", metavar="FILE",
                        help="download only this file; repeat for several")
    parser.add_argument("--list", action="store_true", help="numerai: list available files")
    args = parser.parse_args()
    try:
        if args.list:
            if args.source != "numerai":
                parser.error("--list is only available for numerai")
            print("\n".join(numerai_files()))
            return
        folder = download(args.source, args.name, args.files)
    except DownloadError as error:
        sys.exit(str(error))
    print(f"Data is in {folder}")
    for path in sorted(folder.iterdir()):
        if path.is_file():
            print(f"  {path.name}  ({path.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
