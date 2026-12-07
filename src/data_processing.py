"""Loading and preparing the Google Local Alabama data."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterator

import pandas as pd


class DataProcessor:
    """Read the newline-delimited JSON files without loading all reviews at once."""

    REVIEW_COLUMNS = ("user_id", "gmap_id", "time", "rating", "text")

    def __init__(self, data_dir: str | Path | None = None) -> None:
        self.data_dir = Path(data_dir) if data_dir else Path(__file__).parent / "data"
        self.review_path = self.data_dir / "review-other.json"
        self.business_path = self.data_dir / "meta-other.json"

    def iter_reviews(self, chunksize: int = 100_000) -> Iterator[pd.DataFrame]:
        """Yield review dataframes in file order, keeping memory use bounded."""
        for chunk in self.iter_raw_reviews(chunksize):
            yield self.clean_reviews(chunk)

    def iter_raw_reviews(self, chunksize: int = 100_000) -> Iterator[pd.DataFrame]:
        """Yield raw review chunks without cleaning or dropping any records."""
        if not self.review_path.is_file():
            raise FileNotFoundError(f"Review data not found: {self.review_path}")
        yield from pd.read_json(self.review_path, lines=True, chunksize=chunksize)

    @classmethod
    def clean_reviews(cls, reviews: pd.DataFrame) -> pd.DataFrame:
        """Normalize columns, remove unusable rows and convert review timestamps."""
        result = reviews.copy()
        for column in cls.REVIEW_COLUMNS:
            if column not in result:
                result[column] = pd.NA
        result = result.dropna(subset=["user_id", "gmap_id", "rating", "time"])
        result["rating"] = pd.to_numeric(result["rating"], errors="coerce")
        result["time"] = pd.to_numeric(result["time"], errors="coerce")
        result = result.dropna(subset=["rating", "time"])
        result = result[result["rating"].between(1, 5)].copy()
        result["review_datetime"] = pd.to_datetime(result["time"], unit="ms", errors="coerce", utc=True)
        result = result.dropna(subset=["review_datetime"])
        result["review_year"] = result["review_datetime"].dt.year.astype("int16")
        result["review_month"] = result["review_datetime"].dt.month.astype("int8")
        result["review_weekday"] = result["review_datetime"].dt.dayofweek.astype("int8")
        result["text"] = result["text"].fillna("").astype(str).str.strip()
        return result.reset_index(drop=True)

    def iter_businesses(self) -> Iterator[dict]:
        """Yield business metadata records, one at a time."""
        if not self.business_path.is_file():
            raise FileNotFoundError(f"Business data not found: {self.business_path}")
        with self.business_path.open(encoding="utf-8") as source:
            for line in source:
                if line.strip():
                    yield json.loads(line)

    def load_businesses(self, limit: int | None = None) -> pd.DataFrame:
        """Load business metadata, optionally stopping after ``limit`` records."""
        records = []
        for record in self.iter_businesses():
            records.append(record)
            if limit is not None and len(records) >= limit:
                break
        return pd.DataFrame.from_records(records)
