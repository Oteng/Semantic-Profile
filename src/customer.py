"""Customer-level behavioral features derived from review history."""

from __future__ import annotations

import pandas as pd

try:
    from .compute import get_compute_device
except ImportError:  # Support direct execution/import from src.
    from compute import get_compute_device


class CustomerProfileBuilder:
    """Build interpretable customer features from their reviews and ratings."""

    def build(self, reviews: pd.DataFrame) -> pd.DataFrame:
        required = {"user_id", "rating"}
        missing = required.difference(reviews.columns)
        if missing:
            raise ValueError(f"Reviews are missing required columns: {sorted(missing)}")

        data = reviews.dropna(subset=["user_id", "rating"]).copy()
        data["rating"] = pd.to_numeric(data["rating"], errors="coerce")
        data = data.dropna(subset=["rating"])
        data["is_positive"] = data["rating"] >= 4
        data["is_negative"] = data["rating"] <= 2
        data["is_neutral"] = data["rating"] == 3

        aggregations = {
            "rating": ["count", "mean", "std", "min", "max"],
            "is_positive": "mean",
            "is_negative": "mean",
            "is_neutral": "mean",
        }
        if "gmap_id" in data:
            aggregations["gmap_id"] = "nunique"
        if "text" in data:
            data["review_text_length"] = data["text"].fillna("").astype(str).str.len()
            aggregations["review_text_length"] = "mean"
        if "review_datetime" in data:
            data["review_datetime"] = pd.to_datetime(data["review_datetime"], utc=True, errors="coerce")
            aggregations["review_datetime"] = ["min", "max"]

        profile = data.groupby("user_id", observed=True).agg(aggregations)
        profile.columns = [
            "_".join(str(part) for part in column if part).strip("_")
            if isinstance(column, tuple) else str(column)
            for column in profile.columns
        ]
        profile = profile.rename(columns={
            "rating_count": "review_count",
            "gmap_id_nunique": "businesses_reviewed",
            "is_positive_mean": "positive_review_share",
            "is_negative_mean": "negative_review_share",
            "is_neutral_mean": "neutral_review_share",
            "review_text_length_mean": "mean_review_text_length",
        })
        profile["rating_std"] = profile["rating_std"].fillna(0.0)
        profile.index.name = "user_id"
        return profile.reset_index()


class CustomerSemanticEmbeddingBuilder:
    """Average Nomic review embeddings into one semantic vector per customer."""

    MODEL_NAME = "nomic-ai/nomic-embed-text-v1.5"
    EMBEDDING_DIMENSION = 64

    def __init__(self, batch_size: int = 32, device: str | None = None) -> None:
        if batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        self.batch_size = batch_size
        self.device = device or get_compute_device()
        self._model = None

    def _get_model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(
                self.MODEL_NAME,
                device=self.device,
            )
        return self._model

    def build(self, reviews: pd.DataFrame) -> pd.DataFrame:
        """Build customer vectors from one dataframe of reviews."""
        sums, counts = self._accumulate(reviews)
        return self._finalize(sums, counts)

    def build_from_chunks(self, review_chunks) -> pd.DataFrame:
        """Build exact customer averages across an iterable of review chunks."""
        total_sums = {}
        total_counts = {}
        for reviews in review_chunks:
            chunk_sums, chunk_counts = self._accumulate(reviews)
            for user_id, vector_sum in chunk_sums.items():
                if user_id in total_sums:
                    total_sums[user_id] += vector_sum
                    total_counts[user_id] += chunk_counts[user_id]
                else:
                    total_sums[user_id] = vector_sum
                    total_counts[user_id] = chunk_counts[user_id]
        return self._finalize(total_sums, total_counts)

    def _accumulate(self, reviews: pd.DataFrame):
        """Return summed normalized review vectors and counts by customer."""
        required = {"user_id", "text"}
        missing = required.difference(reviews.columns)
        if missing:
            raise ValueError(f"Reviews are missing required columns: {sorted(missing)}")

        usable = reviews.loc[:, ["user_id", "text"]].dropna(subset=["user_id", "text"])
        usable = usable.copy()
        usable["text"] = usable["text"].astype(str).str.strip()
        usable = usable[usable["text"] != ""].reset_index(drop=True)
        if usable.empty:
            return {}, {}

        import numpy as np
        import torch.nn.functional as functional

        model = self._get_model()
        vector_sums: dict[str, object] = {}
        review_counts: dict[str, int] = {}

        for start in range(0, len(usable), self.batch_size):
            batch = usable.iloc[start : start + self.batch_size]
            texts = [f"clustering: {text}" for text in batch["text"]]
            vectors = model.encode(
                texts,
                batch_size=self.batch_size,
                show_progress_bar=False,
                convert_to_tensor=True,
                normalize_embeddings=False,
            )
            # Nomic's Matryoshka recipe applies layer normalization before
            # truncation, then L2-normalizes the reduced vector.
            vectors = functional.layer_norm(
                vectors, normalized_shape=(vectors.shape[-1],)
            )[:, : self.EMBEDDING_DIMENSION]
            vectors = functional.normalize(vectors, p=2, dim=1).cpu().numpy()

            user_ids = batch["user_id"].astype(str).to_numpy()
            unique_users, inverse = np.unique(user_ids, return_inverse=True)
            batch_sums = np.zeros(
                (len(unique_users), self.EMBEDDING_DIMENSION), dtype=np.float64
            )
            np.add.at(batch_sums, inverse, vectors)
            batch_counts = np.bincount(inverse)

            for index, user_id in enumerate(unique_users):
                if user_id in vector_sums:
                    vector_sums[user_id] += batch_sums[index]
                    review_counts[user_id] += int(batch_counts[index])
                else:
                    vector_sums[user_id] = batch_sums[index]
                    review_counts[user_id] = int(batch_counts[index])

        return vector_sums, review_counts

    def _finalize(self, vector_sums, review_counts) -> pd.DataFrame:
        """Average each customer's review vectors and normalize the result."""
        import numpy as np

        records = []
        for user_id, vector_sum in vector_sums.items():
            mean_vector = vector_sum / review_counts[user_id]
            norm = float(np.linalg.norm(mean_vector))
            if norm > 0.0:
                mean_vector = mean_vector / norm
            records.append({
                "user_id": user_id,
                "review_count": review_counts[user_id],
                "semantic_vector": mean_vector.astype(np.float32),
            })
        return pd.DataFrame.from_records(records)
