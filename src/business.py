"""Business semantic profiles from primary categories and MISC attributes."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd

try:
    from .compute import get_compute_device
    from .customer import CustomerSemanticEmbeddingBuilder
except ImportError:  # Support direct script execution.
    from compute import get_compute_device
    from customer import CustomerSemanticEmbeddingBuilder


class BusinessSemanticEmbeddingBuilder:
    """Create one Nomic semantic vector for each business metadata record."""

    MODEL_NAME = CustomerSemanticEmbeddingBuilder.MODEL_NAME
    EMBEDDING_DIMENSION = CustomerSemanticEmbeddingBuilder.EMBEDDING_DIMENSION

    def __init__(self, batch_size: int = 32, device: str | None = None) -> None:
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        self.batch_size = batch_size
        self.device = device or get_compute_device()
        self._model = None

    def _get_model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.MODEL_NAME, device=self.device)
        return self._model

    @staticmethod
    def _business_text(record: dict) -> tuple[str, str, str]:
        categories = record.get("category")
        if isinstance(categories, list):
            main_category = str(categories[0]).strip() if categories else "Unknown"
        elif categories:
            main_category = str(categories).strip()
        else:
            main_category = "Unknown"

        misc = record.get("MISC")
        attributes = []
        if isinstance(misc, dict):
            for name, values in misc.items():
                if values is None:
                    continue
                if isinstance(values, (list, tuple, set)):
                    values_text = ", ".join(str(value).strip() for value in values if value)
                else:
                    values_text = str(values).strip()
                if values_text:
                    attributes.append(f"{name}: {values_text}")

        misc_text = "; ".join(attributes) if attributes else "No listed service attributes"
        embedding_text = (
            f"clustering: Business primary category: {main_category}. "
            f"Business services and attributes: {misc_text}."
        )
        return embedding_text, main_category, misc_text

    def build_from_records(self, records: Iterable[dict]) -> pd.DataFrame:
        """Embed all records from a streaming business metadata iterator."""
        import torch.nn.functional as functional

        model = self._get_model()
        output_records = []
        batch = []

        def encode_batch(batch_records):
            texts = [record["embedding_text"] for record in batch_records]
            vectors = model.encode(
                texts,
                batch_size=self.batch_size,
                show_progress_bar=False,
                convert_to_tensor=True,
                normalize_embeddings=False,
            )
            vectors = functional.layer_norm(
                vectors, normalized_shape=(vectors.shape[-1],)
            )[:, : self.EMBEDDING_DIMENSION]
            vectors = functional.normalize(vectors, p=2, dim=1).cpu().numpy()
            for record, vector in zip(batch_records, vectors):
                output_records.append({
                    "business_id": record["business_id"],
                    "business_name": record["business_name"],
                    "main_category": record["main_category"],
                    "misc_attributes": record["misc_attributes"],
                    "semantic_vector": vector.astype(np.float32),
                })

        for source_record in records:
            business_id = source_record.get("gmap_id")
            if business_id is None:
                continue
            text, main_category, misc_text = self._business_text(source_record)
            batch.append({
                "business_id": str(business_id),
                "business_name": str(source_record.get("name") or "Unknown"),
                "main_category": main_category,
                "misc_attributes": misc_text,
                "embedding_text": text,
            })
            if len(batch) >= self.batch_size:
                encode_batch(batch)
                batch = []
        if batch:
            encode_batch(batch)

        return pd.DataFrame.from_records(output_records)


class BusinessReviewSemanticEmbeddingBuilder(BusinessSemanticEmbeddingBuilder):
    """Build business profiles from category, MISC, and every review text.

    Reviews are embedded independently and averaged per business. The resulting
    review vector is then averaged equally with the metadata vector so businesses
    with many reviews do not drown out their category and service information.
    """

    def __init__(
        self,
        batch_size: int = 32,
        device: str | None = None,
        review_chunksize: int = 100_000,
    ) -> None:
        super().__init__(batch_size=batch_size, device=device)
        if review_chunksize < 1:
            raise ValueError("review_chunksize must be positive")
        self.review_chunksize = review_chunksize

    def _encode_texts(self, texts: list[str]) -> np.ndarray:
        import torch.nn.functional as functional

        model = self._get_model()
        vectors = model.encode(
            texts,
            batch_size=self.batch_size,
            show_progress_bar=False,
            convert_to_tensor=True,
            normalize_embeddings=False,
        )
        vectors = functional.layer_norm(
            vectors, normalized_shape=(vectors.shape[-1],)
        )[:, : self.EMBEDDING_DIMENSION]
        return functional.normalize(vectors, p=2, dim=1).cpu().numpy()

    def build(self, processor) -> pd.DataFrame:
        """Embed all metadata and every non-empty review from the processor."""
        metadata = []
        for source_record in processor.iter_businesses():
            business_id = source_record.get("gmap_id")
            if business_id is None:
                continue
            embedding_text, main_category, misc_text = self._business_text(source_record)
            metadata.append({
                "business_id": str(business_id),
                "business_name": str(source_record.get("name") or "Unknown"),
                "main_category": main_category,
                "misc_attributes": misc_text,
                "embedding_text": embedding_text,
            })
        if not metadata:
            return pd.DataFrame(columns=[
                "business_id", "business_name", "main_category", "misc_attributes",
                "review_count", "semantic_vector",
            ])

        metadata_vectors = {}
        for start in range(0, len(metadata), self.batch_size):
            batch = metadata[start : start + self.batch_size]
            vectors = self._encode_texts([item["embedding_text"] for item in batch])
            for item, vector in zip(batch, vectors):
                metadata_vectors[item["business_id"]] = vector.astype(np.float64)

        review_sums: dict[str, np.ndarray] = {}
        review_counts: dict[str, int] = {}
        for reviews in processor.iter_raw_reviews(chunksize=self.review_chunksize):
            if "gmap_id" not in reviews or "text" not in reviews:
                continue
            usable = reviews.loc[:, ["gmap_id", "text"]].dropna(subset=["gmap_id", "text"])
            usable = usable.copy()
            usable["text"] = usable["text"].astype(str).str.strip()
            usable = usable[usable["text"] != ""].reset_index(drop=True)
            for start in range(0, len(usable), self.batch_size):
                batch = usable.iloc[start : start + self.batch_size]
                texts = [f"clustering: {text}" for text in batch["text"]]
                vectors = self._encode_texts(texts).astype(np.float64)
                business_ids = batch["gmap_id"].astype(str).to_numpy()
                unique_ids, inverse = np.unique(business_ids, return_inverse=True)
                batch_sums = np.zeros(
                    (len(unique_ids), self.EMBEDDING_DIMENSION), dtype=np.float64
                )
                np.add.at(batch_sums, inverse, vectors)
                batch_counts = np.bincount(inverse)
                for index, business_id in enumerate(unique_ids):
                    if business_id in review_sums:
                        review_sums[business_id] += batch_sums[index]
                        review_counts[business_id] += int(batch_counts[index])
                    else:
                        review_sums[business_id] = batch_sums[index]
                        review_counts[business_id] = int(batch_counts[index])

        rows = []
        for item in metadata:
            business_id = item["business_id"]
            metadata_vector = metadata_vectors[business_id]
            count = review_counts.get(business_id, 0)
            if count:
                review_vector = review_sums[business_id] / count
                review_norm = np.linalg.norm(review_vector)
                if review_norm:
                    review_vector = review_vector / review_norm
                profile = metadata_vector + review_vector
            else:
                profile = metadata_vector
            profile_norm = np.linalg.norm(profile)
            if profile_norm:
                profile = profile / profile_norm
            rows.append({
                "business_id": business_id,
                "business_name": item["business_name"],
                "main_category": item["main_category"],
                "misc_attributes": item["misc_attributes"],
                "review_count": count,
                "semantic_vector": profile.astype(np.float32),
            })
        return pd.DataFrame.from_records(rows)
