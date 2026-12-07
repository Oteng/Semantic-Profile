"""Aspect-based business-cluster descriptions and representative reviews."""

from __future__ import annotations

import heapq
from collections import Counter, defaultdict

import numpy as np
import pandas as pd


class BusinessAspectClusterLabeler:
    """Label business groups from primary categories and MISC service aspects."""

    def __init__(self, reviews_per_cluster: int = 5, random_state: int = 42) -> None:
        self.reviews_per_cluster = reviews_per_cluster
        self.random_state = random_state

    def label_clusters(
        self,
        assignments: pd.DataFrame,
        business_records,
        review_chunks,
    ) -> tuple[pd.DataFrame, dict[int, list[dict]]]:
        required = {"business_id", "cluster_id", "membership_probability"}
        missing = required.difference(assignments.columns)
        if missing:
            raise ValueError(f"Assignments are missing required columns: {sorted(missing)}")

        clusters = dict(zip(
            assignments["business_id"].astype(str), assignments["cluster_id"].astype(int)
        ))
        probabilities = dict(zip(
            assignments["business_id"].astype(str),
            assignments["membership_probability"].astype(float),
        ))
        category_counts = defaultdict(Counter)
        misc_aspect_counts = defaultdict(Counter)
        misc_value_counts = defaultdict(Counter)
        rating_sum = Counter()
        rating_count = Counter()
        business_count = Counter()
        business_name_by_id = {}

        for record in business_records:
            business_id = str(record.get("gmap_id", ""))
            cluster_id = clusters.get(business_id, -1)
            if cluster_id < 0:
                continue
            business_count[cluster_id] += 1
            business_name_by_id[business_id] = str(record.get("name") or "Unknown")
            categories = record.get("category")
            if isinstance(categories, list) and categories:
                main_category = str(categories[0]).strip()
            elif categories:
                main_category = str(categories).strip()
            else:
                main_category = "Unknown"
            if main_category and main_category != "Unknown":
                category_counts[cluster_id][main_category] += 1

            misc = record.get("MISC")
            if isinstance(misc, dict):
                for aspect, values in misc.items():
                    misc_aspect_counts[cluster_id][str(aspect)] += 1
                    flattened = self._flatten_values(values)
                    misc_value_counts[cluster_id].update(flattened)

            rating = record.get("avg_rating")
            if rating is not None:
                try:
                    rating_sum[cluster_id] += float(rating)
                    rating_count[cluster_id] += 1
                except (TypeError, ValueError):
                    pass

        examples: dict[int, list[tuple[float, int, dict]]] = {}
        review_counts = Counter()
        rng = np.random.default_rng(self.random_state)
        serial = 0
        for chunk in review_chunks:
            business_ids = chunk["gmap_id"].astype(str)
            relevant = chunk.loc[business_ids.isin(clusters)]
            relevant = relevant[relevant["text"].str.len() > 0]
            for review in relevant.itertuples(index=False):
                business_id = str(review.gmap_id)
                cluster_id = clusters[business_id]
                if cluster_id < 0:
                    continue
                review_counts[cluster_id] += 1
                weight = max(probabilities[business_id], 1e-8)
                key = float(rng.random() ** (1.0 / weight))
                sample = {
                    "business_id": business_id,
                    "business_name": business_name_by_id.get(business_id, "Unknown"),
                    "membership_probability": probabilities[business_id],
                    "rating": float(review.rating),
                    "review_date": review.review_datetime.strftime("%Y-%m-%d"),
                    "text": str(review.text),
                }
                heap = examples.setdefault(cluster_id, [])
                serial += 1
                entry = (key, serial, sample)
                if len(heap) < self.reviews_per_cluster:
                    heapq.heappush(heap, entry)
                elif key > heap[0][0]:
                    heapq.heapreplace(heap, entry)

        cluster_ids = sorted(int(label) for label in assignments["cluster_id"].unique() if label >= 0)
        rows = []
        for cluster_id in cluster_ids:
            main_categories = category_counts[cluster_id].most_common(3)
            misc_aspects = misc_aspect_counts[cluster_id].most_common(3)
            misc_values = misc_value_counts[cluster_id].most_common(4)
            average_rating = (
                rating_sum[cluster_id] / rating_count[cluster_id]
                if rating_count[cluster_id] else None
            )
            label_parts = []
            if main_categories:
                label_parts.append(
                    "Category: " + ", ".join(name for name, _ in main_categories[:2])
                )
            if misc_aspects:
                label_parts.append(
                    "Service aspects: " + ", ".join(name for name, _ in misc_aspects[:2])
                )
            if misc_values:
                label_parts.append(
                    "Attributes: " + ", ".join(value for value, _ in misc_values[:3])
                )
            if average_rating is not None:
                label_parts.append(f"Average rating: {average_rating:.1f}/5")
            rows.append({
                "cluster_id": cluster_id,
                "aspect_label": " | ".join(label_parts) or "No business aspects available",
                "businesses_analyzed": int(business_count[cluster_id]),
                "average_business_rating": average_rating,
                "top_categories": "; ".join(
                    f"{name} ({count})" for name, count in main_categories
                ),
                "top_misc_aspects": "; ".join(
                    f"{name} ({count})" for name, count in misc_aspects
                ),
                "top_misc_attributes": "; ".join(
                    f"{name} ({count})" for name, count in misc_values
                ),
                "reviews_analyzed": int(review_counts[cluster_id]),
            })

        sorted_examples = {
            cluster_id: [item[2] for item in sorted(heap, reverse=True)]
            for cluster_id, heap in examples.items()
        }
        return pd.DataFrame.from_records(rows, columns=[
            "cluster_id", "aspect_label", "businesses_analyzed",
            "average_business_rating", "top_categories", "top_misc_aspects",
            "top_misc_attributes", "reviews_analyzed",
        ]), sorted_examples

    @classmethod
    def _flatten_values(cls, values) -> list[str]:
        if values is None:
            return []
        if isinstance(values, dict):
            output = []
            for key, value in values.items():
                output.extend(cls._flatten_values(value))
                if isinstance(value, (str, int, float)):
                    output.append(f"{key}: {value}")
            return output
        if isinstance(values, (list, tuple, set)):
            flattened = []
            for value in values:
                flattened.extend(cls._flatten_values(value))
            return flattened
        value = str(values).strip()
        return [value] if value else []
