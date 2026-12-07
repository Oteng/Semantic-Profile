"""Explainable aspect-based names and review examples for customer clusters."""

from __future__ import annotations

import heapq
import re
from collections import Counter, defaultdict

import numpy as np
import pandas as pd


class AspectBasedClusterLabeler:
    """Summarize common review aspects and their rating sentiment per cluster."""

    ASPECT_KEYWORDS = {
        "Customer service": (
            "service", "staff", "employee", "employees", "owner", "friendly",
            "helpful", "rude", "attentive", "customer service",
        ),
        "Price and value": (
            "price", "prices", "pricing", "cost", "expensive", "cheap",
            "affordable", "worth", "value",
        ),
        "Product or service quality": (
            "quality", "well made", "broken", "defective", "reliable", "repair",
            "craftsmanship", "workmanship",
        ),
        "Selection and availability": (
            "selection", "variety", "options", "inventory", "in stock", "available",
            "sold out", "products",
        ),
        "Staff knowledge": (
            "knowledgeable", "expert", "professional", "experienced", "knows",
            "expertise", "skilled",
        ),
        "Wait time and speed": (
            "wait", "waiting", "waited", "slow", "quick", "quickly", "fast", "line",
        ),
        "Cleanliness and atmosphere": (
            "clean", "dirty", "organized", "atmosphere", "ambience", "comfortable",
            "welcoming", "environment",
        ),
        "Convenience and access": (
            "location", "parking", "convenient", "accessible", "hours", "delivery",
            "pickup", "easy to find",
        ),
        "Food and taste": (
            "food", "meal", "delicious", "taste", "flavor", "menu", "fresh", "portion",
        ),
        "Communication": (
            "communication", "response", "responsive", "called", "phone", "message",
            "texted", "follow up",
        ),
    }

    STOP_WORDS = {
        "about", "after", "again", "also", "always", "and", "are", "been", "but",
        "can", "did", "does", "for", "from", "get", "got", "had", "has", "have",
        "here", "how", "into", "its", "just", "like", "more", "much", "not", "our",
        "out", "really", "she", "shop", "that", "their", "them", "there",
        "they", "this", "very", "was", "were", "what", "when", "where", "which",
        "who", "will", "with", "would", "you", "your", "business", "place", "store",
    }

    def __init__(self, reviews_per_cluster: int = 5, random_state: int = 42) -> None:
        if reviews_per_cluster < 1:
            raise ValueError("reviews_per_cluster must be positive")
        self.reviews_per_cluster = reviews_per_cluster
        self.random_state = random_state
        self._patterns = {
            aspect: tuple(
                re.compile(r"(?<!\w)" + re.escape(term) + r"(?!\w)")
                for term in terms
            )
            for aspect, terms in self.ASPECT_KEYWORDS.items()
        }

    def label_clusters(
        self,
        assignments: pd.DataFrame,
        review_chunks,
    ) -> tuple[pd.DataFrame, dict[int, list[dict]]]:
        """Label clusters from review aspects and collect random core examples."""
        required = {"user_id", "cluster_id", "membership_probability"}
        missing = required.difference(assignments.columns)
        if missing:
            raise ValueError(f"Assignments are missing required columns: {sorted(missing)}")

        cluster_by_user = dict(zip(
            assignments["user_id"].astype(str), assignments["cluster_id"].astype(int)
        ))
        probability_by_user = dict(zip(
            assignments["user_id"].astype(str),
            assignments["membership_probability"].astype(float),
        ))
        aspect_counts = defaultdict(Counter)
        sentiment_counts = defaultdict(lambda: defaultdict(Counter))
        term_counts = defaultdict(Counter)
        review_counts = Counter()
        reservoirs: dict[int, list[tuple[float, int, dict]]] = {}
        rng = np.random.default_rng(self.random_state)
        serial = 0

        for chunk in review_chunks:
            relevant = chunk[chunk["user_id"].astype(str).isin(cluster_by_user)]
            relevant = relevant[relevant["text"].str.len() > 0]
            for review in relevant.itertuples(index=False):
                user_id = str(review.user_id)
                cluster_id = int(cluster_by_user[user_id])
                if cluster_id < 0:
                    continue
                text = str(review.text)
                lowered = text.casefold()
                rating = float(review.rating)
                review_counts[cluster_id] += 1

                for aspect, patterns in self._patterns.items():
                    if any(pattern.search(lowered) for pattern in patterns):
                        aspect_counts[cluster_id][aspect] += 1
                        sentiment = (
                            "positive" if rating >= 4 else
                            "negative" if rating <= 2 else "neutral"
                        )
                        sentiment_counts[cluster_id][aspect][sentiment] += 1

                terms = re.findall(r"[a-z]{3,}", lowered)
                term_counts[cluster_id].update(
                    term for term in terms if term not in self.STOP_WORDS
                )

                # Weighted reservoir sampling keeps five examples per cluster,
                # favoring reviews from customers with confident assignments.
                weight = max(probability_by_user[user_id], 1e-8)
                key = float(rng.random() ** (1.0 / weight))
                example = {
                    "user_id": user_id,
                    "membership_probability": probability_by_user[user_id],
                    "business_id": str(review.gmap_id),
                    "rating": rating,
                    "review_date": review.review_datetime.strftime("%Y-%m-%d"),
                    "text": text,
                }
                heap = reservoirs.setdefault(cluster_id, [])
                serial += 1
                candidate = (key, serial, example)
                if len(heap) < self.reviews_per_cluster:
                    heapq.heappush(heap, candidate)
                elif key > heap[0][0]:
                    heapq.heapreplace(heap, candidate)

        labels = []
        cluster_ids = sorted(
            int(label) for label in assignments["cluster_id"].unique() if label >= 0
        )
        for cluster_id in cluster_ids:
            review_total = review_counts[cluster_id]
            ranked_aspects = aspect_counts[cluster_id].most_common(3)
            aspect_labels = []
            for aspect, count in ranked_aspects:
                aspect_sentiment = sentiment_counts[cluster_id][aspect]
                positive_share = aspect_sentiment["positive"] / count
                negative_share = aspect_sentiment["negative"] / count
                if positive_share >= 0.65:
                    tone = "mostly positive"
                elif negative_share >= 0.65:
                    tone = "mostly negative"
                else:
                    tone = "mixed sentiment"
                aspect_labels.append(f"{aspect} ({tone})")

            if aspect_labels:
                cluster_label = "; ".join(aspect_labels[:2])
            else:
                fallback_terms = [
                    term for term, _ in term_counts[cluster_id].most_common(3)
                ]
                cluster_label = (
                    "Review themes: " + ", ".join(fallback_terms)
                    if fallback_terms else "No review text available"
                )

            labels.append({
                "cluster_id": cluster_id,
                "aspect_label": cluster_label,
                "reviews_analyzed": int(review_total),
                "top_aspects": "; ".join(
                    f"{aspect} ({count}; {count / review_total:.1%})"
                    for aspect, count in ranked_aspects
                ) if review_total else "",
            })

        examples = {
            cluster_id: [item[2] for item in sorted(
                cluster_heap, key=lambda item: item[0], reverse=True
            )]
            for cluster_id, cluster_heap in reservoirs.items()
        }
        return pd.DataFrame.from_records(labels, columns=[
            "cluster_id", "aspect_label", "reviews_analyzed", "top_aspects",
        ]), examples
