"""UMAP and HDBSCAN workflow for saved business semantic vectors."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from .business_aspect_labeling import BusinessAspectClusterLabeler
    from .customer_clustering import CustomerClusteringWorkflow
    from .data_processing import DataProcessor
except ImportError:  # Support direct script execution.
    from business_aspect_labeling import BusinessAspectClusterLabeler
    from customer_clustering import CustomerClusteringWorkflow
    from data_processing import DataProcessor


class BusinessClusteringWorkflow(CustomerClusteringWorkflow):
    """Cluster business vectors and write matching evaluation artifacts."""

    def run(
        self,
        embedding_path: str | Path,
        processor: DataProcessor,
        output_dir: str | Path,
    ) -> dict:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        with np.load(embedding_path, allow_pickle=False) as archive:
            business_ids = archive["business_id"].astype(str)
            vectors = archive["semantic_vector"].astype(np.float32)

        if vectors.ndim != 2 or not np.isfinite(vectors).all():
            raise ValueError("Business vectors must be a finite 2D matrix")
        if len(business_ids) != len(vectors):
            raise ValueError("The embedding archive has different business and vector counts")
        if len(vectors) < self.min_cluster_size:
            raise ValueError(
                f"Need at least {self.min_cluster_size} business vectors; found {len(vectors)}"
            )
        if len(vectors) < 3:
            raise ValueError("UMAP requires at least three business vectors")
        if self.umap_components >= vectors.shape[1]:
            raise ValueError(
                "umap_components must be smaller than the input vector dimension "
                f"({vectors.shape[1]})"
            )

        umap_class, umap_gpu = self._get_umap_class()
        self.umap_backend = "cuda" if umap_gpu else "cpu"
        neighbors = min(self.umap_n_neighbors, len(vectors) - 1)
        base_options = {
            "n_neighbors": neighbors,
            "metric": "cosine",
            "random_state": self.random_state,
        }
        cluster_options = {
            **base_options,
            "n_components": self.umap_components,
            "min_dist": 0.0,
        }
        plot_options = {**base_options, "n_components": 2, "min_dist": 0.1}
        plot_3d_options = {**base_options, "n_components": 3, "min_dist": 0.1}
        if umap_gpu:
            cluster_options["output_type"] = "numpy"
            plot_options["output_type"] = "numpy"
            plot_3d_options["output_type"] = "numpy"

        print(
            f"Reducing {vectors.shape[1]}D business vectors to "
            f"{self.umap_components}D with UMAP ({self.umap_backend})..."
        )
        reduced_vectors = np.asarray(
            umap_class(**cluster_options).fit_transform(vectors), dtype=np.float32
        )
        plot_coordinates = np.asarray(
            umap_class(**plot_options).fit_transform(vectors), dtype=np.float32
        )
        plot_coordinates_3d = np.asarray(
            umap_class(**plot_3d_options).fit_transform(vectors), dtype=np.float32
        )

        hdbscan_class, hdbscan_gpu = self._get_hdbscan_class()
        self.hdbscan_backend = "cuda" if hdbscan_gpu else "cpu"
        hdbscan_options = {
            "min_cluster_size": self.min_cluster_size,
            "min_samples": self.min_samples,
            "metric": "euclidean",
            "cluster_selection_method": "leaf",
            "cluster_selection_epsilon": 0.5,
        }
        if hdbscan_gpu:
            hdbscan_options["output_type"] = "numpy"
        else:
            hdbscan_options["core_dist_n_jobs"] = -1
        self.clusterer = hdbscan_class(**hdbscan_options)
        labels = np.asarray(self.clusterer.fit_predict(reduced_vectors), dtype=np.int32)
        probabilities = np.asarray(self.clusterer.probabilities_, dtype=np.float32)
        assignments = pd.DataFrame({
            "business_id": business_ids,
            "cluster_id": labels,
            "membership_probability": probabilities,
            "umap_x": plot_coordinates[:, 0],
            "umap_y": plot_coordinates[:, 1],
            "umap_3d_x": plot_coordinates_3d[:, 0],
            "umap_3d_y": plot_coordinates_3d[:, 1],
            "umap_3d_z": plot_coordinates_3d[:, 2],
        })

        metrics, cluster_sizes = self._evaluate(vectors, labels, probabilities)
        metrics["businesses_clustered"] = metrics.pop("customers_clustered")
        metrics["noise_business_count"] = metrics.pop("noise_customer_count")
        metrics.update({
            "input_embedding_dimension": int(vectors.shape[1]),
            "umap_clustering_dimension": self.umap_components,
            "umap_n_neighbors": neighbors,
            "umap_backend": self.umap_backend,
            "hdbscan_backend": self.hdbscan_backend,
            "semantic_coherence_definition": (
                "Mean cosine similarity of each clustered business vector to its "
                f"normalized centroid, calculated in the original {vectors.shape[1]}D space."
            ),
        })
        cluster_sizes = cluster_sizes.rename(columns={"customer_count": "business_count"})

        cluster_labels, examples = BusinessAspectClusterLabeler(
            random_state=self.random_state
        ).label_clusters(
            assignments,
            processor.iter_businesses(),
            processor.iter_reviews(),
        )
        label_by_cluster = dict(zip(
            cluster_labels["cluster_id"], cluster_labels["aspect_label"]
        ))
        assignments["aspect_label"] = assignments["cluster_id"].map(label_by_cluster)
        assignments["aspect_label"] = assignments["aspect_label"].fillna("Noise")
        cluster_sizes = cluster_sizes.merge(cluster_labels, on="cluster_id", how="left")

        assignments.to_csv(output_dir / "business_cluster_assignments.csv", index=False)
        cluster_sizes.to_csv(output_dir / "business_cluster_sizes.csv", index=False)
        cluster_labels.to_csv(output_dir / "business_cluster_labels.csv", index=False)
        with (output_dir / "business_cluster_evaluation.json").open(
            "w", encoding="utf-8"
        ) as destination:
            json.dump(metrics, destination, indent=2)
        self._write_review_examples(
            cluster_labels,
            examples,
            output_dir / "business_cluster_representative_reviews.md",
        )
        self._plot_clusters(
            plot_coordinates,
            labels,
            output_dir / "business_clusters_umap.png",
            entity_name="Business",
        )
        self._plot_clusters_3d(
            plot_coordinates_3d,
            labels,
            output_dir / "business_clusters_umap_3d.png",
            entity_name="Business",
        )
        return metrics

    @staticmethod
    def _write_review_examples(cluster_labels, examples, output_path: Path) -> None:
        with output_path.open("w", encoding="utf-8") as destination:
            destination.write("# Business cluster aspect labels and representative reviews\n\n")
            destination.write(
                "Aspect labels summarize primary categories and MISC service attributes. "
                "Review examples are sampled from businesses in each cluster and weighted "
                "toward higher HDBSCAN membership probabilities.\n\n"
            )
            for cluster in cluster_labels.itertuples(index=False):
                cluster_examples = examples.get(int(cluster.cluster_id), [])
                destination.write(
                    f"## Cluster {cluster.cluster_id}: {cluster.aspect_label}\n\n"
                    f"Businesses analyzed: {cluster.businesses_analyzed}\n\n"
                    f"Top categories: {cluster.top_categories or 'none'}\n\n"
                    f"Top MISC aspects: {cluster.top_misc_aspects or 'none'}\n\n"
                    f"Top MISC attributes: {cluster.top_misc_attributes or 'none'}\n\n"
                    f"Reviews analyzed: {cluster.reviews_analyzed}\n\n"
                )
                for index, review in enumerate(cluster_examples, start=1):
                    quoted_text = review["text"].replace("\n", "\n> ")
                    destination.write(
                        f"### Review {index}\n\n"
                        f"- Business: {review['business_name']} (`{review['business_id']}`)\n"
                        f"- Membership probability: {review['membership_probability']:.3f}\n"
                        f"- Rating: {review['rating']:g}/5\n"
                        f"- Date: {review['review_date']}\n\n"
                        f"> {quoted_text}\n\n"
                    )
