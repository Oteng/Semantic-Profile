"""Reduce and cluster customer semantic vectors, then evaluate the results."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from hdbscan import HDBSCAN

try:
    from .aspect_labeling import AspectBasedClusterLabeler
    from .data_processing import DataProcessor
except ImportError:  # Support ``python src/main.py`` from the project root.
    from aspect_labeling import AspectBasedClusterLabeler
    from data_processing import DataProcessor


class CustomerClusteringWorkflow:
    """UMAP-reduce customer vectors, cluster with HDBSCAN, and label clusters."""

    def __init__(
        self,
        min_cluster_size: int = 15,
        min_samples: int | None = None,
        umap_components: int = 10,
        umap_n_neighbors: int = 15,
        random_state: int = 42,
    ) -> None:
        if min_cluster_size < 2:
            raise ValueError("min_cluster_size must be at least 2")
        if min_samples is not None and min_samples < 1:
            raise ValueError("min_samples must be positive when provided")
        if umap_components < 2:
            raise ValueError("umap_components must be at least 2")
        if umap_n_neighbors < 2:
            raise ValueError("umap_n_neighbors must be at least 2")
        self.min_cluster_size = min_cluster_size
        self.min_samples = min_samples
        self.umap_components = umap_components
        self.umap_n_neighbors = umap_n_neighbors
        self.random_state = random_state
        self.clusterer = None
        self.hdbscan_backend = "cpu"
        self.umap_backend = "cpu"

    def run(
        self,
        embedding_path: str | Path,
        processor: DataProcessor,
        output_dir: str | Path,
    ) -> dict:
        """Run the clustering stage and save all evaluation artifacts."""
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        with np.load(embedding_path, allow_pickle=False) as archive:
            user_ids = archive["user_id"].astype(str)
            vectors = archive["semantic_vector"].astype(np.float32)

        if vectors.ndim != 2 or not np.isfinite(vectors).all():
            raise ValueError("Customer vectors must be a finite 2D matrix")
        if len(user_ids) != len(vectors):
            raise ValueError("The embedding archive has different user and vector counts")
        if len(vectors) < self.min_cluster_size:
            raise ValueError(
                f"Need at least {self.min_cluster_size} customer vectors; found {len(vectors)}"
            )
        if len(vectors) < 3:
            raise ValueError("UMAP requires at least three customer vectors")
        if self.umap_components >= vectors.shape[1]:
            raise ValueError(
                "umap_components must be smaller than the input vector dimension "
                f"({vectors.shape[1]})"
            )

        umap_class, umap_gpu = self._get_umap_class()
        self.umap_backend = "cuda" if umap_gpu else "cpu"
        n_neighbors = min(self.umap_n_neighbors, len(vectors) - 1)
        base_options = {
            "n_neighbors": n_neighbors,
            "metric": "cosine",
            "random_state": self.random_state,
        }
        clustering_options = {
            **base_options,
            "n_components": self.umap_components,
            "min_dist": 0.0,
        }
        plotting_options = {
            **base_options,
            "n_components": 2,
            "min_dist": 0.1,
        }
        plotting_3d_options = {
            **base_options,
            "n_components": 3,
            "min_dist": 0.1,
        }
        if umap_gpu:
            clustering_options["output_type"] = "numpy"
            plotting_options["output_type"] = "numpy"
            plotting_3d_options["output_type"] = "numpy"

        print(
            f"Reducing {vectors.shape[1]}D customer vectors to "
            f"{self.umap_components}D for HDBSCAN with UMAP ({self.umap_backend})..."
        )
        reduced_vectors = np.asarray(
            umap_class(**clustering_options).fit_transform(vectors), dtype=np.float32
        )
        plot_coordinates = np.asarray(
            umap_class(**plotting_options).fit_transform(vectors), dtype=np.float32
        )
        plot_coordinates_3d = np.asarray(
            umap_class(**plotting_3d_options).fit_transform(vectors), dtype=np.float32
        )

        hdbscan_class, hdbscan_gpu = self._get_hdbscan_class()
        self.hdbscan_backend = "cuda" if hdbscan_gpu else "cpu"
        hdbscan_options = {
            "min_cluster_size": self.min_cluster_size,
            "min_samples": self.min_samples,
            "metric": "euclidean",
            "cluster_selection_method": "leaf",
            "cluster_selection_epsilon": 0.5
        }
        if hdbscan_gpu:
            hdbscan_options["output_type"] = "numpy"
        else:
            hdbscan_options["core_dist_n_jobs"] = -1
        self.clusterer = hdbscan_class(**hdbscan_options)
        labels = np.asarray(self.clusterer.fit_predict(reduced_vectors), dtype=np.int32)
        probabilities = np.asarray(self.clusterer.probabilities_, dtype=np.float32)

        assignments = pd.DataFrame({
            "user_id": user_ids,
            "cluster_id": labels,
            "membership_probability": probabilities,
            "umap_x": plot_coordinates[:, 0],
            "umap_y": plot_coordinates[:, 1],
            "umap_3d_x": plot_coordinates_3d[:, 0],
            "umap_3d_y": plot_coordinates_3d[:, 1],
            "umap_3d_z": plot_coordinates_3d[:, 2],
        })
        metrics, cluster_sizes = self._evaluate(vectors, labels, probabilities)
        metrics.update({
            "input_embedding_dimension": int(vectors.shape[1]),
            "umap_clustering_dimension": self.umap_components,
            "umap_n_neighbors": n_neighbors,
            "umap_backend": self.umap_backend,
            "hdbscan_backend": self.hdbscan_backend,
        })

        labels_frame, examples = AspectBasedClusterLabeler(
            random_state=self.random_state
        ).label_clusters(assignments, processor.iter_reviews())
        label_by_cluster = dict(zip(labels_frame["cluster_id"], labels_frame["aspect_label"]))
        assignments["aspect_label"] = assignments["cluster_id"].map(label_by_cluster)
        assignments["aspect_label"] = assignments["aspect_label"].fillna("Noise")
        cluster_sizes = cluster_sizes.merge(labels_frame, on="cluster_id", how="left")

        assignments.to_csv(output_dir / "customer_cluster_assignments.csv", index=False)
        cluster_sizes.to_csv(output_dir / "customer_cluster_sizes.csv", index=False)
        labels_frame.to_csv(output_dir / "customer_cluster_labels.csv", index=False)
        with (output_dir / "customer_cluster_evaluation.json").open(
            "w", encoding="utf-8"
        ) as destination:
            json.dump(metrics, destination, indent=2)
        self._write_representative_reviews(
            labels_frame,
            examples,
            output_dir / "cluster_representative_reviews.md",
        )
        self._plot_clusters(
            plot_coordinates,
            labels,
            output_dir / "customer_clusters_umap.png",
        )
        self._plot_clusters_3d(
            plot_coordinates_3d,
            labels,
            output_dir / "customer_clusters_umap_3d.png",
        )
        return metrics

    @staticmethod
    def _get_umap_class():
        try:
            import torch

            if torch.cuda.is_available():
                try:
                    from cuml.manifold import UMAP as CudaUMAP

                    return CudaUMAP, True
                except ImportError:
                    pass
        except ImportError:
            pass
        from umap import UMAP

        return UMAP, False

    @staticmethod
    def _get_hdbscan_class():
        try:
            import torch

            if torch.cuda.is_available():
                try:
                    from cuml.cluster import HDBSCAN as CudaHDBSCAN

                    return CudaHDBSCAN, True
                except ImportError:
                    pass
        except ImportError:
            pass
        return HDBSCAN, False

    def _evaluate(self, vectors, labels, probabilities):
        cluster_ids = sorted(int(label) for label in np.unique(labels) if label >= 0)
        clustered = labels >= 0
        cluster_rows = []
        all_coherences = []

        for cluster_id in cluster_ids:
            mask = labels == cluster_id
            cluster_vectors = vectors[mask]
            centroid = cluster_vectors.mean(axis=0)
            centroid_norm = np.linalg.norm(centroid)
            if centroid_norm:
                centroid /= centroid_norm
                coherence = np.clip(cluster_vectors @ centroid, -1.0, 1.0)
                mean_coherence = float(coherence.mean())
                all_coherences.extend(coherence.tolist())
            else:
                mean_coherence = None
            cluster_rows.append({
                "cluster_id": cluster_id,
                "customer_count": int(mask.sum()),
                "mean_membership_probability": float(probabilities[mask].mean()),
                "mean_semantic_coherence": mean_coherence,
            })

        sizes = pd.DataFrame.from_records(cluster_rows, columns=[
            "cluster_id", "customer_count", "mean_membership_probability",
            "mean_semantic_coherence",
        ])
        size_values = sizes["customer_count"].to_numpy(dtype=np.int64)
        persistence = np.asarray(self.clusterer.cluster_persistence_, dtype=np.float32)
        metrics = {
            "min_cluster_size": self.min_cluster_size,
            "min_samples": self.min_samples or self.min_cluster_size,
            "customers_clustered": int(len(labels)),
            "clusters_found": len(cluster_ids),
            "noise_customer_count": int((~clustered).sum()),
            "noise_ratio": float((~clustered).mean()) if len(labels) else 0.0,
            "mean_cluster_persistence": float(persistence.mean()) if persistence.size else None,
            "membership_probabilities": {
                "mean_all_customers": float(probabilities.mean()),
                "mean_clustered_customers": (
                    float(probabilities[clustered].mean()) if clustered.any() else None
                ),
                "median_all_customers": float(np.median(probabilities)),
                "quantiles_all_customers": {
                    str(q): float(np.quantile(probabilities, q))
                    for q in (0.25, 0.5, 0.75, 0.9)
                },
            },
            "cluster_size_distribution": {
                "min": int(size_values.min()) if size_values.size else 0,
                "median": float(np.median(size_values)) if size_values.size else 0.0,
                "mean": float(size_values.mean()) if size_values.size else 0.0,
                "max": int(size_values.max()) if size_values.size else 0,
            },
            "mean_semantic_coherence": (
                float(np.mean(all_coherences)) if all_coherences else None
            ),
            "semantic_coherence_definition": (
                "Mean cosine similarity of each clustered customer vector to its "
                "normalized centroid, calculated in the original 256D space."
            ),
            "distance_metric": "euclidean on UMAP-reduced vectors",
        }
        return metrics, sizes

    @staticmethod
    def _write_representative_reviews(labels_frame, examples, output_path: Path) -> None:
        with output_path.open("w", encoding="utf-8") as destination:
            destination.write("# Aspect labels and representative reviews by cluster\n\n")
            destination.write(
                "Aspect sentiment is inferred from review ratings. Review examples "
                "are weighted toward customers with higher membership probabilities.\n\n"
            )
            for cluster in labels_frame.itertuples(index=False):
                cluster_examples = examples.get(int(cluster.cluster_id), [])
                destination.write(
                    f"## Cluster {cluster.cluster_id}: {cluster.aspect_label}\n\n"
                    f"Reviews analyzed: {cluster.reviews_analyzed}\n\n"
                    f"Top aspects: {cluster.top_aspects or 'none detected'}\n\n"
                )
                for index, review in enumerate(cluster_examples, start=1):
                    quoted_text = review["text"].replace("\n", "\n> ")
                    destination.write(
                        f"### Review {index}\n\n"
                        f"- Customer: `{review['user_id']}`\n"
                        f"- Membership probability: {review['membership_probability']:.3f}\n"
                        f"- Rating: {review['rating']:g}/5\n"
                        f"- Date: {review['review_date']}\n"
                        f"- Business: `{review['business_id']}`\n\n"
                        f"> {quoted_text}\n\n"
                    )

    @staticmethod
    def _plot_clusters(coordinates, labels, output_path: Path, entity_name: str = "Customer") -> None:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        figure, axis = plt.subplots(figsize=(13, 9), constrained_layout=True)
        noise = labels == -1
        if noise.any():
            axis.scatter(
                coordinates[noise, 0], coordinates[noise, 1],
                c="#b8b8b8", s=5, alpha=0.35, label="Noise", rasterized=True,
            )
        clustered = ~noise
        if clustered.any():
            points = axis.scatter(
                coordinates[clustered, 0], coordinates[clustered, 1],
                c=labels[clustered], cmap="turbo", s=7, alpha=0.7, rasterized=True,
            )
            figure.colorbar(points, ax=axis, label="HDBSCAN cluster ID")
        axis.set(
            title=f"{entity_name} semantic clusters (2D UMAP)",
            xlabel="UMAP 1",
            ylabel="UMAP 2",
        )
        axis.legend(loc="best", markerscale=2)
        figure.savefig(output_path, dpi=200)
        plt.close(figure)

    @staticmethod
    def _plot_clusters_3d(
        coordinates, labels, output_path: Path, entity_name: str = "Customer"
    ) -> None:
        """Save a 3D UMAP scatter plot colored by HDBSCAN cluster."""
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        figure = plt.figure(figsize=(13, 10), constrained_layout=True)
        axis = figure.add_subplot(111, projection="3d")
        noise = labels == -1
        if noise.any():
            axis.scatter(
                coordinates[noise, 0],
                coordinates[noise, 1],
                coordinates[noise, 2],
                c="#b8b8b8",
                s=5,
                alpha=0.25,
                label="Noise",
                rasterized=True,
            )
        clustered = ~noise
        if clustered.any():
            points = axis.scatter(
                coordinates[clustered, 0],
                coordinates[clustered, 1],
                coordinates[clustered, 2],
                c=labels[clustered],
                cmap="turbo",
                s=7,
                alpha=0.7,
                rasterized=True,
            )
            figure.colorbar(points, ax=axis, label="HDBSCAN cluster ID", pad=0.1)
        axis.set_title(f"{entity_name} semantic clusters (3D UMAP)")
        axis.set_xlabel("UMAP 1")
        axis.set_ylabel("UMAP 2")
        axis.set_zlabel("UMAP 3")
        if noise.any():
            axis.legend(loc="best", markerscale=2)
        figure.savefig(output_path, dpi=200)
        plt.close(figure)
