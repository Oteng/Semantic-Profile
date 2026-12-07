"""Cluster saved business vectors that include all review text."""

from __future__ import annotations

import argparse
from pathlib import Path

try:
    from .business_clustering import BusinessClusteringWorkflow
    from .data_processing import DataProcessor
except ImportError:  # Support direct script execution.
    from business_clustering import BusinessClusteringWorkflow
    from data_processing import DataProcessor


def main() -> None:
    project_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--embeddings",
        type=Path,
        default=project_root / "outputs" / "business_with_reviews"
        / "business_review_semantic_embeddings.npz",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "data",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=project_root / "outputs" / "business_with_reviews",
    )
    parser.add_argument("--min-cluster-size", type=int, default=15)
    parser.add_argument("--min-samples", type=int, default=None)
    parser.add_argument("--umap-components", type=int, default=10)
    parser.add_argument("--umap-neighbors", type=int, default=15)
    parser.add_argument("--random-state", type=int, default=42)
    args = parser.parse_args()

    if not args.embeddings.is_file():
        raise FileNotFoundError(
            f"Saved business review embeddings not found: {args.embeddings}. "
            "Run `python -m src.business_review_workflow --skip-clustering` first, "
            "or pass an existing archive with --embeddings."
        )

    metrics = BusinessClusteringWorkflow(
        min_cluster_size=args.min_cluster_size,
        min_samples=args.min_samples,
        umap_components=args.umap_components,
        umap_n_neighbors=args.umap_neighbors,
        random_state=args.random_state,
    ).run(
        embedding_path=args.embeddings,
        processor=DataProcessor(args.data_dir),
        output_dir=args.output_dir,
    )
    print("Business-with-reviews clustering evaluation:")
    for name, value in metrics.items():
        if name != "semantic_coherence_definition":
            print(f"{name}: {value}")
    print(f"\nSaved business-with-reviews artifacts to {args.output_dir}")


if __name__ == "__main__":
    main()
