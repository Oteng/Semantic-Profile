"""Generate business semantic vectors and run their clustering workflow."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

try:
    from .business import BusinessSemanticEmbeddingBuilder
    from .business_clustering import BusinessClusteringWorkflow
    from .data_processing import DataProcessor
except ImportError:  # Support direct script execution.
    from business import BusinessSemanticEmbeddingBuilder
    from business_clustering import BusinessClusteringWorkflow
    from data_processing import DataProcessor


def main() -> None:
    project_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parent / "data")
    parser.add_argument("--output-dir", type=Path, default=project_root / "outputs")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--min-cluster-size", type=int, default=15)
    parser.add_argument("--min-samples", type=int, default=None)
    parser.add_argument("--umap-components", type=int, default=10)
    parser.add_argument("--umap-neighbors", type=int, default=15)
    parser.add_argument("--skip-clustering", action="store_true")
    args = parser.parse_args()

    processor = DataProcessor(args.data_dir)
    print("Embedding every business from its primary category and MISC attributes...")
    businesses = BusinessSemanticEmbeddingBuilder(batch_size=args.batch_size).build_from_records(
        processor.iter_businesses()
    )
    if businesses.empty:
        raise ValueError(f"No business records with gmap_id found in {processor.business_path}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    embeddings_path = args.output_dir / "business_semantic_embeddings.npz"
    vectors = np.stack(businesses["semantic_vector"].to_numpy())
    np.savez_compressed(
        embeddings_path,
        business_id=businesses["business_id"].to_numpy(dtype=str),
        business_name=businesses["business_name"].to_numpy(dtype=str),
        main_category=businesses["main_category"].to_numpy(dtype=str),
        misc_attributes=businesses["misc_attributes"].to_numpy(dtype=str),
        semantic_vector=vectors,
    )
    print(f"Saved {len(businesses):,} business vectors to {embeddings_path}")

    if not args.skip_clustering:
        metrics = BusinessClusteringWorkflow(
            min_cluster_size=args.min_cluster_size,
            min_samples=args.min_samples,
            umap_components=args.umap_components,
            umap_n_neighbors=args.umap_neighbors,
        ).run(embeddings_path, processor, args.output_dir)
        print("Business clustering evaluation:")
        for name, value in metrics.items():
            if name != "semantic_coherence_definition":
                print(f"{name}: {value}")
        print(f"\nSaved business clustering artifacts to {args.output_dir}")


if __name__ == "__main__":
    main()
