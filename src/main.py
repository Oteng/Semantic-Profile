"""Process the full Alabama review file in chunks."""

from __future__ import annotations

import argparse
import platform
from pathlib import Path

try:  # Support both ``python -m src.main`` and ``python src/main.py``.
    from .data_processing import DataProcessor
    from .customer import CustomerSemanticEmbeddingBuilder
    from .customer_clustering import CustomerClusteringWorkflow
    from .compute import get_compute_device
except ImportError:  # pragma: no cover - exercised by direct script execution
    from data_processing import DataProcessor
    from customer import CustomerSemanticEmbeddingBuilder
    from customer_clustering import CustomerClusteringWorkflow
    from compute import get_compute_device


def main() -> None:
    parser = argparse.ArgumentParser(description="Process all Google Local Alabama reviews")
    parser.add_argument(
        "--chunksize",
        type=int,
        default=10000,
        help="Rows read at a time (default: 100000)",
    )
    parser.add_argument(
        "--skip-semantic-embeddings",
        action="store_true",
        help="Scan and clean all reviews without generating customer vectors",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "outputs",
        help="Directory for generated customer vectors",
    )
    parser.add_argument(
        "--min-cluster-size",
        type=int,
        default=15,
        help="Smallest customer group HDBSCAN may return (default: 15)",
    )
    parser.add_argument(
        "--min-samples",
        type=int,
        default=None,
        help="HDBSCAN density setting; defaults to --min-cluster-size",
    )
    parser.add_argument(
        "--umap-components",
        type=int,
        default=10,
        help="UMAP dimensions passed to HDBSCAN (default: 10)",
    )
    parser.add_argument(
        "--umap-neighbors",
        type=int,
        default=20,
        help="UMAP neighborhood size (default: 15)",
    )
    parser.add_argument(
        "--skip-clustering",
        action="store_true",
        help="Generate embeddings but do not run HDBSCAN afterward",
    )
    args = parser.parse_args()

    print(f"Platform: {platform.system()} ({platform.machine()})")
    try:
        device = get_compute_device()
    except ImportError:
        device = "unavailable (PyTorch is not installed)"
    print(f"Compute device: {device}")

    processor = DataProcessor()
    total_reviews = 0

    def review_chunks():
        nonlocal total_reviews
        for chunk_number, reviews in enumerate(
            processor.iter_reviews(chunksize=args.chunksize), start=1
        ):
            total_reviews += len(reviews)
            print(f"Read chunk {chunk_number:,}: {len(reviews):,} valid reviews")
            yield reviews

    if not args.skip_semantic_embeddings:
        embeddings = CustomerSemanticEmbeddingBuilder().build_from_chunks(review_chunks())
        args.output_dir.mkdir(parents=True, exist_ok=True)
        output_path = args.output_dir / "customer_semantic_embeddings.npz"
        import numpy as np

        vectors = (
            np.stack(embeddings["semantic_vector"].to_numpy())
            if not embeddings.empty
            else np.empty((0, CustomerSemanticEmbeddingBuilder.EMBEDDING_DIMENSION), dtype=np.float32)
        )
        np.savez_compressed(
            output_path,
            user_id=embeddings["user_id"].to_numpy(dtype=str),
            review_count=embeddings["review_count"].to_numpy(dtype="int32"),
            semantic_vector=vectors,
        )
        print(f"Saved {len(embeddings):,} customer vectors to {output_path}")

        if not args.skip_clustering:
            print("\nClustering customer vectors with HDBSCAN...")
            metrics = CustomerClusteringWorkflow(
                min_cluster_size=args.min_cluster_size,
                min_samples=args.min_samples,
                umap_components=args.umap_components,
                umap_n_neighbors=args.umap_neighbors,
            ).run(output_path, processor, args.output_dir)
            print("\nHDBSCAN evaluation:")
            for metric, value in metrics.items():
                if metric != "semantic_coherence_definition":
                    print(f"{metric}: {value}")
            print(
                "\nCluster assignments, cluster sizes, evaluation metrics, and "
                "aspect labels, plot, and representative reviews are saved under "
                f"{args.output_dir}"
            )
    else:
        for _ in review_chunks():
            pass

    print(f"Total valid reviews processed: {total_reviews:,}")


if __name__ == "__main__":
    main()
