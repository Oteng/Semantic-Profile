# Google Local review analysis

See [PROJECT_ARCHITECTURE.md](PROJECT_ARCHITECTURE.md) for a diagram of the
customer and business workflows and their output artifacts.

The project processes the full Alabama review file in chunks. The review data is
newline-delimited JSON under `src/data/`.

## Environment

Use Python 3.10 or newer, then install the project dependencies in a virtual
environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

PyTorch device selection prefers CUDA (Linux), then MPS (Apple Silicon), then
CPU. PyTorch is not installed in the environment inspected when this project
was initialized; install the requirements before running the program.

## Run

From the project root, generate customer vectors using all valid reviews:

```bash
python -m src.main
```

After embedding, the command reduces the vectors with UMAP, runs HDBSCAN, and
writes 2D and 3D cluster plots, evaluation summaries, aspect labels, and five random
representative reviews per cluster under `outputs/`. Tune HDBSCAN with
`--min-cluster-size` and `--min-samples`; tune UMAP with `--umap-components` and
`--umap-neighbors`. Use `--skip-clustering` to generate embeddings only.
On NVIDIA CUDA systems, it uses cuML HDBSCAN when RAPIDS cuML is installed;
otherwise it uses the portable CPU HDBSCAN implementation. The CPU package is
installed from `requirements.txt` on both Mac and Linux. UMAP also uses cuML
when available with CUDA; otherwise it uses `umap-learn` on the CPU. Apple MPS
accelerates the embedding model, while UMAP and HDBSCAN use CPU on Mac.

To rerun clustering with saved embeddings and different settings without
recomputing embeddings:

```bash
python -m src.cluster_customers --umap-components 10 --min-cluster-size 15
```

This standalone command reads `outputs/customer_semantic_embeddings.npz` and
does not run or import the semantic embedding builder. Use `--embeddings` to
select another saved archive.

To scan and clean all reviews without downloading or running the embedding model:

```bash
python -m src.main --skip-semantic-embeddings
```

`DataProcessor` reads reviews in chunks and cleans ratings and timestamps.
The `--chunksize` option controls how many rows are read at a time.

`CustomerSemanticEmbeddingBuilder` uses Nomic Embed Text v1.5 with the
`clustering:` task prefix. It normalizes each 256-dimensional review embedding,
averages those vectors by customer, and L2-normalizes each customer average.
The first use downloads the model from Hugging Face. The builder uses the
Transformers native Nomic implementation; compatible versions are constrained
in `requirements.txt` to avoid loading the older custom code.

The vectors are saved under `outputs/` by default. Since the full file is
processed, customers with reviews in multiple chunks still receive a single
average vector weighted by their number of reviews.

The saved `.npz` archive contains `user_id`, `review_count`, and a
`semantic_vector` matrix with shape `(number_of_customers, 256)`. Only review
text contributes to these semantic vectors; ratings, business IDs, and review
times remain available as separate features for later modeling.

The clustering workflow reports mean cluster persistence, membership
probability summaries, noise ratio, number of clusters, cluster-size
distribution, and semantic coherence. Semantic coherence is measured in the
original 256D space as the mean cosine similarity of each clustered customer
vector to its cluster centroid. Cluster names come from a transparent aspect
keyword pass over customer reviews, with rating-based positive, negative, or
mixed sentiment. Manual review examples are weighted toward customers with
higher HDBSCAN membership probabilities.

Outputs are `customer_cluster_assignments.csv`, `customer_cluster_sizes.csv`,
`customer_cluster_labels.csv`, `customer_cluster_evaluation.json`,
`customer_clusters_umap.png`, `customer_clusters_umap_3d.png`, and
`cluster_representative_reviews.md`.

## Business semantic profiles and clusters

The business workflow builds each business vector from its first `category`
entry and its `MISC` service attributes, then uses the same Nomic model,
dimensionality reduction, HDBSCAN evaluation, and review sampling workflow:

```bash
python -m src.business_workflow
```

This creates `outputs/business_semantic_embeddings.npz` and then writes business
cluster assignments, cluster sizes, aspect labels, evaluation metrics, 2D and
3D UMAP plots, and representative reviews. Aspect labels summarize each
cluster's common primary categories and MISC service attributes. To rerun only
the clustering stage from saved vectors, use:

```bash
python -m src.cluster_businesses --umap-components 10 --min-cluster-size 15
```

## Business profiles including all reviews

A second, independent business workflow creates a new profile from
`Bb = (Cb, Mb, Rb)`. It embeds every review text separately and averages those
review vectors per business. It then combines that review profile equally with
the category-and-MISC profile and normalizes the resulting vector. This keeps
long review histories from truncating the metadata or giving businesses with
more reviews a larger vector magnitude.

Run the complete business-with-reviews workflow with:

```bash
python -m src.business_review_workflow
```

By default, its embeddings and matching cluster artifacts are saved in
`outputs/business_with_reviews/`. It produces the same evaluation files, 2D
and 3D UMAP plots, aspect labels, and five representative reviews per cluster
as the category-and-MISC-only workflow. To rerun only clustering from the saved
combined vectors:

```bash
python -m src.cluster_business_reviews
```

## Stage 3 recommendation evaluation diagrams

After generating the Stage 1 and Stage 2 cluster artifacts, run
`python -m src.evaluate_stage_3`. The evaluation also saves three plots under
`outputs/stage3_eval/`: top-K HR/NDCG model comparisons, a ranking-metrics
heatmap, and an explanation coverage/faithfulness chart. Their filenames are
recorded in `stage3_results.json`.

## Stage 1 and Stage 2 evaluation diagrams

Run `python -m src.evaluate_stages_1_and_2` after the customer and business
cluster artifacts have been generated. Alongside the CSV matrices and JSON
summary, it saves four PNG diagrams under `outputs/stage1_stage2_eval/`:

- `stage1_stage2_pmi_heatmaps.png` compares customer-to-business cluster PMI.
- `business_cluster_reallocation_heatmap.png` shows business movement between
  metadata-only and review-enriched clusters, with ARI and NMI in the title.
- `stage1_stage2_association_metrics.png` compares Cramér's V, positive PMI,
  and controlled PMI odds ratios with 95% confidence intervals.
- `cluster_coherence_coverage_comparison.png` compares semantic coherence,
  cluster coverage, and membership probabilities across the three profiles.
