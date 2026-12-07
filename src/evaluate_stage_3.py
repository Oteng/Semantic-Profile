"""Evaluate Stage 3: Explainable Cluster-Aligned Local Venue Recommendation."""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from src.aspect_labeling import AspectBasedClusterLabeler
    from src.data_processing import DataProcessor
except ImportError:
    from aspect_labeling import AspectBasedClusterLabeler
    from data_processing import DataProcessor


def build_aspect_patterns() -> dict[str, tuple[re.Pattern, ...]]:
    """Compile regex patterns from the 10-dimension aspect taxonomy."""
    return {
        aspect: tuple(
            re.compile(r"(?<!\w)" + re.escape(term) + r"(?!\w)")
            for term in terms
        )
        for aspect, terms in AspectBasedClusterLabeler.ASPECT_KEYWORDS.items()
    }


def extract_review_aspects(text: str, patterns: dict[str, tuple[re.Pattern, ...]]) -> set[str]:
    """Identify which aspects from the taxonomy are mentioned in a review text."""
    lowered = text.casefold()
    return {
        aspect
        for aspect, regex_list in patterns.items()
        if any(rx.search(lowered) for rx in regex_list)
    }


def parse_top_aspects(top_aspects_str: str) -> list[str]:
    """Parse aspect names from 'Aspect A (count; pct%); Aspect B (...)' strings."""
    if not isinstance(top_aspects_str, str) or not top_aspects_str.strip():
        return []
    aspects = []
    for part in top_aspects_str.split(";"):
        name = part.split("(")[0].strip()
        if name:
            aspects.append(name)
    return aspects


def compute_pmi_normalized(
    train_pos: pd.DataFrame,
    cust_col: str = "cust_cluster",
    bus_col: str = "bus_cluster",
) -> tuple[dict[tuple[int, int], float], float]:
    """Compute min-max normalized PMI lookup strictly from training interactions."""
    valid = train_pos[(train_pos[cust_col] >= 0) & (train_pos[bus_col] >= 0)]
    contingency = pd.crosstab(valid[cust_col], valid[bus_col])
    n_total = float(contingency.to_numpy().sum())
    if n_total <= 0 or contingency.empty:
        return {}, 0.5

    joint_prob = contingency / n_total
    p_c = joint_prob.sum(axis=1).to_numpy()[:, None]
    p_b = joint_prob.sum(axis=0).to_numpy()[None, :]
    expected_prob = p_c @ p_b

    with np.errstate(divide="ignore", invalid="ignore"):
        pmi_mat = np.log2(np.where(joint_prob > 0, joint_prob / expected_prob, np.nan))

    finite_vals = pmi_mat[np.isfinite(pmi_mat)]
    if len(finite_vals) == 0:
        return {}, 0.5

    pmi_min = float(np.min(finite_vals))
    pmi_max = float(np.max(finite_vals))
    denom = pmi_max - pmi_min if pmi_max > pmi_min else 1.0

    norm_pmi = (pmi_mat - pmi_min) / denom
    # Default neutral score for unseen cluster pairs (corresponding to PMI = 0)
    neutral_score = float(np.clip((0.0 - pmi_min) / denom, 0.0, 1.0))

    lookup: dict[tuple[int, int], float] = {}
    for r_idx, c_id in enumerate(contingency.index):
        for col_idx, b_id in enumerate(contingency.columns):
            val = norm_pmi[r_idx, col_idx]
            lookup[(int(c_id), int(b_id))] = float(val) if np.isfinite(val) else neutral_score

    return lookup, neutral_score


def compute_ranking_metrics(ranks: list[int], ks: list[int]) -> dict[str, float]:
    """Compute HR@K, NDCG@K, and MRR from 1-based target item ranks."""
    n = len(ranks)
    if n == 0:
        return {}
    metrics: dict[str, float] = {}
    for k in ks:
        hits = [1.0 if r <= k else 0.0 for r in ranks]
        ndcgs = [1.0 / math.log2(r + 1) if r <= k else 0.0 for r in ranks]
        metrics[f"HR@{k}"] = float(np.mean(hits))
        metrics[f"NDCG@{k}"] = float(np.mean(ndcgs))
    metrics["MRR"] = float(np.mean([1.0 / r for r in ranks]))
    return metrics


def generate_explanation(
    user_cluster: int,
    bus_cluster: int,
    bus_name: str,
    user_cluster_aspects: list[str],
    bus_cluster_aspects: list[str],
    bus_meta_row: dict,
) -> tuple[str, list[str]]:
    """Build a structured explanation intersecting user and business cluster profiles."""
    shared_aspects = [a for a in user_cluster_aspects if a in bus_cluster_aspects]
    cited_aspects = shared_aspects if shared_aspects else user_cluster_aspects[:2]

    cat = bus_meta_row.get("top_categories", "local venue")
    misc = bus_meta_row.get("top_misc_attributes", "")
    aspect_phrase = ", ".join(a.lower() for a in cited_aspects) if cited_aspects else "overall experience"

    explanation = (
        f"Recommended {bus_name} (Cluster B'_{bus_cluster}: {cat}) because patrons in your "
        f"preference group (Cluster C_{user_cluster}) prioritize {aspect_phrase}"
    )
    if misc:
        explanation += f", and this venue group is recognized for {misc}."
    else:
        explanation += "."
    return explanation, cited_aspects


def save_stage3_diagrams(
    ranking_df: pd.DataFrame,
    explanation_metrics: dict[str, float],
    eval_dir: Path,
    ks: list[int],
) -> list[str]:
    """Plot top-K ranking comparisons and explanation-quality scores."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    filenames = [
        "stage3_ranking_comparison.png",
        "stage3_ranking_metrics_heatmap.png",
        "stage3_explanation_quality.png",
    ]
    proposed_name = next(
        (name for name in ranking_df["model"] if name.startswith("Proposed_Cluster_Aligned")),
        None,
    )

    # Compare hit rate and ranking position quality for each model across K.
    figure, axes = plt.subplots(1, 2, figsize=(16, 6), constrained_layout=True)
    model_names = ranking_df["model"].tolist()
    colors = plt.get_cmap("tab10")
    for index, row in ranking_df.iterrows():
        color = "#E45756" if row["model"] == proposed_name else colors(index % 10)
        width = 2.8 if row["model"] == proposed_name else 1.5
        marker_size = 7 if row["model"] == proposed_name else 5
        short_name = str(row["model"]).replace("_", " ")
        for axis, metric_name, title in [
            (axes[0], "HR", "Hit Rate"),
            (axes[1], "NDCG", "Normalized Discounted Cumulative Gain"),
        ]:
            values = [row.get(f"{metric_name}@{k}", np.nan) for k in ks]
            axis.plot(
                ks,
                values,
                marker="o",
                markersize=marker_size,
                linewidth=width,
                color=color,
                label=short_name,
            )
            axis.set_title(title)
            axis.set_xlabel("Recommendation list size (K)")
            axis.set_ylabel(metric_name + "@K")
            axis.set_xticks(ks)
            axis.set_ylim(0, 1.05)
            axis.grid(axis="y", alpha=0.25)
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside lower center", ncol=3, frameon=False)
    figure.suptitle("Stage 3 recommendation ranking comparison", fontsize=15)
    figure.savefig(eval_dir / filenames[0], dpi=180, bbox_inches="tight")
    plt.close(figure)

    metric_columns = [
        column
        for k in ks
        for column in (f"HR@{k}", f"NDCG@{k}")
        if column in ranking_df.columns
    ]
    if "MRR" in ranking_df.columns:
        metric_columns.append("MRR")
    heatmap_values = ranking_df[metric_columns].to_numpy(dtype=float)
    model_labels = [str(name).replace("_", " ") for name in model_names]
    figure_height = max(5.5, len(model_labels) * 0.65)
    figure, axis = plt.subplots(
        figsize=(max(10, len(metric_columns) * 1.2), figure_height),
        constrained_layout=True,
    )
    image = axis.imshow(heatmap_values, cmap="viridis", vmin=0.0, vmax=1.0, aspect="auto")
    axis.set_xticks(range(len(metric_columns)), metric_columns, rotation=45, ha="right")
    axis.set_yticks(range(len(model_labels)), model_labels)
    axis.set_title("Stage 3 ranking metrics by recommendation model")
    for row_idx in range(heatmap_values.shape[0]):
        for col_idx in range(heatmap_values.shape[1]):
            value = heatmap_values[row_idx, col_idx]
            if np.isfinite(value):
                text_color = "white" if value < 0.55 else "black"
                axis.text(col_idx, row_idx, f"{value:.3f}", ha="center", va="center", color=text_color, fontsize=8)
    figure.colorbar(image, ax=axis, label="Metric score", fraction=0.035, pad=0.03)
    figure.savefig(eval_dir / filenames[1], dpi=180, bbox_inches="tight")
    plt.close(figure)

    labels = ["Aspect coverage", "Aspect faithfulness"]
    values = [
        explanation_metrics.get("explanation_aspect_coverage", 0.0),
        explanation_metrics.get("aspect_faithfulness_precision", 0.0),
    ]
    figure, axis = plt.subplots(figsize=(8, 5), constrained_layout=True)
    bars = axis.bar(labels, values, color=["#4C78A8", "#F58518"], width=0.58)
    axis.set_ylim(0, 1.08)
    axis.set_ylabel("Share of evaluated explanations")
    axis.set_title("Stage 3 explanation quality")
    axis.grid(axis="y", alpha=0.25)
    for bar, value in zip(bars, values):
        axis.annotate(
            f"{value:.1%}",
            (bar.get_x() + bar.get_width() / 2, bar.get_height()),
            xytext=(0, 5),
            textcoords="offset points",
            ha="center",
            va="bottom",
        )
    figure.savefig(eval_dir / filenames[2], dpi=180, bbox_inches="tight")
    plt.close(figure)
    return filenames


def main() -> None:
    project_root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=project_root / "data")
    parser.add_argument("--outputs-dir", type=Path, default=project_root / "outputs")
    parser.add_argument("--eval-dir", type=Path, default=project_root / "outputs" / "stage3_eval")
    parser.add_argument("--alpha", type=float, default=0.7, help="Weight on cosine similarity vs PMI")
    parser.add_argument("--num-negatives", type=int, default=99, help="Negative candidates per test user")
    parser.add_argument("--ks", type=int, nargs="+", default=[5, 10, 20])
    parser.add_argument("--max-test-users", type=int, default=5000)
    parser.add_argument("--chunksize", type=int, default=100_000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    args.eval_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    # 1. Load saved cluster assignments and labels
    cust_assign = pd.read_csv(args.outputs_dir / "customer_cluster_assignments.csv")
    cust_labels = pd.read_csv(args.outputs_dir / "customer_cluster_labels.csv")

    bus_meta_assign = pd.read_csv(args.outputs_dir / "business_cluster_assignments.csv")
    bus_rev_dir = args.outputs_dir / "business_with_reviews"
    bus_rev_assign = pd.read_csv(bus_rev_dir / "business_cluster_assignments.csv")
    bus_rev_labels = pd.read_csv(bus_rev_dir / "business_cluster_labels.csv")

    cust_assign["user_id"] = cust_assign["user_id"].astype(str)
    bus_meta_assign["business_id"] = bus_meta_assign["business_id"].astype(str)
    bus_rev_assign["business_id"] = bus_rev_assign["business_id"].astype(str)

    # 2. Load saved 256D semantic vectors
    with np.load(args.outputs_dir / "customer_semantic_embeddings.npz", allow_pickle=False) as f:
        cust_ids = f["user_id"].astype(str)
        cust_vecs = f["semantic_vector"].astype(np.float32)

    with np.load(args.outputs_dir / "business_semantic_embeddings.npz", allow_pickle=False) as f:
        meta_ids = f["business_id"].astype(str)
        meta_vecs = f["semantic_vector"].astype(np.float32)
        meta_cats = f["main_category"].astype(str)
        bus_names = f["business_name"].astype(str)

    with np.load(bus_rev_dir / "business_review_semantic_embeddings.npz", allow_pickle=False) as f:
        rev_ids = f["business_id"].astype(str)
        rev_vecs = f["semantic_vector"].astype(np.float32)

    # Normalize all vectors for fast dot-product cosine similarity
    def l2_norm(arr: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        return np.divide(arr, norms, out=np.zeros_like(arr), where=norms > 0)

    cust_vecs = l2_norm(cust_vecs)
    meta_vecs = l2_norm(meta_vecs)
    rev_vecs = l2_norm(rev_vecs)

    cust_vec_map = dict(zip(cust_ids, cust_vecs))
    meta_vec_map = dict(zip(meta_ids, meta_vecs))
    rev_vec_map = dict(zip(rev_ids, rev_vecs))
    cat_map = dict(zip(meta_ids, meta_cats))
    name_map = dict(zip(meta_ids, bus_names))

    cust_cluster_map = dict(zip(cust_assign["user_id"], cust_assign["cluster_id"].astype(int)))
    meta_cluster_map = dict(zip(bus_meta_assign["business_id"], bus_meta_assign["cluster_id"].astype(int)))
    rev_cluster_map = dict(zip(bus_rev_assign["business_id"], bus_rev_assign["cluster_id"].astype(int)))

    # 3. Stream interactions and build leave-one-out temporal split
    print("Streaming interactions and constructing temporal leave-one-out split...")
    processor = DataProcessor(args.data_dir)
    aspect_patterns = build_aspect_patterns()

    records = []
    bus_aspect_counts: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))

    for chunk in processor.iter_raw_reviews(chunksize=args.chunksize):
        cols = [c for c in ["user_id", "gmap_id", "rating", "time", "text"] if c in chunk.columns]
        sub = chunk[cols].dropna(subset=["user_id", "gmap_id", "rating"]).copy()
        sub["user_id"] = sub["user_id"].astype(str)
        sub["gmap_id"] = sub["gmap_id"].astype(str)
        sub = sub[
            sub["user_id"].isin(cust_vec_map)
            & sub["gmap_id"].isin(rev_vec_map)
            & sub["gmap_id"].isin(meta_vec_map)
        ]
        if sub.empty:
            continue

        if "time" not in sub.columns:
            sub["time"] = np.arange(len(sub))
        if "text" not in sub.columns:
            sub["text"] = ""

        for row in sub.itertuples(index=False):
            uid = str(row.user_id)
            bid = str(row.gmap_id)
            rating = float(row.rating)
            ts = int(row.time) if pd.notna(row.time) else 0
            text = str(row.text) if pd.notna(row.text) else ""
            aspects = extract_review_aspects(text, aspect_patterns) if text else set()
            for asp in aspects:
                bus_aspect_counts[bid][asp] += 1
            records.append((uid, bid, rating, ts, aspects))

    interactions_df = pd.DataFrame(records, columns=["user_id", "gmap_id", "rating", "time", "aspects"])
    interactions_df = interactions_df.sort_values(["user_id", "time"]).reset_index(drop=True)

    # Filter positive interactions (rating >= 4) and users with >= 2 positive visits
    pos_df = interactions_df[interactions_df["rating"] >= 4.0].copy()
    user_pos_counts = pos_df.groupby("user_id")["gmap_id"].count()
    eligible_users = user_pos_counts[user_pos_counts >= 2].index
    pos_df = pos_df[pos_df["user_id"].isin(eligible_users)].copy()

    # Hold out each eligible user's most recent positive interaction for testing
    test_idx = pos_df.groupby("user_id").tail(1).index
    test_df = pos_df.loc[test_idx].copy()
    train_pos_df = pos_df.drop(index=test_idx).copy()

    train_pos_df["cust_cluster"] = train_pos_df["user_id"].map(cust_cluster_map).fillna(-1).astype(int)
    train_pos_df["meta_cluster"] = train_pos_df["gmap_id"].map(meta_cluster_map).fillna(-1).astype(int)
    train_pos_df["rev_cluster"] = train_pos_df["gmap_id"].map(rev_cluster_map).fillna(-1).astype(int)

    # 4. Compute training-only popularity, category priors, and normalized PMI lookups
    pop_counts = train_pos_df["gmap_id"].value_counts().to_dict()
    max_pop = float(max(pop_counts.values())) if pop_counts else 1.0

    user_hist_items: dict[str, set[str]] = defaultdict(set)
    user_hist_cats: dict[str, set[str]] = defaultdict(set)
    for row in interactions_df.itertuples(index=False):
        user_hist_items[row.user_id].add(row.gmap_id)
        user_hist_cats[row.user_id].add(cat_map.get(row.gmap_id, "Unknown"))

    pmi_meta_lookup, pmi_meta_default = compute_pmi_normalized(train_pos_df, "cust_cluster", "meta_cluster")
    pmi_rev_lookup, pmi_rev_default = compute_pmi_normalized(train_pos_df, "cust_cluster", "rev_cluster")

    # 5. Prepare aspect profiles for explanation generation and faithfulness evaluation
    cust_aspect_map = {
        int(row.cluster_id): parse_top_aspects(row.top_aspects)
        for row in cust_labels.itertuples(index=False)
    }
    bus_rev_meta_map = {
        int(row.cluster_id): {
            "top_categories": str(row.top_categories),
            "top_misc_attributes": str(row.top_misc_attributes),
        }
        for row in bus_rev_labels.itertuples(index=False)
    }
    # Derive top aspects per review-enriched business cluster from member businesses
    bus_cluster_aspect_totals: dict[int, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for bid, asp_dict in bus_aspect_counts.items():
        bcid = rev_cluster_map.get(bid, -1)
        if bcid >= 0:
            for asp, cnt in asp_dict.items():
                bus_cluster_aspect_totals[bcid][asp] += cnt

    bus_cluster_top_aspects = {
        bcid: [
            asp for asp, _ in sorted(counts.items(), key=lambda x: x[1], reverse=True)[:3]
        ]
        for bcid, counts in bus_cluster_aspect_totals.items()
    }

    # Subsample test users if needed
    if len(test_df) > args.max_test_users:
        test_df = test_df.sample(n=args.max_test_users, random_state=args.seed).reset_index(drop=True)

    all_candidate_ids = np.array(list(rev_vec_map.keys()), dtype=str)

    # Track 1-based ranks across models
    ranks_by_model: dict[str, list[int]] = {
        "Popularity": [],
        "Category_Match": [],
        "Metadata_Embedding_Only": [],
        "ReviewEnriched_Embedding_Only (alpha=1.0)": [],
        "Cluster_PMI_Only (alpha=0.0)": [],
        f"Proposed_Cluster_Aligned (alpha={args.alpha})": [],
    }

    faithfulness_hits = []
    aspect_coverage_flags = []
    sample_explanations = []

    print(f"Evaluating top-K ranking and explanations across {len(test_df):,} test users...")
    for row in test_df.itertuples(index=False):
        uid = row.user_id
        target_bid = row.gmap_id
        target_aspects = row.aspects
        visited = user_hist_items[uid]

        # Sample negative candidates unseen by user
        neg_pool = []
        while len(neg_pool) < args.num_negatives:
            draws = rng.choice(all_candidate_ids, size=args.num_negatives * 2, replace=False)
            for cand in draws:
                if cand not in visited and cand != target_bid:
                    neg_pool.append(str(cand))
                    if len(neg_pool) == args.num_negatives:
                        break

        candidates = [target_bid] + neg_pool  # Target is at index 0
        u_vec = cust_vec_map[uid]
        u_cid = cust_cluster_map.get(uid, -1)
        u_cats = user_hist_cats[uid]

        cand_meta_vecs = np.stack([meta_vec_map[b] for b in candidates])
        cand_rev_vecs = np.stack([rev_vec_map[b] for b in candidates])

        cos_meta = cand_meta_vecs @ u_vec
        cos_rev = cand_rev_vecs @ u_vec

        pop_scores = np.array([pop_counts.get(b, 0) / max_pop for b in candidates], dtype=float)
        cat_scores = np.array(
            [1.0 if cat_map.get(b, "Unknown") in u_cats else 0.0 for b in candidates], dtype=float
        )
        pmi_rev_scores = np.array(
            [
                pmi_rev_lookup.get((u_cid, rev_cluster_map.get(b, -1)), pmi_rev_default)
                if u_cid >= 0 and rev_cluster_map.get(b, -1) >= 0
                else pmi_rev_default
                for b in candidates
            ],
            dtype=float,
        )

        # Normalize cosine similarity from [-1, 1] to [0, 1] to match PMI scale
        cos_rev_norm = (cos_rev + 1.0) / 2.0
        proposed_scores = args.alpha * cos_rev_norm + (1.0 - args.alpha) * pmi_rev_scores

        model_scores = {
            "Popularity": pop_scores,
            "Category_Match": cat_scores + 1e-4 * pop_scores,
            "Metadata_Embedding_Only": cos_meta,
            "ReviewEnriched_Embedding_Only (alpha=1.0)": cos_rev,
            "Cluster_PMI_Only (alpha=0.0)": pmi_rev_scores + 1e-4 * cos_rev_norm,
            f"Proposed_Cluster_Aligned (alpha={args.alpha})": proposed_scores,
        }

        for model_name, scores in model_scores.items():
            # Rank index 0 (target_bid) in descending score order
            target_score = scores[0]
            rank = int(1 + np.sum(scores[1:] > target_score))
            ranks_by_model[model_name].append(rank)

        # Evaluate explanation faithfulness on top-ranked venue from proposed model
        top_idx = int(np.argmax(proposed_scores))
        top_bid = candidates[top_idx]
        top_bcid = rev_cluster_map.get(top_bid, -1)

        u_aspects = cust_aspect_map.get(u_cid, [])
        b_aspects = bus_cluster_top_aspects.get(top_bcid, [])
        explanation_text, cited_aspects = generate_explanation(
            user_cluster=u_cid,
            bus_cluster=top_bcid,
            bus_name=name_map.get(top_bid, top_bid),
            user_cluster_aspects=u_aspects,
            bus_cluster_aspects=b_aspects,
            bus_meta_row=bus_rev_meta_map.get(top_bcid, {}),
        )

        # Ground-truth aspects observed in reviews for the recommended business
        venue_true_aspects = {
            asp for asp, cnt in bus_aspect_counts.get(top_bid, {}).items() if cnt >= 1
        }
        aspect_coverage_flags.append(1.0 if len(cited_aspects) > 0 else 0.0)
        if cited_aspects:
            matched = sum(1 for a in cited_aspects if a in venue_true_aspects)
            faithfulness_hits.append(matched / len(cited_aspects))

        if len(sample_explanations) < 25 and u_cid >= 0 and top_bcid >= 0:
            sample_explanations.append({
                "user_id": uid,
                "user_cluster": int(u_cid),
                "recommended_business_id": top_bid,
                "recommended_business_name": name_map.get(top_bid, top_bid),
                "business_cluster_rev": int(top_bcid),
                "proposed_score": float(proposed_scores[top_idx]),
                "cited_aspects": cited_aspects,
                "verified_venue_aspects": sorted(venue_true_aspects),
                "explanation": explanation_text,
            })

    # 6. Aggregate ranking comparison table and explanation metrics
    ranking_rows = []
    for model_name, model_ranks in ranks_by_model.items():
        row_metrics = {"model": model_name, "test_users": len(model_ranks)}
        row_metrics.update(compute_ranking_metrics(model_ranks, args.ks))
        ranking_rows.append(row_metrics)

    ranking_df = pd.DataFrame(ranking_rows)
    ranking_df.to_csv(args.eval_dir / "stage3_ranking_comparison.csv", index=False)

    explanation_metrics = {
        "explanation_aspect_coverage": float(np.mean(aspect_coverage_flags)) if aspect_coverage_flags else 0.0,
        "aspect_faithfulness_precision": float(np.mean(faithfulness_hits)) if faithfulness_hits else 0.0,
    }

    summary = {
        "evaluation_config": {
            "alpha": args.alpha,
            "num_negatives": args.num_negatives,
            "test_users_evaluated": int(len(test_df)),
            "ks": args.ks,
        },
        "ranking_results": ranking_rows,
        "explanation_quality": explanation_metrics,
    }

    print("Saving Stage 3 evaluation diagrams...")
    summary["visualizations"] = save_stage3_diagrams(
        ranking_df=ranking_df,
        explanation_metrics=explanation_metrics,
        eval_dir=args.eval_dir,
        ks=args.ks,
    )

    with (args.eval_dir / "stage3_results.json").open("w", encoding="utf-8") as fp:
        json.dump(summary, fp, indent=2)

    with (args.eval_dir / "stage3_sample_explanations.json").open("w", encoding="utf-8") as fp:
        json.dump(sample_explanations, fp, indent=2)

    print(f"\nSaved Stage 3 evaluation artifacts to {args.eval_dir}")
    print(ranking_df.to_string(index=False))
    print("\nExplanation Quality Metrics:", json.dumps(explanation_metrics, indent=2))


if __name__ == "__main__":
    main()
