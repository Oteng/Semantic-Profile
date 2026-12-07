"""Evaluate Stage 1 (Cross-Profile Mapping) and Stage 2 (Review-Enriched Clustering)."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
import statsmodels.api as sm

try:
    from src.data_processing import DataProcessor
except ImportError:
    from data_processing import DataProcessor


def haversine_km(lat1: np.ndarray, lon1: np.ndarray, lat2: np.ndarray, lon2: np.ndarray) -> np.ndarray:
    """Compute vectorized Haversine distance in kilometers."""
    r = 6371.0
    phi1, phi2 = np.radians(lat1), np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dlambda = np.radians(lon2 - lon1)
    a = np.sin(dphi / 2.0) ** 2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlambda / 2.0) ** 2
    return 2.0 * r * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def compute_semantic_coherence(
    ids: np.ndarray,
    vectors: np.ndarray,
    assignments: pd.DataFrame,
    id_col: str,
) -> dict:
    """Compute mean cosine similarity to normalized cluster centroids in 256D space."""
    cluster_map = dict(zip(assignments[id_col].astype(str), assignments["cluster_id"].astype(int)))
    prob_map = dict(zip(assignments[id_col].astype(str), assignments["membership_probability"].astype(float)))

    labels = np.array([cluster_map.get(str(i), -1) for i in ids], dtype=int)
    probs = np.array([prob_map.get(str(i), 0.0) for i in ids], dtype=float)

    valid_mask = labels >= 0
    valid_labels = labels[valid_mask]
    valid_vectors = vectors[valid_mask]
    valid_probs = probs[valid_mask]

    # Ensure unit-normalized vectors
    norms = np.linalg.norm(valid_vectors, axis=1, keepdims=True)
    valid_vectors = np.divide(valid_vectors, norms, out=np.zeros_like(valid_vectors), where=norms > 0)

    coherences = []
    for cid in np.unique(valid_labels):
        c_vecs = valid_vectors[valid_labels == cid]
        centroid = c_vecs.mean(axis=0)
        c_norm = np.linalg.norm(centroid)
        if c_norm > 0:
            centroid = centroid / c_norm
            coherences.extend((c_vecs @ centroid).tolist())

    return {
        "total_entities": int(len(labels)),
        "clustered_entities": int(valid_mask.sum()),
        "noise_entities": int((~valid_mask).sum()),
        "coverage_ratio": float(valid_mask.mean()) if len(labels) else 0.0,
        "num_clusters": int(len(np.unique(valid_labels))),
        "mean_semantic_coherence": float(np.mean(coherences)) if coherences else 0.0,
        "mean_membership_probability": float(valid_probs.mean()) if len(valid_probs) else 0.0,
    }


def compute_contingency_and_pmi(
    interactions: pd.DataFrame,
    cust_col: str = "cust_cluster",
    bus_col: str = "bus_cluster",
) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    """Compute Chi-square, Cramer's V, and cluster-pair PMI matrix."""
    valid = interactions[(interactions[cust_col] >= 0) & (interactions[bus_col] >= 0)].copy()
    contingency = pd.crosstab(valid[cust_col], valid[bus_col])

    chi2, p_val, dof, _ = chi2_contingency(contingency)
    n_total = contingency.to_numpy().sum()
    r, k = contingency.shape
    denom = n_total * min(r - 1, k - 1)
    cramers_v = math.sqrt(chi2 / denom) if denom > 0 else 0.0

    # Joint and marginal probabilities
    joint_prob = contingency / n_total
    p_c = joint_prob.sum(axis=1).to_numpy()[:, None]
    p_b = joint_prob.sum(axis=0).to_numpy()[None, :]
    expected_prob = p_c @ p_b

    with np.errstate(divide="ignore", invalid="ignore"):
        pmi_values = np.log2(np.where(joint_prob > 0, joint_prob / expected_prob, np.nan))
    pmi_df = pd.DataFrame(pmi_values, index=contingency.index, columns=contingency.columns)

    positive_pmis = pmi_values[np.isfinite(pmi_values) & (pmi_values > 0)]
    summary = {
        "positive_interactions_evaluated": int(n_total),
        "active_customer_clusters": int(r),
        "active_business_clusters": int(k),
        "chi2_statistic": float(chi2),
        "chi2_p_value": float(p_val),
        "degrees_of_freedom": int(dof),
        "cramers_v": float(cramers_v),
        "mean_positive_pmi": float(np.mean(positive_pmis)) if len(positive_pmis) else 0.0,
        "max_pmi": float(np.nanmax(pmi_values)) if np.isfinite(pmi_values).any() else 0.0,
    }
    return summary, contingency, pmi_df


def run_confounder_logistic_regression(
    all_reviews: pd.DataFrame,
    pmi_df: pd.DataFrame,
    business_meta: pd.DataFrame,
    cust_col: str,
    bus_col: str,
    seed: int = 42,
) -> dict:
    """Fit logistic regression predicting positive interactions (rating >= 4) with controls."""
    df = all_reviews[(all_reviews[cust_col] >= 0) & (all_reviews[bus_col] >= 0)].copy()
    df["y"] = (df["rating"] >= 4.0).astype(int)

    # Map PMI(c_u, b_v) to each interaction
    pmi_lookup = pmi_df.stack().to_dict()
    df["pmi"] = [
        pmi_lookup.get((c, b), 0.0)
        for c, b in zip(df[cust_col], df[bus_col])
    ]
    df["pmi"] = df["pmi"].fillna(0.0)

    # Control covariates: user activity, venue popularity, distance from user centroid, top categories
    user_counts = df.groupby("user_id")["gmap_id"].transform("count")
    df["log_user_activity"] = np.log1p(user_counts)

    df = df.merge(business_meta, on="gmap_id", how="left")
    df["log_venue_popularity"] = np.log1p(df["num_of_reviews"].fillna(0))

    # Estimate user home coordinates from mean interaction lat/lon
    user_lat = df.groupby("user_id")["latitude"].transform("mean")
    user_lon = df.groupby("user_id")["longitude"].transform("mean")
    df["distance_km"] = haversine_km(
        user_lat.to_numpy(),
        user_lon.to_numpy(),
        df["latitude"].fillna(user_lat).to_numpy(),
        df["longitude"].fillna(user_lon).to_numpy(),
    )
    df["log_distance_km"] = np.log1p(df["distance_km"].fillna(0))

    # One-hot encode top 10 primary categories (grouping remaining into 'Other')
    top_cats = df["main_category"].value_counts().nlargest(10).index
    df["cat_grouped"] = np.where(df["main_category"].isin(top_cats), df["main_category"], "Other")
    cat_dummies = pd.get_dummies(df["cat_grouped"], prefix="cat", drop_first=True, dtype=float)

    features = pd.concat(
        [
            df[["pmi", "log_venue_popularity", "log_user_activity", "log_distance_km"]].reset_index(drop=True),
            cat_dummies.reset_index(drop=True),
        ],
        axis=1,
    ).dropna()
    y = df.loc[features.index, "y"].reset_index(drop=True)

    # Subsample if dataset exceeds 500k rows to keep GLM estimation fast
    if len(features) > 500_000:
        sample_idx = features.sample(n=500_000, random_state=seed).index
        features = features.loc[sample_idx]
        y = y.loc[sample_idx]

    X = sm.add_constant(features)
    model = sm.Logit(y, X).fit(disp=False)

    return {
        "observations": int(len(y)),
        "pseudo_r2": float(model.prsquared),
        "pmi_coef_beta1": float(model.params["pmi"]),
        "pmi_std_err": float(model.bse["pmi"]),
        "pmi_z_stat": float(model.tvalues["pmi"]),
        "pmi_p_value": float(model.pvalues["pmi"]),
        "pmi_odds_ratio": float(np.exp(model.params["pmi"])),
        "popularity_coef": float(model.params["log_venue_popularity"]),
        "user_activity_coef": float(model.params["log_user_activity"]),
        "distance_coef": float(model.params["log_distance_km"]),
    }


def _sparse_tick_labels(values: pd.Index, max_ticks: int = 30) -> tuple[list[int], list[str]]:
    """Select readable matrix tick labels when there are many clusters."""
    if len(values) <= max_ticks:
        positions = list(range(len(values)))
    else:
        positions = np.linspace(0, len(values) - 1, max_ticks, dtype=int).tolist()
    return positions, [str(values[position]) for position in positions]


def _draw_matrix(
    axis,
    matrix: pd.DataFrame,
    title: str,
    colorbar_label: str,
    cmap: str,
    vmin: float | None = None,
    vmax: float | None = None,
    xlabel: str = "Business cluster",
    ylabel: str = "Customer cluster",
) -> None:
    """Draw a labeled cluster matrix while keeping large axes legible."""
    axis.set_title(title)
    axis.set_xlabel(xlabel)
    axis.set_ylabel(ylabel)
    if matrix.empty:
        axis.text(0.5, 0.5, "No clustered interactions", ha="center", va="center")
        axis.set_axis_off()
        return

    image = axis.imshow(
        np.ma.masked_invalid(matrix.to_numpy(dtype=float)),
        aspect="auto",
        interpolation="nearest",
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
    )
    x_positions, x_labels = _sparse_tick_labels(matrix.columns)
    y_positions, y_labels = _sparse_tick_labels(matrix.index)
    axis.set_xticks(x_positions, x_labels, rotation=90)
    axis.set_yticks(y_positions, y_labels)
    axis.figure.colorbar(image, ax=axis, label=colorbar_label, fraction=0.046, pad=0.04)


def save_evaluation_diagrams(
    eval_dir: Path,
    pmi_meta: pd.DataFrame,
    pmi_rev: pd.DataFrame,
    business_migration: pd.DataFrame,
    stage1_stats: dict,
    stage2_stats: dict,
    logit_meta: dict,
    logit_rev: dict,
    coherence_cust: dict,
    coherence_meta: dict,
    coherence_rev: dict,
    ari: float,
    nmi: float,
) -> list[str]:
    """Save cluster-association, reallocation, and quality comparison plots."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    filenames = [
        "stage1_stage2_pmi_heatmaps.png",
        "business_cluster_reallocation_heatmap.png",
        "stage1_stage2_association_metrics.png",
        "cluster_coherence_coverage_comparison.png",
    ]

    finite_pmi = np.concatenate([
        pmi_meta.to_numpy(dtype=float).ravel(),
        pmi_rev.to_numpy(dtype=float).ravel(),
    ])
    finite_pmi = finite_pmi[np.isfinite(finite_pmi)]
    pmi_limit = float(np.max(np.abs(finite_pmi))) if finite_pmi.size else 1.0
    pmi_limit = max(pmi_limit, 1e-6)

    figure, axes = plt.subplots(1, 2, figsize=(15, 6), constrained_layout=True)
    _draw_matrix(
        axes[0], pmi_meta, "Stage 1: Customer × Business Metadata PMI",
        "PMI (bits)", "coolwarm", -pmi_limit, pmi_limit,
    )
    _draw_matrix(
        axes[1], pmi_rev, "Stage 2: Customer × Review-Enriched Business PMI",
        "PMI (bits)", "coolwarm", -pmi_limit, pmi_limit,
    )
    figure.suptitle("Positive-rating cluster association", fontsize=15)
    figure.savefig(eval_dir / filenames[0], dpi=180)
    plt.close(figure)

    migration = business_migration.div(business_migration.sum(axis=1), axis=0)
    figure, axis = plt.subplots(figsize=(10, 8), constrained_layout=True)
    _draw_matrix(
        axis,
        migration,
        f"Business cluster migration: metadata → review-enriched\nARI={ari:.3f}  NMI={nmi:.3f}",
        "Share of metadata cluster",
        "viridis",
        0.0,
        1.0,
        xlabel="Review-enriched business cluster",
        ylabel="Metadata-only business cluster",
    )
    figure.savefig(eval_dir / filenames[1], dpi=180)
    plt.close(figure)

    figure, axes = plt.subplots(1, 3, figsize=(15, 5), constrained_layout=True)
    names = ["Stage 1\nCategory + MISC", "Stage 2\n+ reviews"]
    axes[0].bar(names, [stage1_stats["cramers_v"], stage2_stats["cramers_v"]], color=["#4C78A8", "#F58518"])
    axes[0].set_title("Customer–business association")
    axes[0].set_ylabel("Cramér's V")
    axes[0].set_ylim(bottom=0)

    axes[1].bar(
        names,
        [stage1_stats["mean_positive_pmi"], stage2_stats["mean_positive_pmi"]],
        color=["#4C78A8", "#F58518"],
    )
    axes[1].set_title("Mean positive PMI")
    axes[1].set_ylabel("PMI (bits)")
    axes[1].set_ylim(bottom=0)

    odds_ratios = [logit_meta["pmi_odds_ratio"], logit_rev["pmi_odds_ratio"]]
    lower = [
        math.exp(np.clip(logit_meta["pmi_coef_beta1"] - 1.96 * logit_meta["pmi_std_err"], -20, 20)),
        math.exp(np.clip(logit_rev["pmi_coef_beta1"] - 1.96 * logit_rev["pmi_std_err"], -20, 20)),
    ]
    upper = [
        math.exp(np.clip(logit_meta["pmi_coef_beta1"] + 1.96 * logit_meta["pmi_std_err"], -20, 20)),
        math.exp(np.clip(logit_rev["pmi_coef_beta1"] + 1.96 * logit_rev["pmi_std_err"], -20, 20)),
    ]
    yerr = np.array([np.array(odds_ratios) - lower, np.array(upper) - odds_ratios])
    axes[2].errorbar(
        [0, 1], odds_ratios, yerr=yerr, fmt="o", capsize=5,
        color="#54A24B", markersize=8,
    )
    axes[2].axhline(1.0, color="black", linestyle="--", linewidth=1)
    axes[2].set_xticks([0, 1], names)
    axes[2].set_title("PMI logistic odds ratio")
    axes[2].set_ylabel("Odds ratio (95% CI)")
    axes[2].set_yscale("log")
    figure.suptitle("Does review-enriched business profiling improve alignment?", fontsize=15)
    figure.savefig(eval_dir / filenames[2], dpi=180)
    plt.close(figure)

    groups = ["Customers", "Business\ncategory + MISC", "Business\n+ reviews"]
    coherence = [
        coherence_cust["mean_semantic_coherence"],
        coherence_meta["mean_semantic_coherence"],
        coherence_rev["mean_semantic_coherence"],
    ]
    coverage = [
        coherence_cust["coverage_ratio"],
        coherence_meta["coverage_ratio"],
        coherence_rev["coverage_ratio"],
    ]
    membership = [
        coherence_cust["mean_membership_probability"],
        coherence_meta["mean_membership_probability"],
        coherence_rev["mean_membership_probability"],
    ]
    x = np.arange(len(groups))
    width = 0.35
    figure, axes = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True)
    axes[0].bar(x, coherence, width, color="#4C78A8")
    axes[0].set_xticks(x, groups)
    axes[0].set_ylim(-1.0, 1.0)
    axes[0].set_ylabel("Mean cosine similarity")
    axes[0].set_title("Semantic coherence")
    axes[1].bar(x - width / 2, coverage, width, label="Cluster coverage", color="#F58518")
    axes[1].bar(x + width / 2, membership, width, label="Mean membership probability", color="#54A24B")
    axes[1].set_xticks(x, groups)
    axes[1].set_ylim(0, 1.05)
    axes[1].set_ylabel("Score")
    axes[1].set_title("Coverage and membership")
    axes[1].legend()
    figure.suptitle("Internal cluster quality across profiles", fontsize=15)
    figure.savefig(eval_dir / filenames[3], dpi=180)
    plt.close(figure)
    return filenames


def main() -> None:
    project_root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=project_root / "data")
    parser.add_argument("--outputs-dir", type=Path, default=project_root / "outputs")
    parser.add_argument("--eval-dir", type=Path, default=project_root / "outputs" / "stage1_stage2_eval")
    parser.add_argument("--chunksize", type=int, default=100_000)
    args = parser.parse_args()

    args.eval_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load saved CSV cluster assignments
    cust_assign = pd.read_csv(args.outputs_dir / "customer_cluster_assignments.csv")
    bus_meta_assign = pd.read_csv(args.outputs_dir / "business_cluster_assignments.csv")
    bus_rev_assign = pd.read_csv(
        args.outputs_dir / "business_with_reviews" / "business_cluster_assignments.csv"
    )

    cust_assign["user_id"] = cust_assign["user_id"].astype(str)
    bus_meta_assign["business_id"] = bus_meta_assign["business_id"].astype(str)
    bus_rev_assign["business_id"] = bus_rev_assign["business_id"].astype(str)

    # 2. Load saved NPZ semantic vectors for 256D coherence evaluation
    with np.load(args.outputs_dir / "customer_semantic_embeddings.npz", allow_pickle=False) as f:
        cust_ids = f["user_id"].astype(str)
        cust_vecs = f["semantic_vector"].astype(np.float32)

    with np.load(args.outputs_dir / "business_semantic_embeddings.npz", allow_pickle=False) as f:
        meta_ids = f["business_id"].astype(str)
        meta_vecs = f["semantic_vector"].astype(np.float32)
        meta_cats = f["main_category"].astype(str)

    with np.load(
        args.outputs_dir / "business_with_reviews" / "business_review_semantic_embeddings.npz",
        allow_pickle=False,
    ) as f:
        rev_ids = f["business_id"].astype(str)
        rev_vecs = f["semantic_vector"].astype(np.float32)

    print("Computing internal 256D semantic coherence metrics...")
    coherence_cust = compute_semantic_coherence(cust_ids, cust_vecs, cust_assign, "user_id")
    coherence_meta = compute_semantic_coherence(meta_ids, meta_vecs, bus_meta_assign, "business_id")
    coherence_rev = compute_semantic_coherence(rev_ids, rev_vecs, bus_rev_assign, "business_id")

    # 3. Stage 2 Structural Reallocation (B_meta vs B_rev)
    print("Computing Stage 2 structural reallocation (ARI, NMI, cross-category migration)...")
    merged_bus = bus_meta_assign[["business_id", "cluster_id"]].merge(
        bus_rev_assign[["business_id", "cluster_id"]],
        on="business_id",
        suffixes=("_meta", "_rev"),
    )
    cat_lookup = dict(zip(meta_ids, meta_cats))
    merged_bus["main_category"] = merged_bus["business_id"].map(cat_lookup).fillna("Unknown")

    both_clustered = merged_bus[
        (merged_bus["cluster_id_meta"] >= 0) & (merged_bus["cluster_id_rev"] >= 0)
    ].copy()
    business_migration = pd.crosstab(
        both_clustered["cluster_id_meta"], both_clustered["cluster_id_rev"]
    )

    ari = adjusted_rand_score(both_clustered["cluster_id_meta"], both_clustered["cluster_id_rev"])
    nmi = normalized_mutual_info_score(both_clustered["cluster_id_meta"], both_clustered["cluster_id_rev"])
    reassigned_rate = float((both_clustered["cluster_id_meta"] != both_clustered["cluster_id_rev"]).mean())

    # Cross-category diversity per cluster
    meta_cat_per_cluster = (
        both_clustered.groupby("cluster_id_meta")["main_category"].nunique().mean()
    )
    rev_cat_per_cluster = (
        both_clustered.groupby("cluster_id_rev")["main_category"].nunique().mean()
    )

    # 4. Stream interactions and business metadata from DataProcessor
    print("Streaming reviews and business metadata for Stage 1 & Stage 2 alignment...")
    processor = DataProcessor(args.data_dir)
    bus_records = []
    for rec in processor.iter_businesses():
        gid = rec.get("gmap_id")
        if gid is None:
            continue
        cats = rec.get("category")
        main_cat = str(cats[0]).strip() if isinstance(cats, list) and cats else str(cats or "Unknown")
        bus_records.append({
            "gmap_id": str(gid),
            "main_category": main_cat,
            "latitude": rec.get("latitude"),
            "longitude": rec.get("longitude"),
            "num_of_reviews": rec.get("num_of_reviews", 0),
        })
    business_meta_df = pd.DataFrame.from_records(bus_records)

    cust_map = dict(zip(cust_assign["user_id"], cust_assign["cluster_id"]))
    meta_map = dict(zip(bus_meta_assign["business_id"], bus_meta_assign["cluster_id"]))
    rev_map = dict(zip(bus_rev_assign["business_id"], bus_rev_assign["cluster_id"]))

    interaction_chunks = []
    for chunk in processor.iter_raw_reviews(chunksize=args.chunksize):
        sub = chunk[["user_id", "gmap_id", "rating"]].dropna().copy()
        sub["user_id"] = sub["user_id"].astype(str)
        sub["gmap_id"] = sub["gmap_id"].astype(str)
        sub["cust_cluster"] = sub["user_id"].map(cust_map).fillna(-1).astype(int)
        sub["meta_cluster"] = sub["gmap_id"].map(meta_map).fillna(-1).astype(int)
        sub["rev_cluster"] = sub["gmap_id"].map(rev_map).fillna(-1).astype(int)
        sub = sub[sub["cust_cluster"] >= 0]
        if not sub.empty:
            interaction_chunks.append(sub)

    all_interactions = pd.concat(interaction_chunks, ignore_index=True)
    positive_interactions = all_interactions[all_interactions["rating"] >= 4.0]

    # 5. Stage 1 (C <-> B_meta) and Stage 2 Alignment Gain (C <-> B_rev)
    print("Computing Chi-square, Cramer's V, and PMI matrices...")
    stage1_stats, cont_meta, pmi_meta = compute_contingency_and_pmi(
        positive_interactions, cust_col="cust_cluster", bus_col="meta_cluster"
    )
    stage2_align_stats, cont_rev, pmi_rev = compute_contingency_and_pmi(
        positive_interactions, cust_col="cust_cluster", bus_col="rev_cluster"
    )

    print("Running confounder-controlled logistic regression...")
    logit_meta = run_confounder_logistic_regression(
        all_interactions, pmi_meta, business_meta_df, cust_col="cust_cluster", bus_col="meta_cluster"
    )
    logit_rev = run_confounder_logistic_regression(
        all_interactions, pmi_rev, business_meta_df, cust_col="cust_cluster", bus_col="rev_cluster"
    )

    # 6. Save all artifacts
    cont_meta.to_csv(args.eval_dir / "stage1_contingency_C_vs_Bmeta.csv")
    pmi_meta.to_csv(args.eval_dir / "stage1_pmi_C_vs_Bmeta.csv")
    cont_rev.to_csv(args.eval_dir / "stage2_contingency_C_vs_Brev.csv")
    pmi_rev.to_csv(args.eval_dir / "stage2_pmi_C_vs_Brev.csv")

    results = {
        "stage1_cross_profile_mapping_Bmeta": {
            "association_metrics": stage1_stats,
            "confounder_controlled_logit": logit_meta,
        },
        "stage2_review_enriched_clustering": {
            "structural_shift": {
                "co_clustered_businesses": int(len(both_clustered)),
                "adjusted_rand_index": float(ari),
                "normalized_mutual_info": float(nmi),
                "cluster_reassignment_rate": float(reassigned_rate),
                "mean_distinct_categories_per_cluster_meta": float(meta_cat_per_cluster),
                "mean_distinct_categories_per_cluster_rev": float(rev_cat_per_cluster),
            },
            "internal_coherence": {
                "customer_clusters": coherence_cust,
                "business_meta_clusters": coherence_meta,
                "business_review_clusters": coherence_rev,
            },
            "alignment_gain_Brev": {
                "association_metrics": stage2_align_stats,
                "cramers_v_delta": float(stage2_align_stats["cramers_v"] - stage1_stats["cramers_v"]),
                "mean_positive_pmi_delta": float(
                    stage2_align_stats["mean_positive_pmi"] - stage1_stats["mean_positive_pmi"]
                ),
                "confounder_controlled_logit": logit_rev,
            },
        },
    }

    print("Saving Stage 1 and Stage 2 evaluation diagrams...")
    results["visualizations"] = save_evaluation_diagrams(
        eval_dir=args.eval_dir,
        pmi_meta=pmi_meta,
        pmi_rev=pmi_rev,
        business_migration=business_migration,
        stage1_stats=stage1_stats,
        stage2_stats=stage2_align_stats,
        logit_meta=logit_meta,
        logit_rev=logit_rev,
        coherence_cust=coherence_cust,
        coherence_meta=coherence_meta,
        coherence_rev=coherence_rev,
        ari=float(ari),
        nmi=float(nmi),
    )

    summary_path = args.eval_dir / "stage1_stage2_results.json"
    with summary_path.open("w", encoding="utf-8") as fp:
        json.dump(results, fp, indent=2)

    print(f"\nSaved all Stage 1 and Stage 2 evaluation outputs to {args.eval_dir}")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
