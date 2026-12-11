#!/usr/bin/env python3
"""
Unsupervised Learning Studio - Command Line Interface (CLI)
Interactive CLI for K-Means Clustering, PCA Dimensionality Reduction,
Cluster Diagnostics, and End-to-End Unsupervised Pipelines.
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from unsupervised_engine import (
    DatasetRegistry,
    KMeansEngine,
    PCAEngine,
    ClusterEvaluationEngine,
    PipelineEngine,
)


def print_banner():
    print("=" * 78)
    print("  UNSUPERVISED LEARNING STUDIO: K-MEANS & PCA (CLI)")
    print("  Clustering, Dimensionality Reduction & Subspace Diagnostics")
    print("=" * 78)


def run_kmeans_demo(dataset: str = "customers", k: int = 4, scale: bool = True):
    print("\n" + "=" * 78)
    print(f" [1] K-MEANS CLUSTERING LAB: Dataset={dataset.upper()} | K={k} | Scaled={scale}")
    print("=" * 78)
    registry = DatasetRegistry()
    engine = KMeansEngine(registry=registry)
    res = engine.fit_model(k=k, scale_features=scale, dataset=dataset)
    m = res["metrics"]

    print(f"Dataset: {dataset} ({res['total_samples']} records, {len(res['feature_names'])} features)")
    print("-" * 78)
    print("Clustering Performance Metrics:")
    print(f"  * Inertia (WCSS):           {m['inertia']:,.2f}")
    print(f"  * Silhouette Score:         {m['silhouette_score']:.4f}  ([-1, +1])")
    print(f"  * Davies-Bouldin Index:     {m['davies_bouldin_index']:.4f}  (Lower is better)")
    print(f"  * Calinski-Harabasz Score:  {m['calinski_harabasz_score']:,.2f}  (Higher is better)")
    print(f"  * Iterations to Converge:   {m['iterations_to_converge']}")

    f1, f2 = res["feature_names"][0], res["feature_names"][1]
    print("\nCluster Centroid Profiles (Original Feature Units):")
    print(f"  {'Cluster':<10} | {'Count':<6} | {'Share':<6} | {f1[:14]:<14} | {f2[:14]:<14} | {'Segment Profile'}")
    print("  " + "-" * 76)
    for p in res["cluster_profiles"]:
        c = p["centroid_features"]
        print(
            f"  {p['label']:<10} | {p['sample_count']:<6} | {p['percentage']:>4.1f}% | "
            f"{c[f1]:>14.2f} | {c[f2]:>14.2f} | {p['persona']}"
        )


def run_pca_demo(dataset: str = "sensors", n_comp: int = 3):
    print("\n" + "=" * 78)
    print(f" [2] PCA DIMENSIONALITY REDUCTION LAB: Dataset={dataset.upper()} | Components={n_comp}")
    print("=" * 78)
    registry = DatasetRegistry()
    engine = PCAEngine(registry=registry)
    res = engine.fit_pca(dataset=dataset, n_components=n_comp)

    print(f"Dataset: {dataset} ({res['total_samples']} samples, {res['original_dimensions']} original dimensions)")
    print(f"Retained Dimensions: {res['reduced_dimensions']} Principal Components")
    print("-" * 78)
    print("Eigenvalue & Variance Spectrum:")
    print(f"  {'Component':<12} | {'Eigenvalue':<14} | {'Explained Var':<18} | {'Cumulative Var'}")
    print("  " + "-" * 74)
    for idx in range(res["reduced_dimensions"]):
        evr = res["explained_variance_ratio"][idx]
        cum = res["cumulative_variance_ratio"][idx]
        eig = res["eigenvalues"][idx]
        print(f"  PC{idx + 1:<10} | {eig:>10.4f}     | {evr * 100:>12.2f}%     | {cum * 100:>10.2f}%")

    print("\nVariance Thresholds (Full Spectrum):")
    print(f"  * Components for 80% Variance: {res['components_for_80_pct_variance']}")
    print(f"  * Components for 90% Variance: {res['components_for_90_pct_variance']}")

    print("\nFeature Vectors on PC1 & PC2:")
    print(f"  {'Feature Name':<24} | {'PC1 Weight':<12} | {'PC2 Weight':<12} | {'Norm'}")
    print("  " + "-" * 74)
    for v in res["biplot_vectors"]:
        print(f"  {v['feature']:<24} | {v['vector_x']:>10.4f} | {v['vector_y']:>10.4f} | {v['importance']:>8.4f}")


def run_elbow_demo(dataset: str = "customers"):
    print("\n" + "=" * 78)
    print(f" [3] OPTIMAL K ELBOW & SILHOUETTE SWEEP ({dataset.upper()})")
    print("=" * 78)
    registry = DatasetRegistry()
    engine = KMeansEngine(registry=registry)
    res = engine.compute_elbow_curve(min_k=2, max_k=9, dataset=dataset)

    print(f"{'K Value':<10} | {'Inertia (WCSS)':<15} | {'Drop (%)':<10} | {'Silhouette':<12} | {'Davies-Bouldin'}")
    print("-" * 78)
    for k, inrt, drop, sil, db in zip(
        res["k_values"],
        res["inertias"],
        res["inertia_drops_pct"],
        res["silhouette_scores"],
        res["davies_bouldin_scores"],
    ):
        tags = []
        if k == res["recommended_k_silhouette"]:
            tags.append("Peak Sil")
        if k == res["recommended_k_elbow"]:
            tags.append("Elbow")
        tag_str = f" [{', '.join(tags)}]" if tags else ""
        print(f"K = {k:<6} | {inrt:>13,.1f} | {drop:>7.1f}% | {sil:>10.4f} | {db:>10.4f}{tag_str}")

    print(f"\nSummary: {res['diagnostic_summary']}")


def run_scaling_benchmark_demo(dataset: str = "customers", k: int = 4):
    print("\n" + "=" * 78)
    print(f" [4] FEATURE SCALING BENCHMARK: Raw Unscaled vs Z-Score Standardized ({dataset.upper()})")
    print("=" * 78)
    registry = DatasetRegistry()
    engine = ClusterEvaluationEngine(registry=registry)
    res = engine.compare_feature_scaling_impact(k=k, dataset=dataset)

    unscaled = res["unscaled_pipeline"]
    scaled = res["scaled_pipeline"]

    print("1. Raw Unscaled K-Means:")
    print(f"   * Silhouette Score:     {unscaled['silhouette_score']:.4f}")
    print(f"   * Davies-Bouldin Index: {unscaled['davies_bouldin_index']:.4f}")
    print(f"   * Cluster Sizes:        {unscaled['cluster_sizes']}")
    print(f"   * Status:               {unscaled['status']}")

    print("\n2. Z-Score Standardized K-Means:")
    print(f"   * Silhouette Score:     {scaled['silhouette_score']:.4f}")
    print(f"   * Davies-Bouldin Index: {scaled['davies_bouldin_index']:.4f}")
    print(f"   * Cluster Sizes:        {scaled['cluster_sizes']}")
    print(f"   * Status:               {scaled['status']}")

    print(f"\nSummary: {res['diagnostic_summary']}")


def run_reconstruction_demo(dataset: str = "sensors"):
    print("\n" + "=" * 78)
    print(f" [5] PCA INVERSE RECONSTRUCTION SWEEP ({dataset.upper()})")
    print("=" * 78)
    registry = DatasetRegistry()
    engine = PCAEngine(registry=registry)
    res = engine.compute_reconstruction_sweep(dataset=dataset)

    print(f"Original Dimensions: {res['original_dimensions']} features")
    print(f"{'Rank (k)':<12} | {'Recon MSE':<14} | {'Retained Var':<14} | {'Compression'}")
    print("-" * 78)
    for row in res["sweep_results"]:
        print(
            f"k = {row['n_components']:<8} | {row['reconstruction_mse']:>12.4f} | "
            f"{row['cumulative_variance_ratio'] * 100:>11.1f}% | {row['compression_ratio_pct']:>8.1f}%"
        )

    print(f"\nInsight: {res['diagnostic_summary']}")


def run_pipeline_demo(dataset: str = "customers", k: int = 4, n_pca: int = 2):
    print("\n" + "=" * 78)
    print(f" [6] END-TO-END PIPELINE: Scale -> PCA ({n_pca}D) -> K-Means (K={k})")
    print("=" * 78)
    registry = DatasetRegistry()
    engine = PipelineEngine(registry=registry)
    res = engine.run_pca_kmeans_pipeline(dataset=dataset, k=k, n_pca_components=n_pca)

    print(
        f"Compression: {res['original_dimensions']}D -> {res['reduced_dimensions']}D "
        f"({res['compression_ratio_pct']}% reduction) | Retained Variance: {res['retained_variance_pct']}%"
    )
    print("-" * 78)
    print(f"  * PCA Subspace Silhouette:   {res['subspace_metrics']['silhouette_score']:.4f}")
    print(f"  * Full-Space Silhouette:     {res['full_space_metrics']['silhouette_score']:.4f}")
    print(f"  * PCA Davies-Bouldin:        {res['subspace_metrics']['davies_bouldin_index']:.4f}")
    print(f"  * Full-Space Davies-Bouldin: {res['full_space_metrics']['davies_bouldin_index']:.4f}")

    print("\nPCA Cluster Centroids (PC1, PC2):")
    for c in res["centroids"]:
        print(f"  * {c['label']:<10}: (PC1={c['pc1']:>6.3f}, PC2={c['pc2']:>6.3f}) -> {c['count']} samples")

    print(f"\nVerdict: {res['diagnostic_summary']}")


def main():
    parser = argparse.ArgumentParser(description="Unsupervised Learning Studio CLI")
    parser.add_argument("--all", action="store_true", help="Run all unsupervised modules")
    parser.add_argument("--kmeans", action="store_true", help="Run K-Means Clustering")
    parser.add_argument("--pca", action="store_true", help="Run PCA Dimensionality Reduction")
    parser.add_argument("--elbow", action="store_true", help="Run Elbow & Silhouette Sweep")
    parser.add_argument("--scaling", action="store_true", help="Run Feature Scaling Benchmark")
    parser.add_argument("--reconstruct", action="store_true", help="Run PCA Reconstruction Sweep")
    parser.add_argument("--pipeline", action="store_true", help="Run PCA + K-Means Subspace Pipeline")
    parser.add_argument("--k", type=int, default=4, help="Number of clusters K (default: 4)")
    parser.add_argument("--components", type=int, default=3, help="Number of PCA components (default: 3)")
    parser.add_argument("--dataset", type=str, default="customers", choices=["customers", "sensors"], help="Dataset selection")

    args = parser.parse_args()
    print_banner()

    if not any([args.all, args.kmeans, args.pca, args.elbow, args.scaling, args.reconstruct, args.pipeline]):
        args.all = True

    if args.all or args.kmeans:
        run_kmeans_demo(dataset=args.dataset, k=args.k)

    if args.all or args.pca:
        run_pca_demo(dataset=args.dataset, n_comp=args.components)

    if args.all or args.elbow:
        run_elbow_demo(dataset=args.dataset)

    if args.all or args.scaling:
        run_scaling_benchmark_demo(dataset=args.dataset, k=args.k)

    if args.all or args.reconstruct:
        run_reconstruction_demo(dataset=args.dataset if not args.all else "sensors")

    if args.all or args.pipeline:
        run_pipeline_demo(dataset=args.dataset, k=args.k, n_pca=2)

    print("\n" + "=" * 78)
    print(" [DONE] CLI RUN COMPLETED. Launch web UI with: uvicorn app:app --port 8175")
    print("=" * 78 + "\n")


if __name__ == "__main__":
    main()
