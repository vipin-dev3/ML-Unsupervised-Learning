"""
Unsupervised Learning Studio - Cluster Evaluation & Diagnostics Engine
Detailed Silhouette Analysis, Davies-Bouldin, Calinski-Harabasz, and Feature Scaling Impact Benchmark.
"""

from typing import Dict, Any, List, Optional
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    silhouette_score,
    silhouette_samples,
    davies_bouldin_score,
    calinski_harabasz_score,
)

from .datasets import DatasetRegistry, format_feature_label


class ClusterEvaluationEngine:
    """
    Algorithmic engine for cluster quality validation, silhouette distributions,
    and feature standardization impact experiments.
    """

    def __init__(
        self,
        data_path: Optional[str] = None,
        registry: Optional[DatasetRegistry] = None,
    ):
        if registry is not None:
            self.registry = registry
        elif data_path is not None:
            self.registry = DatasetRegistry(data_path_customers=data_path)
        else:
            self.registry = DatasetRegistry()

    @property
    def df(self) -> pd.DataFrame:
        return self.registry.get_dataframe("customers")

    @property
    def feature_cols(self) -> List[str]:
        return self.registry.get_features("customers")

    def compute_detailed_silhouette(
        self,
        k: int = 4,
        scale_features: bool = True,
        dataset: str = "customers",
    ) -> Dict[str, Any]:
        """
        Computes sample-level silhouette values s(i) and per-cluster average silhouette scores.
        Identifies negative silhouette points indicating overlapping or borderline samples.
        """
        df = self.registry.get_dataframe(dataset)
        features = self.registry.get_features(dataset)
        X = df[features].values
        n_samples = len(X)

        if k < 2 or k >= n_samples:
            raise ValueError(f"k must satisfy 2 <= k < {n_samples}.")

        if scale_features:
            X_proc = StandardScaler().fit_transform(X)
        else:
            X_proc = X.copy()

        km = KMeans(n_clusters=k, init="k-means++", n_init=10, random_state=42)
        labels = km.fit_predict(X_proc)

        global_sil = float(silhouette_score(X_proc, labels))
        sample_sils = silhouette_samples(X_proc, labels)

        cluster_diagnostics = []
        for cid in range(k):
            cluster_mask = labels == cid
            c_samples = sample_sils[cluster_mask]
            c_avg = float(np.mean(c_samples))
            c_neg_count = int(np.sum(c_samples < 0))

            sorted_samples = np.sort(c_samples)
            step = max(1, len(sorted_samples) // 50)
            plot_samples = [round(float(v), 3) for v in sorted_samples[::step]]

            cluster_diagnostics.append({
                "cluster_id": cid,
                "label": f"Cluster {cid}",
                "sample_count": int(np.sum(cluster_mask)),
                "avg_silhouette": round(c_avg, 4),
                "min_silhouette": round(float(np.min(c_samples)), 4),
                "max_silhouette": round(float(np.max(c_samples)), 4),
                "negative_silhouette_count": c_neg_count,
                "is_above_global_average": bool(c_avg >= global_sil),
                "sorted_sample_curve": plot_samples,
            })

        total_neg_samples = int(np.sum(sample_sils < 0))

        return {
            "dataset": dataset,
            "k": k,
            "scaled": scale_features,
            "global_silhouette_score": round(global_sil, 4),
            "total_negative_silhouette_samples": total_neg_samples,
            "pct_negative_samples": round((total_neg_samples / n_samples) * 100.0, 2),
            "cluster_breakdown": cluster_diagnostics,
            "quality_verdict": (
                "Strong Cluster Separation (s >= 0.70)" if global_sil >= 0.70
                else ("Well-Defined Cluster Structure (0.50 <= s < 0.70)" if global_sil >= 0.50
                else ("Moderate Structure (0.25 <= s < 0.50)" if global_sil >= 0.25
                else "Weak / Overlapping Clusters (s < 0.25)"))
            ),
        }

    def compare_feature_scaling_impact(
        self,
        k: int = 4,
        dataset: str = "customers",
    ) -> Dict[str, Any]:
        """
        Empirically compares K-Means clustering on raw unscaled features
        versus Z-score standardized features.
        """
        df = self.registry.get_dataframe(dataset)
        features = self.registry.get_features(dataset)
        X_raw = df[features].values
        n_samples = len(X_raw)

        if k < 2 or k >= n_samples:
            raise ValueError(f"k must satisfy 2 <= k < {n_samples}.")

        # 1. Unscaled K-Means
        km_unscaled = KMeans(n_clusters=k, init="k-means++", n_init=10, random_state=42)
        labels_unscaled = km_unscaled.fit_predict(X_raw)
        sil_unscaled = float(silhouette_score(X_raw, labels_unscaled))
        db_unscaled = float(davies_bouldin_score(X_raw, labels_unscaled))
        ch_unscaled = float(calinski_harabasz_score(X_raw, labels_unscaled))

        raw_vars = np.var(X_raw, axis=0)
        total_var = max(float(np.sum(raw_vars)), 1e-12)
        raw_stds = [round(float(s), 2) for s in np.std(X_raw, axis=0)]
        variance_shares = [round(float(v / total_var) * 100.0, 1) for v in raw_vars]
        dominant_idx = int(np.argmax(raw_vars))
        max_var_feat = features[dominant_idx]
        dominant_share = variance_shares[dominant_idx]

        # 2. Scaled K-Means
        X_scaled = StandardScaler().fit_transform(X_raw)
        km_scaled = KMeans(n_clusters=k, init="k-means++", n_init=10, random_state=42)
        labels_scaled = km_scaled.fit_predict(X_scaled)
        sil_scaled = float(silhouette_score(X_scaled, labels_scaled))
        db_scaled = float(davies_bouldin_score(X_scaled, labels_scaled))
        ch_scaled = float(calinski_harabasz_score(X_scaled, labels_scaled))

        counts_unscaled = [int(c) for c in np.bincount(labels_unscaled, minlength=k)]
        counts_scaled = [int(c) for c in np.bincount(labels_scaled, minlength=k)]

        insight = (
            f"Without standardization, '{format_feature_label(max_var_feat)}' accounts for {dominant_share}% "
            "of total raw variance and dominates Euclidean distance calculations. "
            "Standardizing to zero mean and unit variance gives all features equal geometric weight."
        )

        return {
            "dataset": dataset,
            "k": k,
            "unscaled_pipeline": {
                "silhouette_score": round(sil_unscaled, 4),
                "davies_bouldin_index": round(db_unscaled, 4),
                "calinski_harabasz_score": round(ch_unscaled, 2),
                "cluster_sizes": counts_unscaled,
                "status": f"Dominated by {max_var_feat} ({dominant_share}% var)",
            },
            "scaled_pipeline": {
                "silhouette_score": round(sil_scaled, 4),
                "davies_bouldin_index": round(db_scaled, 4),
                "calinski_harabasz_score": round(ch_scaled, 2),
                "cluster_sizes": counts_scaled,
                "status": "Equal Unit-Variance Weighting",
            },
            "feature_standard_deviations": {
                feat: std_val for feat, std_val in zip(features, raw_stds)
            },
            "feature_variance_shares_pct": {
                feat: share for feat, share in zip(features, variance_shares)
            },
            "dominant_unscaled_feature": max_var_feat,
            "dominant_variance_share_pct": dominant_share,
            "diagnostic_summary": insight,
            "pedagogical_insight": insight,
        }
