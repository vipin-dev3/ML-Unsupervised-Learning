"""
Unsupervised Learning Studio - K-Means Clustering Engine
Lloyd's algorithm, K-Means++, Inertia (WCSS), Silhouette Score, Elbow Sweep, and Cluster Profiling.
"""

import io
from typing import Dict, Any, List, Optional
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score

from .datasets import DatasetRegistry, format_feature_label


class KMeansEngine:
    """
    Algorithmic engine for K-Means Clustering, Elbow optimization,
    cluster centroid profiling, and cluster assignment.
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

        self.active_dataset = "customers"
        self.scaler: Optional[StandardScaler] = None
        self.model: Optional[KMeans] = None
        self.is_trained = False
        self.current_k = 4
        self.cluster_labels: Optional[np.ndarray] = None
        self.X_scaled: Optional[np.ndarray] = None
        self._last_fits: Dict[str, Dict[str, Any]] = {}

    @property
    def df(self) -> pd.DataFrame:
        return self.registry.get_dataframe(self.active_dataset)

    @property
    def feature_cols(self) -> List[str]:
        return self.registry.get_features(self.active_dataset)

    @staticmethod
    def _describe_cluster_profile(
        dataset: str,
        cid: int,
        centroid_dict: Dict[str, float],
        feature_medians: Dict[str, float],
        features: List[str],
    ) -> str:
        """Generates a clear, dataset-aware segment description for a cluster centroid."""
        if dataset == "customers" and "annual_income_k" in centroid_dict and "spending_score_1_100" in centroid_dict:
            income = centroid_dict["annual_income_k"]
            spend = centroid_dict["spending_score_1_100"]
            ret = centroid_dict.get("return_rate_pct", 0.0)
            if income > 80 and spend > 60:
                return "Affluent High-Spenders (High Income, High Spend)"
            if income < 50 and spend < 40:
                return "Value-Focused Segment (Low Income, Low Spend)"
            if income < 65 and spend > 65:
                return "Frequent Trend Buyers (Moderate Income, High Spend)"
            if income > 80 and spend < 40:
                return "Conservative High-Earners (High Income, Low Spend)"
            if ret > 18:
                return f"High-Return Mid-Tier Segment #{cid + 1}"
            return f"Balanced Mid-Market Segment #{cid + 1}"

        # Generic relative-to-median profile for sensors & custom datasets
        elevated = []
        subdued = []
        for feat in features:
            med = feature_medians.get(feat, 0.0)
            val = centroid_dict[feat]
            if med != 0:
                rel = (val - med) / abs(med)
                if rel >= 0.18:
                    elevated.append(format_feature_label(feat).split(" (")[0])
                elif rel <= -0.18:
                    subdued.append(format_feature_label(feat).split(" (")[0])

        parts = []
        if elevated:
            parts.append("High " + ", ".join(elevated[:2]))
        if subdued:
            parts.append("Low " + ", ".join(subdued[:2]))
        return " | ".join(parts) if parts else f"Nominal Baseline Regime #{cid + 1}"

    def fit_model(
        self,
        k: int = 4,
        init_method: str = "k-means++",
        max_iter: int = 300,
        n_init: int = 10,
        scale_features: bool = True,
        dataset: str = "customers",
        x_feature: Optional[str] = None,
        y_feature: Optional[str] = None,
        random_state: int = 42,
    ) -> Dict[str, Any]:
        """
        Fits K-Means model on the selected dataset, calculates cluster metrics,
        and generates human-interpretable centroid profiles.
        """
        if init_method not in ("k-means++", "random"):
            raise ValueError("init_method must be 'k-means++' or 'random'.")

        df = self.registry.get_dataframe(dataset)
        features = self.registry.get_features(dataset)
        X = df[features].values
        n_samples = len(X)

        if k < 2 or k >= n_samples:
            raise ValueError(f"k must satisfy 2 <= k < {n_samples}.")

        self.active_dataset = dataset
        self.current_k = k

        if scale_features:
            scaler = StandardScaler()
            X_proc = scaler.fit_transform(X)
        else:
            scaler = None
            X_proc = X.copy()

        model = KMeans(
            n_clusters=k,
            init=init_method,
            max_iter=max_iter,
            n_init=n_init,
            random_state=random_state,
        )
        labels = model.fit_predict(X_proc)

        self.scaler = scaler
        self.model = model
        self.cluster_labels = labels
        self.X_scaled = X_proc
        self.is_trained = True

        # Core Clustering Metrics
        inertia = float(model.inertia_)
        sil_score = float(silhouette_score(X_proc, labels))
        db_score = float(davies_bouldin_score(X_proc, labels))
        ch_score = float(calinski_harabasz_score(X_proc, labels))

        # Centroids in original unscaled space
        if scale_features and scaler is not None:
            centroids_orig = scaler.inverse_transform(model.cluster_centers_)
        else:
            centroids_orig = model.cluster_centers_

        feature_medians = {feat: float(df[feat].median()) for feat in features}

        # Cluster Profiling
        cluster_profiles = []
        cluster_counts = np.bincount(labels, minlength=k)

        for cid in range(k):
            count = int(cluster_counts[cid])
            pct = round((count / n_samples) * 100.0, 1)
            centroid_dict = {
                feat: round(float(val), 2)
                for feat, val in zip(features, centroids_orig[cid])
            }
            persona = self._describe_cluster_profile(
                dataset=dataset,
                cid=cid,
                centroid_dict=centroid_dict,
                feature_medians=feature_medians,
                features=features,
            )

            cluster_profiles.append({
                "cluster_id": cid,
                "label": f"Cluster {cid}",
                "persona": persona,
                "sample_count": count,
                "percentage": pct,
                "centroid_features": centroid_dict,
            })

        # Configurable 2D scatter axes (defaults to first 2 features)
        x_col = x_feature if x_feature in features else features[0]
        y_col = y_feature if y_feature in features else features[1]
        x_idx = features.index(x_col)
        y_idx = features.index(y_col)

        step = max(1, n_samples // 1000)
        scatter_sample = [
            {
                "x": round(float(df[x_col].iloc[i]), 3),
                "y": round(float(df[y_col].iloc[i]), 3),
                "cluster": int(labels[i]),
                "id": i,
            }
            for i in range(0, n_samples, step)
        ]

        centroid_points = [
            {
                "cluster_id": cid,
                "label": f"Cluster {cid}",
                "x": round(float(centroids_orig[cid, x_idx]), 3),
                "y": round(float(centroids_orig[cid, y_idx]), 3),
            }
            for cid in range(k)
        ]

        # Store for CSV export
        export_df = df[features].copy()
        export_df["cluster_id"] = labels
        self._last_fits[dataset] = {
            "df": export_df,
            "model": model,
            "scaler": scaler,
            "features": features,
        }

        return {
            "dataset": dataset,
            "k": k,
            "init_method": init_method,
            "max_iter": max_iter,
            "scaled": scale_features,
            "total_samples": n_samples,
            "x_feature": x_col,
            "y_feature": y_col,
            "x_label": format_feature_label(x_col),
            "y_label": format_feature_label(y_col),
            "feature_labels": {f: format_feature_label(f) for f in features},
            "metrics": {
                "inertia": round(inertia, 2),
                "silhouette_score": round(sil_score, 4),
                "davies_bouldin_index": round(db_score, 4),
                "calinski_harabasz_score": round(ch_score, 2),
                "iterations_to_converge": int(model.n_iter_),
            },
            "cluster_profiles": cluster_profiles,
            "scatter_preview": scatter_sample,
            "centroid_points": centroid_points,
            "feature_names": features,
        }

    def export_clustered_csv(self, dataset: str = "customers") -> str:
        """Exports the latest K-Means clustered dataset as a CSV string."""
        if dataset not in self._last_fits:
            self.fit_model(dataset=dataset)
        buf = io.StringIO()
        self._last_fits[dataset]["df"].to_csv(buf, index=False)
        return buf.getvalue()

    @staticmethod
    def _detect_elbow_k(k_values: List[int], inertias: List[float]) -> int:
        """Finds the elbow knee point using maximum perpendicular chord distance."""
        if len(k_values) < 3:
            return k_values[0]
        pts = np.column_stack([
            np.linspace(0.0, 1.0, len(k_values)),
            (np.array(inertias) - min(inertias)) / max(max(inertias) - min(inertias), 1e-9),
        ])
        start, end = pts[0], pts[-1]
        line_vec = end - start
        line_len = np.linalg.norm(line_vec)
        if line_len == 0:
            return k_values[0]
        unit_vec = line_vec / line_len
        vecs = pts - start
        proj = np.outer(np.dot(vecs, unit_vec), unit_vec)
        dists = np.linalg.norm(vecs - proj, axis=1)
        return k_values[int(np.argmax(dists))]

    def compute_elbow_curve(
        self,
        min_k: int = 2,
        max_k: int = 9,
        scale_features: bool = True,
        dataset: str = "customers",
        init_method: str = "k-means++",
        random_state: int = 42,
    ) -> Dict[str, Any]:
        """
        Runs Elbow Method sweep across K range, computing Inertia (WCSS),
        Silhouette scores, and Davies-Bouldin Index to pinpoint optimal K.
        """
        df = self.registry.get_dataframe(dataset)
        features = self.registry.get_features(dataset)
        X = df[features].values
        n_samples = len(X)

        if min_k < 2:
            raise ValueError("min_k must be at least 2.")
        if max_k <= min_k:
            raise ValueError("max_k must be strictly greater than min_k.")
        max_k = min(max_k, n_samples - 1)

        if scale_features:
            X_proc = StandardScaler().fit_transform(X)
        else:
            X_proc = X.copy()

        k_values = list(range(min_k, max_k + 1))
        inertias = []
        silhouettes = []
        db_scores = []
        ch_scores = []

        for k in k_values:
            km = KMeans(n_clusters=k, init=init_method, n_init=10, random_state=random_state)
            km_labels = km.fit_predict(X_proc)
            inertias.append(round(float(km.inertia_), 2))
            silhouettes.append(round(float(silhouette_score(X_proc, km_labels)), 4))
            db_scores.append(round(float(davies_bouldin_score(X_proc, km_labels)), 4))
            ch_scores.append(round(float(calinski_harabasz_score(X_proc, km_labels)), 2))

        best_k_sil = k_values[int(np.argmax(silhouettes))]
        best_k_db = k_values[int(np.argmin(db_scores))]
        elbow_k = self._detect_elbow_k(k_values, inertias)

        inertia_drops = [0.0]
        for i in range(1, len(inertias)):
            prev = inertias[i - 1]
            curr = inertias[i]
            pct_drop = round(((prev - curr) / max(prev, 1e-9)) * 100.0, 1)
            inertia_drops.append(pct_drop)

        summary = (
            f"Chord-distance elbow occurs at K={elbow_k}; Silhouette peaks at K={best_k_sil} "
            f"(s={max(silhouettes):.4f}) and Davies-Bouldin is lowest at K={best_k_db} "
            f"(DBI={min(db_scores):.4f})."
        )

        return {
            "dataset": dataset,
            "scaled": scale_features,
            "k_values": k_values,
            "inertias": inertias,
            "inertia_drops_pct": inertia_drops,
            "silhouette_scores": silhouettes,
            "davies_bouldin_scores": db_scores,
            "calinski_harabasz_scores": ch_scores,
            "recommended_k_silhouette": best_k_sil,
            "recommended_k_elbow": elbow_k,
            "recommended_k_davies_bouldin": best_k_db,
            "diagnostic_summary": summary,
            "pedagogical_explanation": summary,
        }

    def assign_sample(self, features: Dict[str, float], dataset: Optional[str] = None) -> Dict[str, Any]:
        """
        Assigns a new unlabelled sample to the nearest cluster centroid
        and calculates Euclidean distances to all centroids.
        """
        target_ds = dataset or self.active_dataset
        if target_ds not in self._last_fits:
            self.fit_model(dataset=target_ds)

        fit_state = self._last_fits[target_ds]
        feat_cols = fit_state["features"]
        model = fit_state["model"]
        scaler = fit_state["scaler"]

        vec = np.array([[features.get(f, 0.0) for f in feat_cols]], dtype=np.float64)
        vec_proc = scaler.transform(vec) if scaler is not None else vec

        cluster_id = int(model.predict(vec_proc)[0])
        distances = np.linalg.norm(model.cluster_centers_ - vec_proc, axis=1)

        distance_breakdown = [
            {
                "cluster_id": cid,
                "label": f"Cluster {cid}",
                "distance": round(float(d), 3),
                "is_closest": (cid == cluster_id),
            }
            for cid, d in enumerate(distances)
        ]

        return {
            "dataset": target_ds,
            "assigned_cluster": cluster_id,
            "label": f"Cluster {cluster_id}",
            "distance_to_nearest_centroid": round(float(distances[cluster_id]), 3),
            "distances_to_all_centroids": distance_breakdown,
            "input_features": features,
        }
