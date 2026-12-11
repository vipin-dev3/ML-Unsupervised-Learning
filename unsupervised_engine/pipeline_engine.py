"""
Unsupervised Learning Studio - PCA + K-Means Pipeline Engine
High-D vs PCA Subspace Clustering Benchmark, Joint Biplot Visualization,
and Real-Time Unsupervised Inference.
"""

import io
from typing import Dict, Any, List, Optional
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score

from .datasets import DatasetRegistry, format_feature_label


class PipelineEngine:
    """
    Algorithmic engine executing the pipeline:
    StandardScaler -> PCA (Dimensionality Reduction) -> K-Means (Subspace Clustering).
    Maintains isolated model states per dataset so cross-tab inference never clashes.
    """

    def __init__(
        self,
        data_path_customers: Optional[str] = None,
        data_path_sensors: Optional[str] = None,
        registry: Optional[DatasetRegistry] = None,
    ):
        if registry is not None:
            self.registry = registry
        else:
            self.registry = DatasetRegistry(
                data_path_customers=data_path_customers,
                data_path_sensors=data_path_sensors,
            )

        self.active_dataset = "customers"
        self._pipelines: Dict[str, Dict[str, Any]] = {}
        self.is_trained = False

    def run_pca_kmeans_pipeline(
        self,
        dataset: str = "customers",
        k: int = 4,
        n_pca_components: int = 2,
        random_state: int = 42,
    ) -> Dict[str, Any]:
        """
        Runs full pipeline: Scale -> PCA -> K-Means on PCA Subspace,
        and benchmarks against Full-Space K-Means.
        """
        df = self.registry.get_dataframe(dataset)
        features = self.registry.get_features(dataset)
        X_raw = df[features].values
        n_samples, n_dims = X_raw.shape

        if k < 2 or k >= n_samples:
            raise ValueError(f"k must satisfy 2 <= k < {n_samples}.")

        n_comp = max(1, min(n_pca_components, n_dims))
        self.active_dataset = dataset

        # 1. Pipeline Execution
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X_raw)

        pca = PCA(n_components=n_comp, random_state=random_state)
        X_pca = pca.fit_transform(X_scaled)

        km_pca = KMeans(n_clusters=k, init="k-means++", n_init=10, random_state=random_state)
        labels_pca = km_pca.fit_predict(X_pca)

        # Store full-2D projection coords safely even if n_comp == 1
        pca_2d = PCA(n_components=min(2, n_dims), random_state=random_state).fit(X_scaled)

        # Export dataframe
        export_df = df[features].copy()
        for idx in range(n_comp):
            export_df[f"PC{idx + 1}"] = np.round(X_pca[:, idx], 4)
        export_df["cluster_id"] = labels_pca

        self._pipelines[dataset] = {
            "scaler": scaler,
            "pca": pca,
            "kmeans": km_pca,
            "features": features,
            "n_pca_components": n_comp,
            "k": k,
            "export_df": export_df,
        }
        self.is_trained = True

        # Metrics on PCA Subspace
        sil_pca = float(silhouette_score(X_pca, labels_pca))
        db_pca = float(davies_bouldin_score(X_pca, labels_pca))
        ch_pca = float(calinski_harabasz_score(X_pca, labels_pca))
        inertia_pca = float(km_pca.inertia_)
        evr_total = float(np.sum(pca.explained_variance_ratio_))

        # 2. Benchmark against Full-Dimensional K-Means
        km_full = KMeans(n_clusters=k, init="k-means++", n_init=10, random_state=random_state)
        labels_full = km_full.fit_predict(X_scaled)
        sil_full = float(silhouette_score(X_scaled, labels_full))
        db_full = float(davies_bouldin_score(X_scaled, labels_full))
        ch_full = float(calinski_harabasz_score(X_scaled, labels_full))

        # 3. PCA Centroids & Biplot Vectors
        pca_centroids = [
            {
                "cluster_id": cid,
                "label": f"Cluster {cid}",
                "pc1": round(float(km_pca.cluster_centers_[cid, 0]), 3),
                "pc2": round(float(km_pca.cluster_centers_[cid, 1]), 3) if n_comp >= 2 else 0.0,
                "count": int(np.sum(labels_pca == cid)),
            }
            for cid in range(k)
        ]

        # Scale biplot arrows proportional to data spread in PC1/PC2
        x_scale = float(np.max(np.abs(X_pca[:, 0]))) * 0.78 if n_samples > 0 else 2.5
        y_scale = (
            float(np.max(np.abs(X_pca[:, 1]))) * 0.78
            if n_comp >= 2 and n_samples > 0
            else 2.5
        )
        arrow_scale = max(min(x_scale, y_scale), 1.5)

        biplot_arrows = []
        for feat_idx, feat_name in enumerate(features):
            vx = float(pca.components_[0, feat_idx]) if n_comp >= 2 else float(pca_2d.components_[0, feat_idx])
            vy = float(pca.components_[1, feat_idx]) if n_comp >= 2 else float(pca_2d.components_[1, feat_idx])
            biplot_arrows.append({
                "feature": feat_name,
                "label": format_feature_label(feat_name).split(" (")[0],
                "dx": round(vx * arrow_scale, 3),
                "dy": round(vy * arrow_scale, 3),
                "unit_x": round(vx, 4),
                "unit_y": round(vy, 4),
                "magnitude": round(float(np.sqrt(vx ** 2 + vy ** 2)), 4),
            })
        biplot_arrows.sort(key=lambda x: x["magnitude"], reverse=True)

        # Sample points for 2D UI scatter
        step = max(1, n_samples // 800)
        scatter_points = [
            {
                "id": i,
                "pc1": round(float(X_pca[i, 0]), 3),
                "pc2": round(float(X_pca[i, 1]), 3) if n_comp >= 2 else 0.0,
                "cluster": int(labels_pca[i]),
            }
            for i in range(0, n_samples, step)
        ]

        sil_delta = round(sil_pca - sil_full, 4)
        delta_sign = "+" if sil_delta >= 0 else ""
        verdict = (
            f"Compressing {n_dims}D to {n_comp}D retained {round(evr_total * 100.0, 1)}% of dataset variance. "
            f"Subspace Silhouette shifted by {delta_sign}{sil_delta:.4f} relative to the full {n_dims}D baseline."
        )

        return {
            "dataset": dataset,
            "total_samples": n_samples,
            "original_dimensions": n_dims,
            "reduced_dimensions": n_comp,
            "k_clusters": k,
            "retained_variance_ratio": round(evr_total, 4),
            "retained_variance_pct": round(evr_total * 100.0, 1),
            "compression_ratio_pct": round(((n_dims - n_comp) / n_dims) * 100.0, 1),
            "subspace_metrics": {
                "silhouette_score": round(sil_pca, 4),
                "davies_bouldin_index": round(db_pca, 4),
                "calinski_harabasz_score": round(ch_pca, 2),
                "inertia": round(inertia_pca, 2),
            },
            "full_space_metrics": {
                "silhouette_score": round(sil_full, 4),
                "davies_bouldin_index": round(db_full, 4),
                "calinski_harabasz_score": round(ch_full, 2),
            },
            "centroids": pca_centroids,
            "biplot_vectors": biplot_arrows,
            "scatter_preview": scatter_points,
            "diagnostic_summary": verdict,
            "pedagogical_verdict": verdict,
        }

    def export_pipeline_csv(self, dataset: str = "customers") -> str:
        """Exports the latest PCA + K-Means dataset with PC coordinates and cluster IDs."""
        if dataset not in self._pipelines:
            self.run_pca_kmeans_pipeline(dataset=dataset)
        buf = io.StringIO()
        self._pipelines[dataset]["export_df"].to_csv(buf, index=False)
        return buf.getvalue()

    def predict_what_if(self, features: Dict[str, float], dataset: str = "customers") -> Dict[str, Any]:
        """
        Runs real-time inference on a custom input vector using the isolated
        pipeline fitted for the requested dataset.
        """
        if dataset not in self._pipelines:
            self.run_pca_kmeans_pipeline(dataset=dataset, k=4, n_pca_components=2)

        state = self._pipelines[dataset]
        feat_cols = state["features"]
        vec = np.array([[float(features.get(f, 0.0)) for f in feat_cols]], dtype=np.float64)
        vec_scaled = state["scaler"].transform(vec)
        vec_pca = state["pca"].transform(vec_scaled)[0]

        centroids = state["kmeans"].cluster_centers_
        dists = np.linalg.norm(centroids - vec_pca, axis=1)
        best_cluster = int(np.argmin(dists))

        distance_list = [
            {
                "cluster_id": cid,
                "label": f"Cluster {cid}",
                "distance": round(float(d), 3),
                "is_closest": (cid == best_cluster),
            }
            for cid, d in enumerate(dists)
        ]

        centroid_coords = [
            {
                "cluster_id": cid,
                "label": f"Cluster {cid}",
                "pc1": round(float(centroids[cid, 0]), 3),
                "pc2": round(float(centroids[cid, 1]), 3) if centroids.shape[1] >= 2 else 0.0,
            }
            for cid in range(len(centroids))
        ]

        return {
            "dataset": dataset,
            "assigned_cluster": best_cluster,
            "label": f"Cluster {best_cluster}",
            "pc_coordinates": {
                "pc1": round(float(vec_pca[0]), 3),
                "pc2": round(float(vec_pca[1]), 3) if len(vec_pca) >= 2 else 0.0,
            },
            "centroids": centroid_coords,
            "distance_to_nearest": round(float(dists[best_cluster]), 3),
            "distances": distance_list,
            "input_features": features,
        }
