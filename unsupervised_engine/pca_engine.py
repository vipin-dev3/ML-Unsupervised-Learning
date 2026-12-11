"""
Unsupervised Learning Studio - PCA Dimensionality Reduction Engine
SVD / Eigendecomposition, Scree Plot, Explained Variance Ratio, Component Loadings,
Biplot Projection, and Inverse Reconstruction Error.
"""

from typing import Dict, Any, List, Optional
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error

from .datasets import DatasetRegistry, format_feature_label


class PCAEngine:
    """
    Algorithmic engine for Principal Component Analysis (PCA),
    explained variance analysis, feature loadings, biplots, and reconstruction.
    """

    def __init__(
        self,
        data_path_sensors: Optional[str] = None,
        data_path_customers: Optional[str] = None,
        registry: Optional[DatasetRegistry] = None,
    ):
        if registry is not None:
            self.registry = registry
        else:
            self.registry = DatasetRegistry(
                data_path_customers=data_path_customers,
                data_path_sensors=data_path_sensors,
            )

        self.pca_model: Optional[PCA] = None
        self.scaler: Optional[StandardScaler] = None
        self.is_fitted = False
        self.active_dataset = "sensors"
        self.X_scaled: Optional[np.ndarray] = None
        self.X_pca: Optional[np.ndarray] = None
        self._fitted_models: Dict[str, Dict[str, Any]] = {}

    @property
    def df_sensors(self) -> pd.DataFrame:
        return self.registry.get_dataframe("sensors")

    @property
    def df_customers(self) -> pd.DataFrame:
        return self.registry.get_dataframe("customers")

    @property
    def sensor_features(self) -> List[str]:
        return self.registry.get_features("sensors")

    @property
    def customer_features(self) -> List[str]:
        return self.registry.get_features("customers")

    def fit_pca(
        self,
        dataset: str = "sensors",
        n_components: Optional[int] = None,
        random_state: int = 42,
    ) -> Dict[str, Any]:
        """
        Fits PCA on the specified dataset, extracts full-spectrum eigenvalues,
        explained variance thresholds, component loadings matrix, and 2D/3D projections.
        """
        df = self.registry.get_dataframe(dataset)
        features = self.registry.get_features(dataset)
        X = df[features].values
        n_samples, n_features = X.shape
        max_rank = min(n_samples, n_features)

        if n_components is None or n_components > max_rank:
            n_components = max_rank
        if n_components < 1:
            raise ValueError("n_components must be at least 1.")

        self.active_dataset = dataset

        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        self.scaler = scaler
        self.X_scaled = X_scaled

        # Fit full-rank PCA so scree plot and 80%/90% thresholds are always exact
        full_pca = PCA(n_components=max_rank, random_state=random_state)
        X_pca_full = full_pca.fit_transform(X_scaled)

        # Retained subset view
        pca = PCA(n_components=n_components, random_state=random_state)
        X_pca = pca.fit_transform(X_scaled)
        self.pca_model = pca
        self.X_pca = X_pca
        self.is_fitted = True

        self._fitted_models[dataset] = {
            "scaler": scaler,
            "pca": pca,
            "features": features,
        }

        # Full-spectrum diagnostics
        full_singular_values = [round(float(s), 3) for s in full_pca.singular_values_]
        full_eigenvalues = [
            round(float((s ** 2) / max(n_samples - 1, 1)), 4)
            for s in full_pca.singular_values_
        ]
        full_evr = [round(float(r), 4) for r in full_pca.explained_variance_ratio_]
        full_cum_evr = [round(float(c), 4) for c in np.cumsum(full_pca.explained_variance_ratio_)]

        # Retained slice diagnostics (for CLI & backward compatibility)
        evr = full_evr[:n_components]
        cumulative_evr = full_cum_evr[:n_components]
        singular_values = full_singular_values[:n_components]
        eigenvalues = full_eigenvalues[:n_components]

        # Accurate 80% and 90% variance thresholds from full spectrum
        cum_arr = np.cumsum(full_pca.explained_variance_ratio_)
        k_80 = int(np.argmax(cum_arr >= 0.80)) + 1 if np.any(cum_arr >= 0.80) else max_rank
        k_90 = int(np.argmax(cum_arr >= 0.90)) + 1 if np.any(cum_arr >= 0.90) else max_rank

        # Feature Loadings Matrix (Eigenvector * sqrt(eigenvalue))
        loadings_table = []
        for feat_idx, feat_name in enumerate(features):
            row: Dict[str, Any] = {
                "feature": feat_name,
                "label": format_feature_label(feat_name),
            }
            for comp_idx in range(n_components):
                loading_val = pca.components_[comp_idx, feat_idx] * np.sqrt(pca.explained_variance_[comp_idx])
                row[f"PC{comp_idx + 1}"] = round(float(loading_val), 4)
            loadings_table.append(row)

        # Biplot Vector Coordinates safely computed on full_pca (handles n_components == 1)
        biplot_vectors = []
        for feat_idx, feat_name in enumerate(features):
            pc1_weight = float(full_pca.components_[0, feat_idx])
            pc2_weight = float(full_pca.components_[1, feat_idx]) if max_rank >= 2 else 0.0
            biplot_vectors.append({
                "feature": feat_name,
                "label": format_feature_label(feat_name),
                "vector_x": round(pc1_weight, 4),
                "vector_y": round(pc2_weight, 4),
                "importance": round(float(np.sqrt(pc1_weight ** 2 + pc2_weight ** 2)), 4),
            })
        biplot_vectors.sort(key=lambda x: x["importance"], reverse=True)

        # Sample projections for 2D scatter plot
        sample_step = max(1, n_samples // 800)
        scatter_points = []
        for i in range(0, n_samples, sample_step):
            pt: Dict[str, Any] = {
                "id": i,
                "pc1": round(float(X_pca_full[i, 0]), 3),
                "pc2": round(float(X_pca_full[i, 1]), 3) if max_rank >= 2 else 0.0,
            }
            if max_rank >= 3:
                pt["pc3"] = round(float(X_pca_full[i, 2]), 3)
            scatter_points.append(pt)

        return {
            "dataset": dataset,
            "total_samples": n_samples,
            "original_dimensions": n_features,
            "reduced_dimensions": n_components,
            "explained_variance_ratio": evr,
            "cumulative_variance_ratio": cumulative_evr,
            "full_explained_variance_ratio": full_evr,
            "full_cumulative_variance_ratio": full_cum_evr,
            "singular_values": singular_values,
            "eigenvalues": eigenvalues,
            "full_eigenvalues": full_eigenvalues,
            "components_for_80_pct_variance": k_80,
            "components_for_90_pct_variance": k_90,
            "loadings_table": loadings_table,
            "biplot_vectors": biplot_vectors,
            "scatter_points_preview": scatter_points,
            "feature_names": features,
        }

    def compute_reconstruction_sweep(self, dataset: str = "sensors") -> Dict[str, Any]:
        """
        Sweeps number of components k from 1 to D, reconstructing X_hat
        and measuring Reconstruction Mean Squared Error (MSE).
        """
        df = self.registry.get_dataframe(dataset)
        features = self.registry.get_features(dataset)
        X = df[features].values

        X_scaled = StandardScaler().fit_transform(X)
        n_features = X.shape[1]
        max_rank = min(X.shape[0], n_features)

        reconstruction_errors = []
        for k in range(1, max_rank + 1):
            pca_k = PCA(n_components=k, random_state=42)
            Z_k = pca_k.fit_transform(X_scaled)
            X_hat = pca_k.inverse_transform(Z_k)
            mse = float(mean_squared_error(X_scaled, X_hat))
            cum_var = float(np.sum(pca_k.explained_variance_ratio_))

            reconstruction_errors.append({
                "n_components": k,
                "reconstruction_mse": round(mse, 4),
                "reconstruction_rmse": round(float(np.sqrt(mse)), 4),
                "cumulative_variance_ratio": round(cum_var, 4),
                "compression_ratio_pct": round(((n_features - k) / n_features) * 100.0, 1),
            })

        insight = (
            "Reconstruction error (MSE) decreases monotonically toward 0.0 as k approaches full rank D. "
            "Components beyond the variance elbow capture minor residual variance and measurement noise."
        )

        return {
            "dataset": dataset,
            "original_dimensions": n_features,
            "sweep_results": reconstruction_errors,
            "diagnostic_summary": insight,
            "pedagogical_insight": insight,
        }

    def project_sample(self, features: Dict[str, float], dataset: str = "sensors") -> Dict[str, Any]:
        """
        Projects a custom user sample vector into the learned Principal Component space.
        """
        if dataset not in self._fitted_models:
            self.fit_pca(dataset=dataset)

        state = self._fitted_models[dataset]
        feat_cols = state["features"]
        vec = np.array([[features.get(f, 0.0) for f in feat_cols]], dtype=np.float64)

        vec_scaled = state["scaler"].transform(vec)
        vec_pca = state["pca"].transform(vec_scaled)[0]

        return {
            "dataset": dataset,
            "pc1": round(float(vec_pca[0]), 3),
            "pc2": round(float(vec_pca[1]), 3) if len(vec_pca) >= 2 else 0.0,
            "pc3": round(float(vec_pca[2]), 3) if len(vec_pca) >= 3 else 0.0,
            "all_pc_coordinates": [round(float(c), 3) for c in vec_pca],
            "input_features": features,
        }
