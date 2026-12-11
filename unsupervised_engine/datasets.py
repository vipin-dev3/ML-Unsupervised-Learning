"""
Unsupervised Learning Studio - Shared Dataset Registry
Centralized loading, validation, statistics, and custom CSV registration
for all clustering and dimensionality reduction engines.
"""

import os
from typing import Dict, Any, List, Optional
import numpy as np
import pandas as pd


FEATURE_DISPLAY_META: Dict[str, Dict[str, str]] = {
    "annual_income_k": {"label": "Annual Income ($k)", "unit": "$k", "prefix": "$", "suffix": "k"},
    "spending_score_1_100": {"label": "Spending Score (1-100)", "unit": "pts", "prefix": "", "suffix": ""},
    "purchase_frequency_monthly": {"label": "Purchase Freq (/mo)", "unit": "/mo", "prefix": "", "suffix": "/mo"},
    "avg_order_value_usd": {"label": "Avg Order Value ($)", "unit": "$", "prefix": "$", "suffix": ""},
    "return_rate_pct": {"label": "Return Rate (%)", "unit": "%", "prefix": "", "suffix": "%"},
    "tenure_months": {"label": "Tenure (Months)", "unit": "mo", "prefix": "", "suffix": " mo"},
    "loyalty_points_k": {"label": "Loyalty Points (k)", "unit": "k", "prefix": "", "suffix": "k"},
    "vibration_hz": {"label": "Vibration (Hz)", "unit": "Hz", "prefix": "", "suffix": " Hz"},
    "temperature_c": {"label": "Temperature (C)", "unit": "C", "prefix": "", "suffix": " C"},
    "pressure_psi": {"label": "Pressure (PSI)", "unit": "PSI", "prefix": "", "suffix": " PSI"},
    "voltage_v": {"label": "Voltage (V)", "unit": "V", "prefix": "", "suffix": " V"},
    "current_a": {"label": "Current (A)", "unit": "A", "prefix": "", "suffix": " A"},
    "rotational_speed_rpm": {"label": "Speed (RPM)", "unit": "RPM", "prefix": "", "suffix": " RPM"},
    "oil_viscosity_cst": {"label": "Oil Viscosity (cSt)", "unit": "cSt", "prefix": "", "suffix": " cSt"},
    "acoustic_db": {"label": "Acoustic (dB)", "unit": "dB", "prefix": "", "suffix": " dB"},
}


def format_feature_label(col: str) -> str:
    """Returns a clean human-readable label for a feature column."""
    if col in FEATURE_DISPLAY_META:
        return FEATURE_DISPLAY_META[col]["label"]
    return col.replace("_", " ").title()


class DatasetRegistry:
    """
    Centralized registry holding built-in and user-uploaded numeric datasets.
    Ensures consistent preprocessing, summary statistics, and feature metadata
    across K-Means, PCA, Cluster Evaluation, and Pipeline engines.
    """

    CUSTOMER_FEATURES = [
        "annual_income_k",
        "spending_score_1_100",
        "purchase_frequency_monthly",
        "avg_order_value_usd",
        "return_rate_pct",
        "tenure_months",
        "loyalty_points_k",
    ]

    SENSOR_FEATURES = [
        "vibration_hz",
        "temperature_c",
        "pressure_psi",
        "voltage_v",
        "current_a",
        "rotational_speed_rpm",
        "oil_viscosity_cst",
        "acoustic_db",
    ]

    def __init__(
        self,
        data_path_customers: Optional[str] = None,
        data_path_sensors: Optional[str] = None,
    ):
        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        customers_path = data_path_customers or os.path.join(base_dir, "data", "customer_segmentation.csv")
        sensors_path = data_path_sensors or os.path.join(base_dir, "data", "sensor_diagnostics.csv")

        df_customers = pd.read_csv(customers_path)
        df_sensors = pd.read_csv(sensors_path)

        self._datasets: Dict[str, Dict[str, Any]] = {
            "customers": {
                "key": "customers",
                "name": "Customer Segmentation",
                "description": "Retail behavioral profiles across income, spending, frequency, AOV, returns, tenure, and loyalty.",
                "df": df_customers,
                "features": self.CUSTOMER_FEATURES,
                "is_custom": False,
                "imputed_cells": 0,
            },
            "sensors": {
                "key": "sensors",
                "name": "Industrial Sensor Diagnostics",
                "description": "Rotating machinery telemetry across vibration, thermal, pressure, electrical, and acoustic channels.",
                "df": df_sensors,
                "features": self.SENSOR_FEATURES,
                "is_custom": False,
                "imputed_cells": 0,
            },
        }

    def list_keys(self) -> List[str]:
        """Returns all registered dataset keys."""
        return list(self._datasets.keys())

    def has_dataset(self, key: str) -> bool:
        """Checks whether a dataset key exists in the registry."""
        return key in self._datasets

    def get_dataset(self, key: str) -> Dict[str, Any]:
        """Retrieves dataset entry by key, raising ValueError if unknown."""
        if key not in self._datasets:
            raise ValueError(f"Unknown dataset '{key}'. Available: {', '.join(self._datasets.keys())}")
        return self._datasets[key]

    def get_dataframe(self, key: str) -> pd.DataFrame:
        """Returns a copy of the dataframe for the given dataset key."""
        return self.get_dataset(key)["df"].copy()

    def get_features(self, key: str) -> List[str]:
        """Returns the ordered list of numeric feature columns for a dataset."""
        return list(self.get_dataset(key)["features"])

    def register_custom_csv(self, name: str, df_raw: pd.DataFrame) -> Dict[str, Any]:
        """
        Validates and registers a custom CSV dataframe under key 'custom'.
        Extracts numeric columns, drops constant columns, and median-imputes sparse NaNs.
        """
        if df_raw.empty:
            raise ValueError("Uploaded CSV contains no rows.")

        numeric_df = df_raw.select_dtypes(include=[np.number]).copy()
        # Drop columns that are completely NaN or zero-variance
        numeric_df = numeric_df.dropna(axis=1, how="all")
        valid_cols = [col for col in numeric_df.columns if numeric_df[col].nunique(dropna=True) > 1]
        numeric_df = numeric_df[valid_cols]

        if len(valid_cols) < 2:
            raise ValueError("Dataset must contain at least 2 non-constant numeric columns.")

        # Drop rows that are completely NaN across numeric features
        numeric_df = numeric_df.dropna(axis=0, how="all").reset_index(drop=True)
        if len(numeric_df) < 10:
            raise ValueError("Dataset must contain at least 10 valid numeric rows.")

        imputed_cells = int(numeric_df.isna().sum().sum())
        if imputed_cells > 0:
            numeric_df = numeric_df.fillna(numeric_df.median(numeric_only=True))

        # Cap extremely large uploads to 5000 rows for responsive interactive computation
        truncated = False
        if len(numeric_df) > 5000:
            numeric_df = numeric_df.iloc[:5000].copy()
            truncated = True

        clean_name = (name or "Custom Dataset").strip()
        self._datasets["custom"] = {
            "key": "custom",
            "name": clean_name,
            "description": f"User-uploaded numeric dataset ({len(numeric_df)} rows, {len(valid_cols)} features).",
            "df": numeric_df,
            "features": valid_cols,
            "is_custom": True,
            "imputed_cells": imputed_cells,
            "truncated": truncated,
        }
        return self.get_summary("custom")

    def get_summary(self, key: str) -> Dict[str, Any]:
        """Computes comprehensive feature statistics, correlation matrix, and slider metadata."""
        entry = self.get_dataset(key)
        df = entry["df"]
        features = entry["features"]
        sub = df[features]

        stats = []
        slider_specs = []
        for col in features:
            series = sub[col]
            col_min = float(series.min())
            col_max = float(series.max())
            col_mean = float(series.mean())
            col_std = float(series.std(ddof=0))
            col_med = float(series.median())
            span = max(col_max - col_min, 1e-6)
            step = round(span / 100.0, 4)
            if span >= 10:
                step = round(span / 50.0, 2)
            elif span >= 1:
                step = round(span / 50.0, 3)

            meta = FEATURE_DISPLAY_META.get(col, {})
            stats.append({
                "feature": col,
                "label": format_feature_label(col),
                "min": round(col_min, 3),
                "q25": round(float(series.quantile(0.25)), 3),
                "median": round(col_med, 3),
                "mean": round(col_mean, 3),
                "q75": round(float(series.quantile(0.75)), 3),
                "max": round(col_max, 3),
                "std": round(col_std, 3),
                "skewness": round(float(series.skew()), 3),
                "missing": int(series.isna().sum()),
            })
            slider_specs.append({
                "feature": col,
                "label": format_feature_label(col),
                "min": round(col_min, 3),
                "max": round(col_max, 3),
                "default": round(col_med, 3),
                "step": max(step, 0.001),
                "prefix": meta.get("prefix", ""),
                "suffix": meta.get("suffix", ""),
            })

        corr = sub.corr().fillna(0.0).round(3)
        corr_matrix = [
            [float(corr.loc[r, c]) for c in features]
            for r in features
        ]

        preview_df = sub.head(12).round(3)
        sample_rows = preview_df.to_dict(orient="records")

        return {
            "key": entry["key"],
            "name": entry["name"],
            "description": entry["description"],
            "is_custom": entry["is_custom"],
            "records": len(df),
            "dimensions": len(features),
            "features": features,
            "feature_labels": {f: format_feature_label(f) for f in features},
            "imputed_cells": entry.get("imputed_cells", 0),
            "feature_stats": stats,
            "slider_specs": slider_specs,
            "correlation_matrix": corr_matrix,
            "sample_rows": sample_rows,
        }

    def list_all_summaries(self) -> List[Dict[str, Any]]:
        """Returns compact metadata list for all registered datasets."""
        return [
            {
                "key": entry["key"],
                "name": entry["name"],
                "description": entry["description"],
                "records": len(entry["df"]),
                "dimensions": len(entry["features"]),
                "features": entry["features"],
                "is_custom": entry["is_custom"],
            }
            for entry in self._datasets.values()
        ]
