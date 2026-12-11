"""
Automated test suite for Unsupervised Learning Studio engines and FastAPI endpoints.
"""

import asyncio
import io
import os
import sys
import httpx

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app import app
from unsupervised_engine import (
    DatasetRegistry,
    KMeansEngine,
    PCAEngine,
    ClusterEvaluationEngine,
    PipelineEngine,
)


def _request(method: str, path: str, **kwargs) -> httpx.Response:
    async def _run():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as ac:
            return await ac.request(method, path, **kwargs)

    return asyncio.run(_run())


def test_pca_single_component_and_thresholds():
    registry = DatasetRegistry()
    pca = PCAEngine(registry=registry)

    # Regression: n_components=1 previously raised IndexError in biplot_vectors and scatter_points
    res_1 = pca.fit_pca(dataset="customers", n_components=1)
    assert res_1["reduced_dimensions"] == 1
    assert len(res_1["biplot_vectors"]) == 7
    assert len(res_1["scatter_points_preview"]) > 0

    # Regression: 80%/90% thresholds must be computed from full spectrum even when n_components=1
    res_full = pca.fit_pca(dataset="customers", n_components=7)
    assert res_1["components_for_80_pct_variance"] == res_full["components_for_80_pct_variance"]
    assert res_1["components_for_90_pct_variance"] == res_full["components_for_90_pct_variance"]
    assert res_full["components_for_90_pct_variance"] >= res_full["components_for_80_pct_variance"]


def test_pipeline_state_isolation_across_datasets():
    registry = DatasetRegistry()
    pipe = PipelineEngine(registry=registry)

    pipe.run_pca_kmeans_pipeline(dataset="customers", k=4, n_pca_components=2)
    # Switching pipeline to sensors must not corrupt customer what-if inference
    pipe.run_pca_kmeans_pipeline(dataset="sensors", k=3, n_pca_components=2)

    customer_res = pipe.predict_what_if(
        {
            "annual_income_k": 120.0,
            "spending_score_1_100": 85.0,
            "purchase_frequency_monthly": 15.0,
            "avg_order_value_usd": 200.0,
            "return_rate_pct": 6.0,
            "tenure_months": 45.0,
            "loyalty_points_k": 10.0,
        },
        dataset="customers",
    )
    assert customer_res["dataset"] == "customers"
    assert len(customer_res["distances"]) == 4

    sensor_res = pipe.predict_what_if(
        {
            "vibration_hz": 40.0,
            "temperature_c": 90.0,
            "pressure_psi": 72.0,
            "voltage_v": 228.0,
            "current_a": 32.0,
            "rotational_speed_rpm": 3100.0,
            "oil_viscosity_cst": 35.0,
            "acoustic_db": 80.0,
        },
        dataset="sensors",
    )
    assert sensor_res["dataset"] == "sensors"
    assert len(sensor_res["distances"]) == 3


def test_kmeans_and_evaluation_multi_dataset():
    registry = DatasetRegistry()
    km = KMeansEngine(registry=registry)
    ev = ClusterEvaluationEngine(registry=registry)

    res = km.fit_model(
        k=3,
        dataset="sensors",
        x_feature="temperature_c",
        y_feature="vibration_hz",
    )
    assert res["k"] == 3
    assert res["x_feature"] == "temperature_c"
    assert res["y_feature"] == "vibration_hz"
    assert len(res["centroid_points"]) == 3
    assert len(res["scatter_preview"]) == 600

    sil = ev.compute_detailed_silhouette(k=3, dataset="sensors")
    assert sil["k"] == 3
    assert len(sil["cluster_breakdown"]) == 3
    assert len(sil["cluster_breakdown"][0]["sorted_sample_curve"]) > 0


def test_api_endpoints_and_validation():
    assert _request("GET", "/").status_code == 200
    assert _request("GET", "/healthz").json()["status"] == "healthy"
    assert _request("GET", "/api/datasets").status_code == 200
    assert _request("GET", "/api/datasets/customers").status_code == 200
    assert _request("GET", "/api/datasets/unknown").status_code == 400

    r_km = _request("POST", "/api/kmeans/train", json={"dataset": "customers", "k": 4})
    assert r_km.status_code == 200
    assert "centroid_points" in r_km.json()

    r_elbow_bad = _request("POST", "/api/kmeans/elbow", json={"min_k": 6, "max_k": 4})
    assert r_elbow_bad.status_code == 422

    r_elbow = _request("POST", "/api/kmeans/elbow", json={"dataset": "customers", "min_k": 2, "max_k": 7})
    assert r_elbow.status_code == 200
    assert "recommended_k_elbow" in r_elbow.json()

    r_pca = _request("POST", "/api/pca/fit", json={"dataset": "sensors", "n_components": 1})
    assert r_pca.status_code == 200

    r_exp = _request("GET", "/api/export/kmeans/customers")
    assert r_exp.status_code == 200
    assert "cluster_id" in r_exp.text

    r_pipe_exp = _request("GET", "/api/export/pipeline/customers")
    assert r_pipe_exp.status_code == 200
    assert "PC1" in r_pipe_exp.text


def test_custom_csv_upload_flow():
    rows = ["f1,f2,f3,label"]
    for i in range(30):
        rows.append(f"{i * 1.5},{(i % 5) * 3.2},{100 - i},cat_{i % 3}")
    csv_bytes = "\n".join(rows).encode("utf-8")

    r_up = _request(
        "POST",
        "/api/datasets/upload",
        files={"file": ("synthetic_test.csv", io.BytesIO(csv_bytes), "text/csv")},
    )
    assert r_up.status_code == 200
    body = r_up.json()
    assert body["key"] == "custom"
    assert body["dimensions"] == 3
    assert body["records"] == 30

    r_km = _request("POST", "/api/kmeans/train", json={"dataset": "custom", "k": 3})
    assert r_km.status_code == 200
    assert r_km.json()["total_samples"] == 30
