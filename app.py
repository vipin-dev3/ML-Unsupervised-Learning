"""
Unsupervised Learning Studio - FastAPI Application Server
Interactive workbench for K-Means Clustering, PCA Dimensionality Reduction,
Cluster Validation Diagnostics, and Subspace Pipelines.
"""

import io
import os
from typing import Dict, Any, Optional, Literal
import pandas as pd
from fastapi import FastAPI, File, UploadFile, HTTPException, Request
from fastapi.responses import JSONResponse, FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, model_validator

from unsupervised_engine import (
    DatasetRegistry,
    KMeansEngine,
    PCAEngine,
    ClusterEvaluationEngine,
    PipelineEngine,
)

app = FastAPI(
    title="Unsupervised Learning Studio",
    description="Interactive Workbench for K-Means Clustering, PCA Dimensionality Reduction & Subspace Pipelines",
    version="2.0.0",
)

# Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TEMPLATES_DIR = os.path.join(BASE_DIR, "templates")
STATIC_DIR = os.path.join(BASE_DIR, "static")

app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

# Shared Registry & Engine Singletons
registry = DatasetRegistry()
kmeans_engine = KMeansEngine(registry=registry)
pca_engine = PCAEngine(registry=registry)
eval_engine = ClusterEvaluationEngine(registry=registry)
pipeline_engine = PipelineEngine(registry=registry)

# Pre-warm baseline models at boot
kmeans_engine.fit_model(k=4, dataset="customers")
pca_engine.fit_pca(dataset="customers", n_components=3)
pipeline_engine.run_pca_kmeans_pipeline(dataset="customers", k=4, n_pca_components=2)


@app.exception_handler(ValueError)
async def value_error_handler(_request: Request, exc: ValueError):
    return JSONResponse(status_code=400, content={"detail": str(exc)})


# -----------------------------------------------------------------------------
# Request Schemas
# -----------------------------------------------------------------------------
class KMeansTrainRequest(BaseModel):
    dataset: str = Field("customers", description="Registered dataset key")
    k: int = Field(4, ge=2, le=10)
    init_method: Literal["k-means++", "random"] = Field("k-means++")
    max_iter: int = Field(300, ge=10, le=1000)
    n_init: int = Field(10, ge=1, le=50)
    scale_features: bool = Field(True)
    x_feature: Optional[str] = Field(None)
    y_feature: Optional[str] = Field(None)


class ElbowRequest(BaseModel):
    dataset: str = Field("customers")
    min_k: int = Field(2, ge=2, le=8)
    max_k: int = Field(9, ge=3, le=12)
    scale_features: bool = Field(True)
    init_method: Literal["k-means++", "random"] = Field("k-means++")

    @model_validator(mode="after")
    def validate_k_range(self):
        if self.max_k <= self.min_k:
            raise ValueError("max_k must be strictly greater than min_k.")
        return self


class PCAFitRequest(BaseModel):
    dataset: str = Field("customers")
    n_components: Optional[int] = Field(None, ge=1, le=20)


class PCAReconstructRequest(BaseModel):
    dataset: str = Field("sensors")


class SilhouetteAnalysisRequest(BaseModel):
    dataset: str = Field("customers")
    k: int = Field(4, ge=2, le=10)
    scale_features: bool = Field(True)


class ScalingBenchmarkRequest(BaseModel):
    dataset: str = Field("customers")
    k: int = Field(4, ge=2, le=10)


class PipelineRunRequest(BaseModel):
    dataset: str = Field("customers")
    k: int = Field(4, ge=2, le=10)
    n_pca_components: int = Field(2, ge=1, le=8)


class WhatIfInferenceRequest(BaseModel):
    dataset: str = Field("customers")
    features: Optional[Dict[str, float]] = None
    # Legacy flat customer fields preserved for backward compatibility
    annual_income_k: Optional[float] = None
    spending_score_1_100: Optional[float] = None
    purchase_frequency_monthly: Optional[float] = None
    avg_order_value_usd: Optional[float] = None
    return_rate_pct: Optional[float] = None
    tenure_months: Optional[float] = None
    loyalty_points_k: Optional[float] = None


# -----------------------------------------------------------------------------
# Web & Health Endpoints
# -----------------------------------------------------------------------------
@app.get("/")
async def serve_index():
    return FileResponse(os.path.join(TEMPLATES_DIR, "index.html"))


@app.get("/healthz")
async def health_check():
    return {
        "status": "healthy",
        "service": "Unsupervised Learning Studio",
        "version": "2.0.0",
        "port": 8175,
        "datasets_loaded": registry.list_keys(),
        "is_kmeans_trained": kmeans_engine.is_trained,
        "is_pca_fitted": pca_engine.is_fitted,
        "is_pipeline_ready": pipeline_engine.is_trained,
    }


@app.get("/api/overview")
async def get_overview():
    return {
        "title": "Unsupervised Learning Studio: Clustering & PCA",
        "version": "2.0.0",
        "key_competencies": [
            "K-Means Clustering & Lloyd's optimization algorithm",
            "K-Means++ centroid dispersion initialization",
            "Within-Cluster Sum of Squares (Inertia / WCSS)",
            "Elbow Method & Silhouette Coefficient analysis",
            "Davies-Bouldin Index & Calinski-Harabasz separation criteria",
            "Feature Standardization impact in distance-based clustering",
            "Principal Component Analysis (PCA) via SVD eigendecomposition",
            "Explained Variance Ratio (EVR), Scree plot & component thresholding",
            "Feature Loadings & PCA Biplot interpretation",
            "Inverse Reconstruction & Compression Error MSE curves",
            "PCA + K-Means Subspace Denoising Pipeline",
        ],
        "datasets": registry.list_all_summaries(),
    }


# -----------------------------------------------------------------------------
# Dataset Explorer & Custom Upload Endpoints
# -----------------------------------------------------------------------------
@app.get("/api/datasets")
async def list_datasets():
    return {"datasets": registry.list_all_summaries()}


@app.get("/api/datasets/{dataset_key}")
async def get_dataset_summary(dataset_key: str):
    return registry.get_summary(dataset_key)


@app.post("/api/datasets/upload")
async def upload_custom_dataset(file: UploadFile = File(...)):
    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Please upload a valid .csv file.")

    raw_bytes = await file.read()
    if len(raw_bytes) > 10 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="CSV file exceeds 10 MB limit.")

    try:
        df = pd.read_csv(io.BytesIO(raw_bytes))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to parse CSV: {exc}") from exc

    base_name = os.path.splitext(os.path.basename(file.filename))[0]
    summary = registry.register_custom_csv(name=base_name, df_raw=df)
    return JSONResponse(content=summary)


# -----------------------------------------------------------------------------
# K-Means Endpoints
# -----------------------------------------------------------------------------
@app.post("/api/kmeans/train")
async def train_kmeans(req: KMeansTrainRequest):
    result = kmeans_engine.fit_model(
        k=req.k,
        init_method=req.init_method,
        max_iter=req.max_iter,
        n_init=req.n_init,
        scale_features=req.scale_features,
        dataset=req.dataset,
        x_feature=req.x_feature,
        y_feature=req.y_feature,
    )
    return JSONResponse(content=result)


@app.post("/api/kmeans/elbow")
async def compute_elbow(req: ElbowRequest):
    result = kmeans_engine.compute_elbow_curve(
        min_k=req.min_k,
        max_k=req.max_k,
        scale_features=req.scale_features,
        dataset=req.dataset,
        init_method=req.init_method,
    )
    return JSONResponse(content=result)


@app.get("/api/export/kmeans/{dataset}")
async def export_kmeans_csv(dataset: str):
    csv_text = kmeans_engine.export_clustered_csv(dataset=dataset)
    return Response(
        content=csv_text,
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="{dataset}_kmeans_clusters.csv"'},
    )


# -----------------------------------------------------------------------------
# PCA Endpoints
# -----------------------------------------------------------------------------
@app.post("/api/pca/fit")
async def fit_pca(req: PCAFitRequest):
    result = pca_engine.fit_pca(
        dataset=req.dataset,
        n_components=req.n_components,
    )
    return JSONResponse(content=result)


@app.post("/api/pca/reconstruction")
async def reconstruct_sweep(req: PCAReconstructRequest):
    result = pca_engine.compute_reconstruction_sweep(dataset=req.dataset)
    return JSONResponse(content=result)


# -----------------------------------------------------------------------------
# Cluster Diagnostics & Evaluation Endpoints
# -----------------------------------------------------------------------------
@app.post("/api/cluster/silhouette-analysis")
async def silhouette_analysis(req: SilhouetteAnalysisRequest):
    result = eval_engine.compute_detailed_silhouette(
        k=req.k,
        scale_features=req.scale_features,
        dataset=req.dataset,
    )
    return JSONResponse(content=result)


@app.post("/api/cluster/scaling-benchmark")
async def scaling_benchmark(req: ScalingBenchmarkRequest):
    result = eval_engine.compare_feature_scaling_impact(
        k=req.k,
        dataset=req.dataset,
    )
    return JSONResponse(content=result)


# -----------------------------------------------------------------------------
# Pipeline & What-If Inference Endpoints
# -----------------------------------------------------------------------------
@app.post("/api/pipeline/run")
async def run_pipeline(req: PipelineRunRequest):
    result = pipeline_engine.run_pca_kmeans_pipeline(
        dataset=req.dataset,
        k=req.k,
        n_pca_components=req.n_pca_components,
    )
    return JSONResponse(content=result)


@app.post("/api/pipeline/what-if")
async def predict_what_if(req: WhatIfInferenceRequest):
    if req.features is not None:
        feature_map = req.features
    else:
        feature_map = {
            k: v
            for k, v in {
                "annual_income_k": req.annual_income_k,
                "spending_score_1_100": req.spending_score_1_100,
                "purchase_frequency_monthly": req.purchase_frequency_monthly,
                "avg_order_value_usd": req.avg_order_value_usd,
                "return_rate_pct": req.return_rate_pct,
                "tenure_months": req.tenure_months,
                "loyalty_points_k": req.loyalty_points_k,
            }.items()
            if v is not None
        }
    result = pipeline_engine.predict_what_if(feature_map, dataset=req.dataset)
    return JSONResponse(content=result)


@app.get("/api/export/pipeline/{dataset}")
async def export_pipeline_csv(dataset: str):
    csv_text = pipeline_engine.export_pipeline_csv(dataset=dataset)
    return Response(
        content=csv_text,
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="{dataset}_pca_kmeans_subspace.csv"'},
    )


if __name__ == "__main__":
    import uvicorn

    port = int(os.environ.get("PORT", "8175"))
    uvicorn.run("app:app", host="0.0.0.0", port=port, reload=False)
