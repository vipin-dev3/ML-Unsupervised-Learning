# Unsupervised Learning Studio

Interactive machine learning workbench for **K-Means Clustering**, **Principal Component Analysis (PCA)**, **Cluster Validation Diagnostics**, and **Subspace Pipelines**.

---

## 1. Key Capabilities

- **K-Means Clustering:** Lloyd's algorithm with `k-means++` or random initialization, configurable `K` (`2..10`), `max_iter`, Z-score standardization toggle, configurable 2D scatter axes with centroid overlays, and clustered CSV export.
- **PCA Dimensionality Reduction:** Full-spectrum SVD eigendecomposition, Scree plot with 80% and 90% variance cutoffs, dynamic component loadings matrix, PC1 vs PC2 score scatter, and inverse reconstruction MSE sweep.
- **Cluster Diagnostics:** Dual-axis Elbow (chord-distance knee detection) & Silhouette sweep, sample-level Silhouette distribution diagram, and unscaled vs standardized feature scaling sensitivity benchmark with raw variance-share visualization.
- **PCA + K-Means Pipeline:** End-to-end `StandardScaler -> PCA -> K-Means` subspace benchmark against full-dimensional clustering, interactive 2D PCA Biplot with loading vector arrows, and subspace CSV export.
- **What-If Inference Sandbox:** Real-time observation projection into `(PC1, PC2)` subspace with dynamic dataset sliders, archetype presets, live projection plot, and Euclidean distance ranking to all cluster centroids.
- **Data Explorer & Custom CSV Import:** Upload any numeric `.csv` dataset (auto-validated and median-imputed for sparse missing values), inspect summary statistics, Pearson correlation heatmap, and sample rows across all workbench tabs.

---

## 2. Project Structure

```
ML-Unsupervised Learning/
├── app.py                              # FastAPI server & REST APIs (default port 8175)
├── demo_cli.py                         # Command-line runner (--all or per-module flags)
├── requirements.txt                    # Python dependencies
├── run.sh                              # Unix/macOS launch script
├── data/
│   ├── customer_segmentation.csv       # 600 customer records, 7 features
│   └── sensor_diagnostics.csv          # 600 industrial telemetry records, 8 features
├── unsupervised_engine/
│   ├── __init__.py                     # Package exports
│   ├── datasets.py                     # Shared DatasetRegistry, stats, correlation, CSV import
│   ├── kmeans_engine.py                # K-Means fitting, elbow knee detection, CSV export
│   ├── pca_engine.py                   # Full-spectrum PCA, loadings, reconstruction MSE sweep
│   ├── cluster_evaluation_engine.py    # Detailed silhouette curves & scaling benchmark
│   └── pipeline_engine.py              # Isolated per-dataset PCA + K-Means & inference
├── static/
│   ├── css/style.css                   # Precision dark/light workbench theme
│   └── js/main.js                      # Interactive client, Chart.js plugins & biplot rendering
├── templates/
│   └── index.html                      # 6-tab workbench UI
└── tests/
    └── test_engines_and_api.py         # Automated engine & API test suite
```

---

## 3. Running Locally

### Web Workbench
```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt
python app.py
```
Open `http://localhost:8175` in your browser.

### Command Line Interface
```bash
python demo_cli.py --all
python demo_cli.py --kmeans --dataset sensors --k 3
python demo_cli.py --pca --dataset customers --components 3
python demo_cli.py --elbow --dataset customers
python demo_cli.py --scaling --dataset customers
python demo_cli.py --reconstruct --dataset sensors
python demo_cli.py --pipeline --dataset customers --k 4
```

### Automated Tests
```bash
pytest -v
```
