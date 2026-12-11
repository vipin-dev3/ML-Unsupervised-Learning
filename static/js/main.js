/**
 * Unsupervised Learning Studio - Interactive Workbench Client
 * Handles multi-dataset state, custom CSV uploads, Chart.js plugins (Biplot vectors),
 * Silhouette profile charts, dynamic What-If sliders, and theme switching.
 */

document.addEventListener("DOMContentLoaded", () => {
    // -----------------------------------------------------------------
    // Palette & Chart Theme Helpers
    // -----------------------------------------------------------------
    const CLUSTER_COLORS = [
        "#0ea5e9", // Sky
        "#10b981", // Emerald
        "#f59e0b", // Amber
        "#8b5cf6", // Violet
        "#ef4444", // Red
        "#ec4899", // Pink
        "#14b8a6", // Teal
        "#6366f1", // Indigo
        "#84cc16", // Lime
        "#f97316", // Orange
    ];

    function hexToRgba(hex, alpha) {
        const clean = hex.replace("#", "");
        const r = parseInt(clean.substring(0, 2), 16);
        const g = parseInt(clean.substring(2, 4), 16);
        const b = parseInt(clean.substring(4, 6), 16);
        return `rgba(${r}, ${g}, ${b}, ${alpha})`;
    }

    function getThemeColors() {
        const styles = getComputedStyle(document.documentElement);
        return {
            grid: styles.getPropertyValue("--chart-grid").trim() || "rgba(255,255,255,0.06)",
            tick: styles.getPropertyValue("--chart-tick").trim() || "#94a3b8",
            textPrimary: styles.getPropertyValue("--text-primary").trim() || "#f1f5f9",
            accent: styles.getPropertyValue("--accent").trim() || "#0ea5e9",
            success: styles.getPropertyValue("--success").trim() || "#10b981",
            danger: styles.getPropertyValue("--danger").trim() || "#ef4444",
            surface: styles.getPropertyValue("--bg-surface").trim() || "#121821",
        };
    }

    // -----------------------------------------------------------------
    // Global State & Chart Instances
    // -----------------------------------------------------------------
    const state = {
        datasets: [],
        summaries: {},
        lastPipelineData: null,
        lastWhatIfData: null,
        charts: {
            kmeansScatter: null,
            scree: null,
            reconstruction: null,
            pcaScatter: null,
            elbow: null,
            silhouetteProfile: null,
            varianceShare: null,
            biplot: null,
            whatifProjection: null,
        },
    };

    // -----------------------------------------------------------------
    // Toast Notification Utility
    // -----------------------------------------------------------------
    function showToast(message, type = "info") {
        const container = document.getElementById("toast-container");
        const toast = document.createElement("div");
        toast.className = `toast ${type}`;
        toast.textContent = message;
        container.appendChild(toast);
        setTimeout(() => {
            toast.remove();
        }, 4200);
    }

    async function apiFetch(url, options = {}) {
        const response = await fetch(url, options);
        const data = await response.json();
        if (!response.ok) {
            throw new Error(data.detail || `Request failed (${response.status})`);
        }
        return data;
    }

    // -----------------------------------------------------------------
    // Theme Toggle
    // -----------------------------------------------------------------
    const btnThemeToggle = document.getElementById("btn-theme-toggle");
    const iconSun = document.getElementById("icon-theme-sun");
    const iconMoon = document.getElementById("icon-theme-moon");

    function applyTheme(theme) {
        document.documentElement.setAttribute("data-theme", theme);
        localStorage.setItem("uls_theme", theme);
        iconSun.style.display = theme === "dark" ? "block" : "none";
        iconMoon.style.display = theme === "light" ? "block" : "none";
    }

    const savedTheme = localStorage.getItem("uls_theme") || "dark";
    applyTheme(savedTheme);

    btnThemeToggle.addEventListener("click", () => {
        const current = document.documentElement.getAttribute("data-theme") || "dark";
        const next = current === "dark" ? "light" : "dark";
        applyTheme(next);
        // Re-render active views with updated grid/tick colors
        fitKMeansModel();
        fitPCAModel();
        runAllDiagnostics();
        runPipeline();
    });

    // -----------------------------------------------------------------
    // Tab Navigation
    // -----------------------------------------------------------------
    const tabButtons = document.querySelectorAll(".tab-btn");
    const tabPanes = document.querySelectorAll(".tab-pane");

    tabButtons.forEach((btn) => {
        btn.addEventListener("click", () => {
            tabButtons.forEach((b) => b.classList.remove("active"));
            tabPanes.forEach((p) => p.classList.remove("active"));
            btn.classList.add("active");
            const pane = document.getElementById(btn.getAttribute("data-tab"));
            if (pane) pane.classList.add("active");
        });
    });

    // -----------------------------------------------------------------
    // Dataset Registry Sync & Custom CSV Upload
    // -----------------------------------------------------------------
    async function refreshDatasets(selectKey = null) {
        try {
            const data = await apiFetch("/api/datasets");
            state.datasets = data.datasets;

            document.querySelectorAll(".dataset-selector").forEach((selectEl) => {
                const prevVal = selectKey || selectEl.value || "customers";
                selectEl.innerHTML = "";
                state.datasets.forEach((ds) => {
                    const opt = document.createElement("option");
                    opt.value = ds.key;
                    opt.textContent = `${ds.name} (${ds.dimensions}D, ${ds.records} rows)`;
                    selectEl.appendChild(opt);
                });
                const exists = state.datasets.some((ds) => ds.key === prevVal);
                selectEl.value = exists ? prevVal : "customers";
            });
        } catch (err) {
            showToast(`Failed to load datasets: ${err.message}`, "error");
        }
    }

    async function ensureDatasetSummary(key) {
        if (!state.summaries[key] || key === "custom") {
            state.summaries[key] = await apiFetch(`/api/datasets/${encodeURIComponent(key)}`);
        }
        return state.summaries[key];
    }

    async function handleCsvUpload(file) {
        if (!file) return;
        const formData = new FormData();
        formData.append("file", file);
        try {
            const summary = await apiFetch("/api/datasets/upload", {
                method: "POST",
                body: formData,
            });
            state.summaries["custom"] = summary;
            await refreshDatasets("custom");
            await syncKMeansAxes("custom");
            await syncPCAComponentOptions("custom");
            await syncPipelineComponentOptions("custom");
            await renderExplorer("custom");
            await buildSandboxControls("custom");
            await fitKMeansModel();
            await fitPCAModel();
            await runAllDiagnostics();
            await runPipeline();
            showToast(
                `Imported "${summary.name}" (${summary.records} rows, ${summary.dimensions} numeric features).`,
                "success"
            );
        } catch (err) {
            showToast(`CSV import failed: ${err.message}`, "error");
        }
    }

    ["header-csv-upload", "explorer-csv-upload"].forEach((id) => {
        const input = document.getElementById(id);
        if (input) {
            input.addEventListener("change", (e) => {
                const file = e.target.files[0];
                if (file) handleCsvUpload(file);
                e.target.value = "";
            });
        }
    });

    // -----------------------------------------------------------------
    // [1] K-MEANS CLUSTERING LAB
    // -----------------------------------------------------------------
    const kmDatasetEl = document.getElementById("km-dataset");
    const kmXAxisEl = document.getElementById("km-x-axis");
    const kmYAxisEl = document.getElementById("km-y-axis");
    const btnFitKMeans = document.getElementById("btn-fit-kmeans");
    const btnExportKMeans = document.getElementById("btn-export-kmeans");

    async function syncKMeansAxes(datasetKey) {
        const summary = await ensureDatasetSummary(datasetKey);
        const features = summary.features;
        const labels = summary.feature_labels;
        document.getElementById("km-dataset-badge").textContent = `${summary.records} records \u00B7 ${summary.dimensions} features`;

        [kmXAxisEl, kmYAxisEl].forEach((sel, idx) => {
            const prev = sel.value;
            sel.innerHTML = "";
            features.forEach((f) => {
                const opt = document.createElement("option");
                opt.value = f;
                opt.textContent = labels[f] || f;
                sel.appendChild(opt);
            });
            sel.value = features.includes(prev) ? prev : features[Math.min(idx, features.length - 1)];
        });
    }

    async function fitKMeansModel() {
        btnFitKMeans.disabled = true;
        btnFitKMeans.textContent = "Fitting...";

        try {
            const dataset = kmDatasetEl.value || "customers";
            const payload = {
                dataset,
                k: parseInt(document.getElementById("km-k").value, 10),
                init_method: document.getElementById("km-init").value,
                scale_features: document.getElementById("km-scale").value === "true",
                max_iter: parseInt(document.getElementById("km-max-iter").value, 10) || 300,
                x_feature: kmXAxisEl.value || null,
                y_feature: kmYAxisEl.value || null,
            };

            const data = await apiFetch("/api/kmeans/train", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify(payload),
            });

            const m = data.metrics;
            document.getElementById("km-inertia").textContent = m.inertia.toLocaleString();
            document.getElementById("km-sil").textContent = m.silhouette_score.toFixed(4);
            document.getElementById("km-db").textContent = m.davies_bouldin_index.toFixed(4);
            document.getElementById("km-ch").textContent = m.calinski_harabasz_score.toLocaleString();
            document.getElementById("km-iters").textContent = m.iterations_to_converge;

            renderKMeansCentroidsTable(data);
            renderKMeansScatter(data);
        } catch (err) {
            showToast(`K-Means error: ${err.message}`, "error");
        } finally {
            btnFitKMeans.disabled = false;
            btnFitKMeans.textContent = "Run K-Means Fit";
        }
    }

    function renderKMeansCentroidsTable(data) {
        const table = document.getElementById("km-centroids-table");
        const thead = table.querySelector("thead");
        const tbody = table.querySelector("tbody");
        const displayFeats = data.feature_names.slice(0, 4);

        thead.innerHTML = `
            <tr>
                <th>Cluster</th>
                <th>Count</th>
                <th>Share</th>
                ${displayFeats.map((f) => `<th>${data.feature_labels[f] || f}</th>`).join("")}
                <th>Segment Profile</th>
            </tr>
        `;

        tbody.innerHTML = "";
        data.cluster_profiles.forEach((p, idx) => {
            const c = p.centroid_features;
            const color = CLUSTER_COLORS[idx % CLUSTER_COLORS.length];
            const tr = document.createElement("tr");
            tr.innerHTML = `
                <td><span class="cluster-swatch" style="background:${color};"></span><strong>${p.label}</strong></td>
                <td class="mono">${p.sample_count}</td>
                <td class="mono">${p.percentage}%</td>
                ${displayFeats.map((f) => `<td class="mono">${Number(c[f]).toFixed(2)}</td>`).join("")}
                <td style="color: var(--text-secondary); white-space: normal;">${p.persona}</td>
            `;
            tbody.appendChild(tr);
        });
    }

    function renderKMeansScatter(data) {
        const ctx = document.getElementById("chart-kmeans-scatter").getContext("2d");
        if (state.charts.kmeansScatter) state.charts.kmeansScatter.destroy();
        const theme = getThemeColors();

        const datasets = [];
        for (let cid = 0; cid < data.k; cid++) {
            const color = CLUSTER_COLORS[cid % CLUSTER_COLORS.length];
            const pts = data.scatter_preview
                .filter((p) => p.cluster === cid)
                .map((p) => ({ x: p.x, y: p.y }));
            datasets.push({
                label: `Cluster ${cid}`,
                data: pts,
                backgroundColor: hexToRgba(color, 0.72),
                borderColor: color,
                pointRadius: 3.5,
                pointHoverRadius: 5,
            });
        }

        // Overlay centroids
        datasets.push({
            label: "Centroids",
            data: data.centroid_points.map((c) => ({ x: c.x, y: c.y, label: c.label })),
            backgroundColor: theme.textPrimary,
            borderColor: theme.surface,
            borderWidth: 2,
            pointRadius: 8,
            pointHoverRadius: 10,
            pointStyle: "rectRot",
        });

        state.charts.kmeansScatter = new Chart(ctx, {
            type: "scatter",
            data: { datasets },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: {
                    legend: { labels: { color: theme.tick, boxWidth: 11 } },
                },
                scales: {
                    x: {
                        title: { display: true, text: data.x_label, color: theme.tick },
                        grid: { color: theme.grid },
                        ticks: { color: theme.tick },
                    },
                    y: {
                        title: { display: true, text: data.y_label, color: theme.tick },
                        grid: { color: theme.grid },
                        ticks: { color: theme.tick },
                    },
                },
            },
        });
    }

    kmDatasetEl.addEventListener("change", async () => {
        await syncKMeansAxes(kmDatasetEl.value);
        fitKMeansModel();
    });
    kmXAxisEl.addEventListener("change", fitKMeansModel);
    kmYAxisEl.addEventListener("change", fitKMeansModel);
    btnFitKMeans.addEventListener("click", fitKMeansModel);
    btnExportKMeans.addEventListener("click", () => {
        const ds = kmDatasetEl.value || "customers";
        window.location.href = `/api/export/kmeans/${encodeURIComponent(ds)}`;
        showToast(`Downloading ${ds}_kmeans_clusters.csv`, "success");
    });

    // -----------------------------------------------------------------
    // [2] PCA DIMENSIONALITY LAB
    // -----------------------------------------------------------------
    const pcaDatasetEl = document.getElementById("pca-dataset");
    const pcaCompEl = document.getElementById("pca-components");
    const btnFitPCA = document.getElementById("btn-fit-pca");

    async function syncPCAComponentOptions(datasetKey) {
        const summary = await ensureDatasetSummary(datasetKey);
        const dims = summary.dimensions;
        const prev = parseInt(pcaCompEl.value, 10);
        pcaCompEl.innerHTML = "";
        for (let i = 1; i <= dims; i++) {
            const opt = document.createElement("option");
            opt.value = i;
            opt.textContent = `${i} Component${i > 1 ? "s" : ""}`;
            pcaCompEl.appendChild(opt);
        }
        const target = prev >= 1 && prev <= dims ? prev : Math.min(3, dims);
        pcaCompEl.value = String(target);
        document.getElementById("pca-dataset-badge").textContent = `${summary.dimensions}D -> ${target}D`;
    }

    async function fitPCAModel() {
        btnFitPCA.disabled = true;
        btnFitPCA.textContent = "Computing SVD...";

        try {
            const ds = pcaDatasetEl.value || "customers";
            const nComp = parseInt(pcaCompEl.value, 10) || 3;
            document.getElementById("pca-dataset-badge").textContent = `${nComp} Components Retained`;

            const data = await apiFetch("/api/pca/fit", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ dataset: ds, n_components: nComp }),
            });

            document.getElementById("pca-k80").textContent = `${data.components_for_80_pct_variance} PCs`;
            document.getElementById("pca-k90").textContent = `${data.components_for_90_pct_variance} PCs`;
            document.getElementById("pca-pc1-var").textContent = `${(data.full_explained_variance_ratio[0] * 100).toFixed(1)}%`;
            const retainedCum = data.cumulative_variance_ratio[data.cumulative_variance_ratio.length - 1] || 0;
            document.getElementById("pca-cum-var").textContent = `${(retainedCum * 100).toFixed(1)}%`;

            renderLoadingsTable(data);
            renderScreePlot(
                data.full_explained_variance_ratio,
                data.full_cumulative_variance_ratio,
                data.reduced_dimensions
            );
            renderPCAScatter(data.scatter_points_preview);
            await fetchReconstructionSweep(ds);
        } catch (err) {
            showToast(`PCA error: ${err.message}`, "error");
        } finally {
            btnFitPCA.disabled = false;
            btnFitPCA.textContent = "Compute SVD Decomposition";
        }
    }

    function renderLoadingsTable(data) {
        const table = document.getElementById("pca-loadings-table");
        const thead = table.querySelector("thead");
        const tbody = table.querySelector("tbody");
        const pcCols = Array.from({ length: data.reduced_dimensions }, (_, i) => `PC${i + 1}`);

        thead.innerHTML = `
            <tr>
                <th>Original Feature</th>
                ${pcCols.map((pc) => `<th>${pc}</th>`).join("")}
            </tr>
        `;

        tbody.innerHTML = "";
        data.loadings_table.forEach((row) => {
            const tr = document.createElement("tr");
            const cells = pcCols
                .map((pc) => {
                    const val = row[pc];
                    if (val === undefined || val === null) {
                        return `<td class="mono">--</td>`;
                    }
                    const mag = Math.min(100, Math.round(Math.abs(val) * 100));
                    const barColor = val >= 0 ? "var(--accent)" : "var(--danger)";
                    return `
                        <td class="mono">
                            <div class="loading-cell">
                                <span style="min-width:52px;">${val >= 0 ? "+" : ""}${val.toFixed(3)}</span>
                                <span class="loading-bar-track">
                                    <span class="loading-bar-fill" style="width:${mag}%; background:${barColor}; display:block;"></span>
                                </span>
                            </div>
                        </td>
                    `;
                })
                .join("");
            tr.innerHTML = `<td><strong>${row.label || row.feature}</strong></td>${cells}`;
            tbody.appendChild(tr);
        });
    }

    function renderScreePlot(evr, cumEvr, retainedCount) {
        const ctx = document.getElementById("chart-scree").getContext("2d");
        if (state.charts.scree) state.charts.scree.destroy();
        const theme = getThemeColors();

        const labels = evr.map((_, i) => `PC${i + 1}`);
        const barColors = evr.map((_, i) =>
            i < retainedCount ? hexToRgba(theme.accent, 0.78) : hexToRgba(theme.tick, 0.25)
        );
        const barBorders = evr.map((_, i) => (i < retainedCount ? theme.accent : theme.tick));

        state.charts.scree = new Chart(ctx, {
            type: "bar",
            data: {
                labels,
                datasets: [
                    {
                        label: "Individual Variance (%)",
                        data: evr.map((v) => Number((v * 100).toFixed(1))),
                        backgroundColor: barColors,
                        borderColor: barBorders,
                        borderWidth: 1,
                    },
                    {
                        label: "Cumulative Variance (%)",
                        data: cumEvr.map((v) => Number((v * 100).toFixed(1))),
                        type: "line",
                        borderColor: theme.success,
                        backgroundColor: hexToRgba(theme.success, 0.15),
                        borderWidth: 2,
                        pointRadius: 3.5,
                        fill: false,
                    },
                ],
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: { legend: { labels: { color: theme.tick } } },
                scales: {
                    x: { grid: { color: theme.grid }, ticks: { color: theme.tick } },
                    y: {
                        min: 0,
                        max: 100,
                        title: { display: true, text: "Explained Variance (%)", color: theme.tick },
                        grid: { color: theme.grid },
                        ticks: { color: theme.tick },
                    },
                },
            },
        });
    }

    function renderPCAScatter(points) {
        const ctx = document.getElementById("chart-pca-scatter").getContext("2d");
        if (state.charts.pcaScatter) state.charts.pcaScatter.destroy();
        const theme = getThemeColors();

        state.charts.pcaScatter = new Chart(ctx, {
            type: "scatter",
            data: {
                datasets: [
                    {
                        label: "Observations (PC1, PC2)",
                        data: points.map((p) => ({ x: p.pc1, y: p.pc2 })),
                        backgroundColor: hexToRgba(theme.accent, 0.6),
                        borderColor: theme.accent,
                        pointRadius: 3,
                    },
                ],
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: { legend: { display: false } },
                scales: {
                    x: {
                        title: { display: true, text: "PC1", color: theme.tick },
                        grid: { color: theme.grid },
                        ticks: { color: theme.tick },
                    },
                    y: {
                        title: { display: true, text: "PC2", color: theme.tick },
                        grid: { color: theme.grid },
                        ticks: { color: theme.tick },
                    },
                },
            },
        });
    }

    async function fetchReconstructionSweep(ds) {
        try {
            const data = await apiFetch("/api/pca/reconstruction", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ dataset: ds }),
            });

            const tbody = document.querySelector("#table-reconstruction tbody");
            tbody.innerHTML = "";
            data.sweep_results.forEach((row) => {
                const tr = document.createElement("tr");
                tr.innerHTML = `
                    <td class="mono">k = ${row.n_components}</td>
                    <td class="mono">${row.reconstruction_mse.toFixed(4)}</td>
                    <td class="mono">${row.reconstruction_rmse.toFixed(4)}</td>
                    <td class="mono">${(row.cumulative_variance_ratio * 100).toFixed(1)}%</td>
                    <td class="mono text-success">${row.compression_ratio_pct}%</td>
                `;
                tbody.appendChild(tr);
            });

            const ctx = document.getElementById("chart-reconstruction").getContext("2d");
            if (state.charts.reconstruction) state.charts.reconstruction.destroy();
            const theme = getThemeColors();

            state.charts.reconstruction = new Chart(ctx, {
                type: "line",
                data: {
                    labels: data.sweep_results.map((r) => `k=${r.n_components}`),
                    datasets: [
                        {
                            label: "Reconstruction MSE",
                            data: data.sweep_results.map((r) => r.reconstruction_mse),
                            borderColor: theme.danger,
                            backgroundColor: hexToRgba(theme.danger, 0.12),
                            borderWidth: 2,
                            fill: true,
                            tension: 0.15,
                        },
                    ],
                },
                options: {
                    responsive: true,
                    maintainAspectRatio: false,
                    plugins: { legend: { labels: { color: theme.tick } } },
                    scales: {
                        x: { grid: { color: theme.grid }, ticks: { color: theme.tick } },
                        y: {
                            min: 0,
                            title: { display: true, text: "Mean Squared Error", color: theme.tick },
                            grid: { color: theme.grid },
                            ticks: { color: theme.tick },
                        },
                    },
                },
            });
        } catch (err) {
            showToast(`Reconstruction sweep failed: ${err.message}`, "error");
        }
    }

    pcaDatasetEl.addEventListener("change", async () => {
        await syncPCAComponentOptions(pcaDatasetEl.value);
        fitPCAModel();
    });
    btnFitPCA.addEventListener("click", fitPCAModel);

    // -----------------------------------------------------------------
    // [3] OPTIMAL K & CLUSTER DIAGNOSTICS
    // -----------------------------------------------------------------
    const diagDatasetEl = document.getElementById("diag-dataset");
    const diagKEl = document.getElementById("diag-k");
    const btnRunDiagnostics = document.getElementById("btn-run-diagnostics");

    async function runAllDiagnostics() {
        btnRunDiagnostics.disabled = true;
        btnRunDiagnostics.textContent = "Analyzing...";
        const ds = diagDatasetEl.value || "customers";
        const k = parseInt(diagKEl.value, 10) || 4;

        try {
            await Promise.all([
                runElbowSweep(ds),
                runSilhouetteProfile(ds, k),
                runScalingBenchmark(ds, k),
            ]);
        } finally {
            btnRunDiagnostics.disabled = false;
            btnRunDiagnostics.textContent = "Run Diagnostics";
        }
    }

    async function runElbowSweep(ds) {
        try {
            const data = await apiFetch("/api/kmeans/elbow", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ dataset: ds, min_k: 2, max_k: 9, scale_features: true }),
            });

            document.getElementById("diag-elbow-summary").textContent = data.diagnostic_summary;

            const tbody = document.querySelector("#table-elbow tbody");
            tbody.innerHTML = "";
            data.k_values.forEach((kVal, idx) => {
                const isBestSil = kVal === data.recommended_k_silhouette;
                const isElbow = kVal === data.recommended_k_elbow;
                let badges = "";
                if (isBestSil) badges += `<span class="pill-badge pill-optimal">Peak Sil</span>`;
                if (isElbow) badges += `<span class="pill-badge pill-elbow">Elbow</span>`;

                const tr = document.createElement("tr");
                tr.innerHTML = `
                    <td class="mono">K = ${kVal}${badges}</td>
                    <td class="mono">${data.inertias[idx].toLocaleString()}</td>
                    <td class="mono">${data.inertia_drops_pct[idx]}%</td>
                    <td class="mono ${isBestSil ? "text-success" : ""}">${data.silhouette_scores[idx].toFixed(4)}</td>
                    <td class="mono">${data.davies_bouldin_scores[idx].toFixed(4)}</td>
                `;
                tbody.appendChild(tr);
            });

            const ctx = document.getElementById("chart-elbow").getContext("2d");
            if (state.charts.elbow) state.charts.elbow.destroy();
            const theme = getThemeColors();

            state.charts.elbow = new Chart(ctx, {
                type: "line",
                data: {
                    labels: data.k_values.map((k) => `K=${k}`),
                    datasets: [
                        {
                            label: "Inertia (WCSS)",
                            data: data.inertias,
                            borderColor: theme.accent,
                            backgroundColor: hexToRgba(theme.accent, 0.1),
                            borderWidth: 2,
                            yAxisID: "yInertia",
                        },
                        {
                            label: "Silhouette Score",
                            data: data.silhouette_scores,
                            borderColor: theme.success,
                            backgroundColor: hexToRgba(theme.success, 0.1),
                            borderWidth: 2.5,
                            yAxisID: "ySil",
                        },
                    ],
                },
                options: {
                    responsive: true,
                    maintainAspectRatio: false,
                    plugins: { legend: { labels: { color: theme.tick } } },
                    scales: {
                        x: { grid: { color: theme.grid }, ticks: { color: theme.tick } },
                        yInertia: {
                            type: "linear",
                            position: "left",
                            title: { display: true, text: "Inertia (WCSS)", color: theme.accent },
                            grid: { color: theme.grid },
                            ticks: { color: theme.accent },
                        },
                        ySil: {
                            type: "linear",
                            position: "right",
                            min: 0,
                            max: 1,
                            title: { display: true, text: "Silhouette Score", color: theme.success },
                            grid: { drawOnChartArea: false },
                            ticks: { color: theme.success },
                        },
                    },
                },
            });
        } catch (err) {
            showToast(`Elbow sweep failed: ${err.message}`, "error");
        }
    }

    async function runSilhouetteProfile(ds, k) {
        try {
            const d = await apiFetch("/api/cluster/silhouette-analysis", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ dataset: ds, k, scale_features: true }),
            });

            document.getElementById("diag-sil-verdict").textContent =
                `Global s = ${d.global_silhouette_score.toFixed(4)} (${d.quality_verdict}) \u00B7 Negative samples: ${d.total_negative_silhouette_samples} (${d.pct_negative_samples}%)`;

            // Render Silhouette Profile Chart using sorted_sample_curve
            const ctx = document.getElementById("chart-silhouette-profile").getContext("2d");
            if (state.charts.silhouetteProfile) state.charts.silhouetteProfile.destroy();
            const theme = getThemeColors();

            const labels = [];
            const values = [];
            const barColors = [];
            d.cluster_breakdown.forEach((c, cIdx) => {
                const color = CLUSTER_COLORS[cIdx % CLUSTER_COLORS.length];
                c.sorted_sample_curve.forEach((sVal, ptIdx) => {
                    labels.push(ptIdx === Math.floor(c.sorted_sample_curve.length / 2) ? c.label : "");
                    values.push(sVal);
                    barColors.push(sVal < 0 ? theme.danger : hexToRgba(color, 0.85));
                });
            });

            state.charts.silhouetteProfile = new Chart(ctx, {
                type: "bar",
                data: {
                    labels,
                    datasets: [
                        {
                            label: "Sample Silhouette s(i)",
                            data: values,
                            backgroundColor: barColors,
                            borderWidth: 0,
                            barPercentage: 1.0,
                            categoryPercentage: 1.0,
                        },
                        {
                            label: `Global Avg (${d.global_silhouette_score.toFixed(3)})`,
                            data: values.map(() => d.global_silhouette_score),
                            type: "line",
                            borderColor: theme.textPrimary,
                            borderDash: [5, 4],
                            borderWidth: 1.5,
                            pointRadius: 0,
                        },
                    ],
                },
                options: {
                    responsive: true,
                    maintainAspectRatio: false,
                    plugins: { legend: { labels: { color: theme.tick } } },
                    scales: {
                        x: {
                            grid: { display: false },
                            ticks: { color: theme.tick, autoSkip: false, maxRotation: 0 },
                        },
                        y: {
                            min: -0.3,
                            max: 1,
                            title: { display: true, text: "Silhouette s(i)", color: theme.tick },
                            grid: { color: theme.grid },
                            ticks: { color: theme.tick },
                        },
                    },
                },
            });

            // Mini cluster cards
            const container = document.getElementById("silhouette-breakdown-results");
            container.innerHTML = `<div class="sil-cards-grid">${d.cluster_breakdown
                .map((c, idx) => {
                    const color = CLUSTER_COLORS[idx % CLUSTER_COLORS.length];
                    return `
                        <div class="sil-mini-card">
                            <div style="font-size:0.74rem; font-weight:600;">
                                <span class="cluster-swatch" style="background:${color};"></span>${c.label}
                            </div>
                            <div class="mono" style="font-size:1.05rem; font-weight:700; margin:3px 0;">${c.avg_silhouette.toFixed(3)}</div>
                            <div style="font-size:0.69rem; color:var(--text-muted);">${c.sample_count} pts &middot; ${c.negative_silhouette_count} neg</div>
                        </div>
                    `;
                })
                .join("")}</div>`;
        } catch (err) {
            showToast(`Silhouette analysis failed: ${err.message}`, "error");
        }
    }

    async function runScalingBenchmark(ds, k) {
        try {
            const d = await apiFetch("/api/cluster/scaling-benchmark", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ dataset: ds, k }),
            });

            const container = document.getElementById("scaling-benchmark-results");
            container.innerHTML = `
                <div class="compare-grid">
                    <div class="compare-card bad">
                        <h4 style="color: var(--danger);">Raw Unscaled</h4>
                        <p>Silhouette: <strong class="mono">${d.unscaled_pipeline.silhouette_score.toFixed(4)}</strong></p>
                        <p>Davies-Bouldin: <strong class="mono">${d.unscaled_pipeline.davies_bouldin_index.toFixed(4)}</strong></p>
                        <p style="margin-top:4px; color:var(--danger);">${d.unscaled_pipeline.status}</p>
                    </div>
                    <div class="compare-card good">
                        <h4 style="color: var(--success);">Z-Score Standardized</h4>
                        <p>Silhouette: <strong class="mono">${d.scaled_pipeline.silhouette_score.toFixed(4)}</strong></p>
                        <p>Davies-Bouldin: <strong class="mono">${d.scaled_pipeline.davies_bouldin_index.toFixed(4)}</strong></p>
                        <p style="margin-top:4px; color:var(--success);">${d.scaled_pipeline.status}</p>
                    </div>
                </div>
                <p style="font-size: 0.78rem; color: var(--text-secondary); line-height: 1.5;">${d.diagnostic_summary}</p>
            `;

            const ctx = document.getElementById("chart-variance-share").getContext("2d");
            if (state.charts.varianceShare) state.charts.varianceShare.destroy();
            const theme = getThemeColors();

            const featEntries = Object.entries(d.feature_variance_shares_pct);
            state.charts.varianceShare = new Chart(ctx, {
                type: "bar",
                data: {
                    labels: featEntries.map(([name]) => name),
                    datasets: [
                        {
                            label: "Raw Unscaled Variance Share (%)",
                            data: featEntries.map(([, pct]) => pct),
                            backgroundColor: featEntries.map(([name]) =>
                                name === d.dominant_unscaled_feature
                                    ? hexToRgba(theme.danger, 0.8)
                                    : hexToRgba(theme.accent, 0.55)
                            ),
                            borderWidth: 0,
                        },
                    ],
                },
                options: {
                    indexAxis: "y",
                    responsive: true,
                    maintainAspectRatio: false,
                    plugins: { legend: { labels: { color: theme.tick } } },
                    scales: {
                        x: {
                            min: 0,
                            max: 100,
                            grid: { color: theme.grid },
                            ticks: { color: theme.tick },
                        },
                        y: {
                            grid: { display: false },
                            ticks: { color: theme.tick, font: { size: 10 } },
                        },
                    },
                },
            });
        } catch (err) {
            showToast(`Scaling benchmark failed: ${err.message}`, "error");
        }
    }

    diagDatasetEl.addEventListener("change", runAllDiagnostics);
    diagKEl.addEventListener("change", runAllDiagnostics);
    btnRunDiagnostics.addEventListener("click", runAllDiagnostics);

    // -----------------------------------------------------------------
    // [4] PCA + K-MEANS PIPELINE & BIPLOT
    // -----------------------------------------------------------------
    const pipeDatasetEl = document.getElementById("pipe-dataset");
    const pipeNPcaEl = document.getElementById("pipe-n-pca");
    const btnRunPipeline = document.getElementById("btn-run-pipeline");
    const btnExportPipeline = document.getElementById("btn-export-pipeline");
    const toggleBiplotVectors = document.getElementById("toggle-biplot-vectors");

    async function syncPipelineComponentOptions(datasetKey) {
        const summary = await ensureDatasetSummary(datasetKey);
        const maxComps = Math.min(summary.dimensions, 6);
        const prev = parseInt(pipeNPcaEl.value, 10);
        pipeNPcaEl.innerHTML = "";
        for (let i = 2; i <= maxComps; i++) {
            const opt = document.createElement("option");
            opt.value = i;
            opt.textContent = `${i} Components${i === 2 ? " (PC1, PC2)" : ""}`;
            pipeNPcaEl.appendChild(opt);
        }
        pipeNPcaEl.value = prev >= 2 && prev <= maxComps ? String(prev) : "2";
    }

    // Custom Chart.js plugin to draw biplot feature loading vectors from origin (0, 0)
    const biplotVectorsPlugin = {
        id: "biplotVectors",
        afterDatasetsDraw(chart) {
            const cfg = chart.options.plugins.biplotVectors;
            if (!cfg || !cfg.enabled || !cfg.vectors || !cfg.vectors.length) return;

            const { ctx, scales } = chart;
            const xScale = scales.x;
            const yScale = scales.y;
            if (!xScale || !yScale) return;

            const originX = xScale.getPixelForValue(0);
            const originY = yScale.getPixelForValue(0);

            ctx.save();
            // Origin crosshairs
            ctx.strokeStyle = cfg.crosshairColor || "rgba(148,163,184,0.28)";
            ctx.lineWidth = 1;
            ctx.setLineDash([4, 4]);
            ctx.beginPath();
            ctx.moveTo(xScale.left, originY);
            ctx.lineTo(xScale.right, originY);
            ctx.moveTo(originX, yScale.top);
            ctx.lineTo(originX, yScale.bottom);
            ctx.stroke();
            ctx.setLineDash([]);

            cfg.vectors.forEach((vec) => {
                const tipX = xScale.getPixelForValue(vec.dx);
                const tipY = yScale.getPixelForValue(vec.dy);

                ctx.strokeStyle = cfg.vectorColor || "#f59e0b";
                ctx.fillStyle = cfg.vectorColor || "#f59e0b";
                ctx.lineWidth = 1.8;

                // Shaft
                ctx.beginPath();
                ctx.moveTo(originX, originY);
                ctx.lineTo(tipX, tipY);
                ctx.stroke();

                // Arrowhead
                const angle = Math.atan2(tipY - originY, tipX - originX);
                const headLen = 8;
                ctx.beginPath();
                ctx.moveTo(tipX, tipY);
                ctx.lineTo(
                    tipX - headLen * Math.cos(angle - Math.PI / 6),
                    tipY - headLen * Math.sin(angle - Math.PI / 6)
                );
                ctx.lineTo(
                    tipX - headLen * Math.cos(angle + Math.PI / 6),
                    tipY - headLen * Math.sin(angle + Math.PI / 6)
                );
                ctx.closePath();
                ctx.fill();

                // Feature label
                ctx.font = "600 11px Inter, sans-serif";
                const padX = Math.cos(angle) * 10;
                const padY = Math.sin(angle) * 10;
                ctx.textAlign = Math.cos(angle) >= 0 ? "left" : "right";
                ctx.textBaseline = Math.sin(angle) >= 0 ? "top" : "bottom";
                ctx.fillStyle = cfg.labelColor || "#f1f5f9";
                ctx.fillText(vec.label || vec.feature, tipX + padX, tipY + padY);
            });

            ctx.restore();
        },
    };

    async function runPipeline() {
        btnRunPipeline.disabled = true;
        btnRunPipeline.textContent = "Executing...";

        try {
            const ds = pipeDatasetEl.value || "customers";
            const k = parseInt(document.getElementById("pipe-k").value, 10) || 4;
            const nPCA = parseInt(pipeNPcaEl.value, 10) || 2;

            const data = await apiFetch("/api/pipeline/run", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ dataset: ds, k, n_pca_components: nPCA }),
            });

            state.lastPipelineData = data;
            document.getElementById("pipe-var-ret").textContent = `${data.retained_variance_pct}%`;
            document.getElementById("pipe-compress").textContent = `${data.compression_ratio_pct}%`;
            document.getElementById("pipe-sub-sil").textContent = data.subspace_metrics.silhouette_score.toFixed(4);
            document.getElementById("pipe-full-sil").textContent = data.full_space_metrics.silhouette_score.toFixed(4);

            document.getElementById("pipe-verdict-box").innerHTML = `
                <h4>Subspace Benchmark Summary</h4>
                <p style="font-size: 0.81rem; color: var(--text-secondary); line-height: 1.5;">
                    ${data.diagnostic_summary}
                    Subspace DBI: <strong class="mono">${data.subspace_metrics.davies_bouldin_index.toFixed(4)}</strong> vs
                    Full-Space DBI: <strong class="mono">${data.full_space_metrics.davies_bouldin_index.toFixed(4)}</strong>.
                </p>
            `;

            const tbody = document.querySelector("#pipe-vectors-table tbody");
            tbody.innerHTML = "";
            data.biplot_vectors.forEach((v) => {
                const tr = document.createElement("tr");
                tr.innerHTML = `
                    <td><strong>${v.label || v.feature}</strong></td>
                    <td class="mono">${v.unit_x >= 0 ? "+" : ""}${v.unit_x.toFixed(3)}</td>
                    <td class="mono">${v.unit_y >= 0 ? "+" : ""}${v.unit_y.toFixed(3)}</td>
                    <td class="mono">${v.magnitude.toFixed(3)}</td>
                `;
                tbody.appendChild(tr);
            });

            renderBiplotChart(data);
        } catch (err) {
            showToast(`Pipeline error: ${err.message}`, "error");
        } finally {
            btnRunPipeline.disabled = false;
            btnRunPipeline.textContent = "Execute Pipeline";
        }
    }

    function renderBiplotChart(data) {
        const ctx = document.getElementById("chart-biplot").getContext("2d");
        if (state.charts.biplot) state.charts.biplot.destroy();
        const theme = getThemeColors();

        const datasets = [];
        for (let cid = 0; cid < data.k_clusters; cid++) {
            const color = CLUSTER_COLORS[cid % CLUSTER_COLORS.length];
            const pts = data.scatter_preview
                .filter((p) => p.cluster === cid)
                .map((p) => ({ x: p.pc1, y: p.pc2 }));
            datasets.push({
                label: `Cluster ${cid}`,
                data: pts,
                backgroundColor: hexToRgba(color, 0.7),
                borderColor: color,
                pointRadius: 3.5,
            });
        }

        datasets.push({
            label: "Centroids",
            data: data.centroids.map((c) => ({ x: c.pc1, y: c.pc2 })),
            backgroundColor: theme.textPrimary,
            borderColor: theme.surface,
            borderWidth: 2,
            pointRadius: 8,
            pointStyle: "rectRot",
        });

        state.charts.biplot = new Chart(ctx, {
            type: "scatter",
            data: { datasets },
            plugins: [biplotVectorsPlugin],
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: {
                    legend: { labels: { color: theme.tick, boxWidth: 11 } },
                    biplotVectors: {
                        enabled: toggleBiplotVectors.checked,
                        vectors: data.biplot_vectors,
                        vectorColor: "#f59e0b",
                        labelColor: theme.textPrimary,
                        crosshairColor: theme.grid,
                    },
                },
                scales: {
                    x: {
                        title: { display: true, text: "Principal Component 1 (PC1)", color: theme.tick },
                        grid: { color: theme.grid },
                        ticks: { color: theme.tick },
                    },
                    y: {
                        title: { display: true, text: "Principal Component 2 (PC2)", color: theme.tick },
                        grid: { color: theme.grid },
                        ticks: { color: theme.tick },
                    },
                },
            },
        });
    }

    pipeDatasetEl.addEventListener("change", async () => {
        await syncPipelineComponentOptions(pipeDatasetEl.value);
        runPipeline();
    });
    btnRunPipeline.addEventListener("click", runPipeline);
    toggleBiplotVectors.addEventListener("change", () => {
        if (state.lastPipelineData) renderBiplotChart(state.lastPipelineData);
    });
    btnExportPipeline.addEventListener("click", () => {
        const ds = pipeDatasetEl.value || "customers";
        window.location.href = `/api/export/pipeline/${encodeURIComponent(ds)}`;
        showToast(`Downloading ${ds}_pca_kmeans_subspace.csv`, "success");
    });

    // -----------------------------------------------------------------
    // [5] WHAT-IF INFERENCE SANDBOX (Dynamic Multi-Dataset Sliders)
    // -----------------------------------------------------------------
    const sandboxDatasetEl = document.getElementById("sandbox-dataset");
    const sandboxSlidersEl = document.getElementById("sandbox-sliders-container");
    const sandboxPresetsEl = document.getElementById("sandbox-presets");

    const DATASET_PRESETS = {
        customers: [
            {
                label: "Median Baseline",
                values: {
                    annual_income_k: 75,
                    spending_score_1_100: 50,
                    purchase_frequency_monthly: 10,
                    avg_order_value_usd: 120,
                    return_rate_pct: 12,
                    tenure_months: 24,
                    loyalty_points_k: 5.0,
                },
            },
            {
                label: "High-Income Spender",
                values: {
                    annual_income_k: 125,
                    spending_score_1_100: 85,
                    purchase_frequency_monthly: 16,
                    avg_order_value_usd: 210,
                    return_rate_pct: 6,
                    tenure_months: 48,
                    loyalty_points_k: 11.0,
                },
            },
            {
                label: "Conservative Saver",
                values: {
                    annual_income_k: 120,
                    spending_score_1_100: 22,
                    purchase_frequency_monthly: 4,
                    avg_order_value_usd: 95,
                    return_rate_pct: 7,
                    tenure_months: 40,
                    loyalty_points_k: 4.5,
                },
            },
            {
                label: "Budget Shopper",
                values: {
                    annual_income_k: 28,
                    spending_score_1_100: 20,
                    purchase_frequency_monthly: 3,
                    avg_order_value_usd: 45,
                    return_rate_pct: 16,
                    tenure_months: 12,
                    loyalty_points_k: 1.2,
                },
            },
        ],
        sensors: [
            {
                label: "Nominal Baseline",
                values: {
                    vibration_hz: 24,
                    temperature_c: 52,
                    pressure_psi: 46,
                    voltage_v: 229,
                    current_a: 14,
                    rotational_speed_rpm: 2400,
                    oil_viscosity_cst: 51,
                    acoustic_db: 52,
                },
            },
            {
                label: "High-Load Thermal",
                values: {
                    vibration_hz: 41,
                    temperature_c: 92,
                    pressure_psi: 74,
                    voltage_v: 227,
                    current_a: 34,
                    rotational_speed_rpm: 3150,
                    oil_viscosity_cst: 34,
                    acoustic_db: 80,
                },
            },
            {
                label: "Bearing Vibration",
                values: {
                    vibration_hz: 77,
                    temperature_c: 78,
                    pressure_psi: 36,
                    voltage_v: 224,
                    current_a: 25,
                    rotational_speed_rpm: 2000,
                    oil_viscosity_cst: 40,
                    acoustic_db: 81,
                },
            },
        ],
    };

    let currentSliderSpecs = [];
    let whatIfTimer = null;

    async function buildSandboxControls(datasetKey) {
        const summary = await ensureDatasetSummary(datasetKey);
        currentSliderSpecs = summary.slider_specs;

        // Presets
        sandboxPresetsEl.innerHTML = "";
        const presets = DATASET_PRESETS[datasetKey] || [
            {
                label: "Dataset Median",
                values: Object.fromEntries(currentSliderSpecs.map((s) => [s.feature, s.default])),
            },
        ];

        presets.forEach((preset) => {
            const btn = document.createElement("button");
            btn.type = "button";
            btn.className = "preset-btn";
            btn.textContent = preset.label;
            btn.addEventListener("click", () => {
                currentSliderSpecs.forEach((spec) => {
                    const el = document.getElementById(`sb-${spec.feature}`);
                    const valEl = document.getElementById(`sb-val-${spec.feature}`);
                    if (el && preset.values[spec.feature] !== undefined) {
                        el.value = preset.values[spec.feature];
                        valEl.textContent = `${spec.prefix}${el.value}${spec.suffix}`;
                    }
                });
                triggerWhatIfInference();
            });
            sandboxPresetsEl.appendChild(btn);
        });

        // Sliders
        sandboxSlidersEl.innerHTML = "";
        currentSliderSpecs.forEach((spec) => {
            const field = document.createElement("div");
            field.className = "slider-field";
            field.innerHTML = `
                <label for="sb-${spec.feature}">
                    <span>${spec.label}</span>
                    <span class="slider-val" id="sb-val-${spec.feature}">${spec.prefix}${spec.default}${spec.suffix}</span>
                </label>
                <input type="range" id="sb-${spec.feature}" class="slider"
                    min="${spec.min}" max="${spec.max}" step="${spec.step}" value="${spec.default}">
            `;
            const inputEl = field.querySelector("input");
            const valEl = field.querySelector(".slider-val");
            inputEl.addEventListener("input", () => {
                valEl.textContent = `${spec.prefix}${inputEl.value}${spec.suffix}`;
                clearTimeout(whatIfTimer);
                whatIfTimer = setTimeout(triggerWhatIfInference, 60);
            });
            sandboxSlidersEl.appendChild(field);
        });

        await triggerWhatIfInference();
    }

    async function triggerWhatIfInference() {
        const ds = sandboxDatasetEl.value || "customers";
        const features = {};
        currentSliderSpecs.forEach((spec) => {
            const el = document.getElementById(`sb-${spec.feature}`);
            if (el) features[spec.feature] = parseFloat(el.value);
        });

        try {
            const d = await apiFetch("/api/pipeline/what-if", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ dataset: ds, features }),
            });
            state.lastWhatIfData = d;

            document.getElementById("whatif-assigned").textContent = d.label;
            document.getElementById("whatif-pc-coords").textContent =
                `Coordinates: (PC1 = ${d.pc_coordinates.pc1.toFixed(2)}, PC2 = ${d.pc_coordinates.pc2.toFixed(2)})`;

            const listContainer = document.getElementById("whatif-distances-list");
            listContainer.innerHTML = "";
            d.distances.forEach((item, idx) => {
                const color = CLUSTER_COLORS[idx % CLUSTER_COLORS.length];
                const el = document.createElement("div");
                el.className = "distance-item" + (item.is_closest ? " closest" : "");
                el.innerHTML = `
                    <span>
                        <span class="cluster-swatch" style="background:${color};"></span>
                        ${item.label}
                        ${item.is_closest ? '<span class="pill-badge pill-optimal">Nearest</span>' : ""}
                    </span>
                    <span class="distance-val">${item.distance.toFixed(3)} units</span>
                `;
                listContainer.appendChild(el);
            });

            renderWhatIfProjection(d);
        } catch (err) {
            showToast(`What-If inference error: ${err.message}`, "error");
        }
    }

    function renderWhatIfProjection(d) {
        const ctx = document.getElementById("chart-whatif-projection").getContext("2d");
        if (state.charts.whatifProjection) state.charts.whatifProjection.destroy();
        const theme = getThemeColors();

        const centroidDatasets = d.centroids.map((c, idx) => {
            const color = CLUSTER_COLORS[idx % CLUSTER_COLORS.length];
            return {
                label: `${c.label} Centroid`,
                data: [{ x: c.pc1, y: c.pc2 }],
                backgroundColor: hexToRgba(color, 0.25),
                borderColor: color,
                borderWidth: 2,
                pointRadius: 9,
                pointStyle: "circle",
            };
        });

        centroidDatasets.push({
            label: "Query Observation",
            data: [{ x: d.pc_coordinates.pc1, y: d.pc_coordinates.pc2 }],
            backgroundColor: theme.danger,
            borderColor: theme.textPrimary,
            borderWidth: 2,
            pointRadius: 8,
            pointStyle: "crossRot",
        });

        state.charts.whatifProjection = new Chart(ctx, {
            type: "scatter",
            data: { datasets: centroidDatasets },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                animation: false,
                plugins: { legend: { labels: { color: theme.tick, boxWidth: 10 } } },
                scales: {
                    x: {
                        title: { display: true, text: "PC1", color: theme.tick },
                        grid: { color: theme.grid },
                        ticks: { color: theme.tick },
                    },
                    y: {
                        title: { display: true, text: "PC2", color: theme.tick },
                        grid: { color: theme.grid },
                        ticks: { color: theme.tick },
                    },
                },
            },
        });
    }

    sandboxDatasetEl.addEventListener("change", () => buildSandboxControls(sandboxDatasetEl.value));

    // -----------------------------------------------------------------
    // [6] DATA EXPLORER
    // -----------------------------------------------------------------
    const expDatasetEl = document.getElementById("exp-dataset");

    async function renderExplorer(datasetKey) {
        try {
            const ds = datasetKey || expDatasetEl.value || "customers";
            const summary = await ensureDatasetSummary(ds);

            document.getElementById("exp-desc").textContent = summary.description;
            document.getElementById("exp-records").textContent = summary.records.toLocaleString();
            document.getElementById("exp-dims").textContent = summary.dimensions;
            document.getElementById("exp-imputed").textContent = summary.imputed_cells || 0;

            // Stats Table
            const statsBody = document.querySelector("#exp-stats-table tbody");
            statsBody.innerHTML = "";
            summary.feature_stats.forEach((st) => {
                const tr = document.createElement("tr");
                tr.innerHTML = `
                    <td><strong>${st.label}</strong></td>
                    <td class="mono">${st.min}</td>
                    <td class="mono">${st.median}</td>
                    <td class="mono">${st.mean}</td>
                    <td class="mono">${st.std}</td>
                    <td class="mono">${st.max}</td>
                    <td class="mono">${st.skewness}</td>
                `;
                statsBody.appendChild(tr);
            });

            // Correlation Heatmap Table
            const corrDiv = document.getElementById("exp-corr-matrix");
            const shortNames = summary.features.map((f) =>
                (summary.feature_labels[f] || f).split(" (")[0].slice(0, 14)
            );
            let corrHtml = `<table class="corr-table"><thead><tr><th>Feature</th>${shortNames
                .map((n) => `<th>${n}</th>`)
                .join("")}</tr></thead><tbody>`;

            summary.correlation_matrix.forEach((rowVals, rIdx) => {
                corrHtml += `<tr><td class="corr-row-label">${shortNames[rIdx]}</td>`;
                rowVals.forEach((r) => {
                    const alpha = Math.min(0.65, Math.abs(r) * 0.65);
                    const bg =
                        r >= 0
                            ? `rgba(14, 165, 233, ${alpha.toFixed(2)})`
                            : `rgba(239, 68, 68, ${alpha.toFixed(2)})`;
                    corrHtml += `<td style="background:${bg};">${r.toFixed(2)}</td>`;
                });
                corrHtml += `</tr>`;
            });
            corrHtml += `</tbody></table>`;
            corrDiv.innerHTML = corrHtml;

            // Sample Rows Table
            const sampleTable = document.getElementById("exp-sample-table");
            sampleTable.querySelector("thead").innerHTML = `
                <tr>${summary.features.map((f) => `<th>${summary.feature_labels[f] || f}</th>`).join("")}</tr>
            `;
            sampleTable.querySelector("tbody").innerHTML = summary.sample_rows
                .map(
                    (row) =>
                        `<tr>${summary.features.map((f) => `<td class="mono">${row[f]}</td>`).join("")}</tr>`
                )
                .join("");
        } catch (err) {
            showToast(`Explorer load failed: ${err.message}`, "error");
        }
    }

    expDatasetEl.addEventListener("change", () => renderExplorer(expDatasetEl.value));

    // -----------------------------------------------------------------
    // Initial Boot Sequence
    // -----------------------------------------------------------------
    async function bootWorkbench() {
        await refreshDatasets("customers");
        await syncKMeansAxes("customers");
        await syncPCAComponentOptions("customers");
        await syncPipelineComponentOptions("customers");
        await Promise.all([
            fitKMeansModel(),
            fitPCAModel(),
            runAllDiagnostics(),
            runPipeline(),
            buildSandboxControls("customers"),
            renderExplorer("customers"),
        ]);
    }

    bootWorkbench();
});
