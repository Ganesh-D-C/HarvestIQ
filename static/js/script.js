let importanceChart = null;
let explanationChart = null;
let modelComparisonChart = null;
let predictionComparisonChart = null;
let cropComparisonChart = null;
let stateComparisonChart = null;
let productionTrendChart = null;
let seasonAnalysisChart = null;

// API endpoints
const API = {
    options: "/api/options",
    districts: "/api/districts",
    statistics: "/api/statistics",
    analytics: "/api/analytics",
    importance: "/api/importance",
    predict: "/api/predict",
    modelComparison: "/api/model-comparison",
    cropComparison: "/api/crop-comparison"
};

// ==========================================
// SAFE JSON FETCH HELPER
// ==========================================

async function fetchJson(url, options = {}) {
    const response = await fetch(url, options);
    const contentType = response.headers.get("content-type") || "";

    if (!contentType.includes("application/json")) {
        const textPreview = (await response.text()).slice(0, 120).trim();
        throw new Error(
            response.ok
                ? "Server returned an unexpected non-JSON response."
                : `Request failed (HTTP ${response.status}). ${textPreview ? "Non-JSON response received." : ""}`
        );
    }

    const payload = await response.json();

    if (!response.ok) {
        throw new Error(
            payload.error || payload.message || `Request failed with status ${response.status}.`
        );
    }

    return payload;
}

// ==========================================
// PROFESSIONAL CHART DEFAULTS
// ==========================================

if (typeof Chart !== "undefined") {
    Chart.defaults.font.family = "Inter, sans-serif";
    Chart.defaults.font.size = 11;
    Chart.defaults.color = "#9bb7a5";

    Chart.defaults.plugins.tooltip.backgroundColor = "#10251a";
    Chart.defaults.plugins.tooltip.titleColor = "#79efb6";
    Chart.defaults.plugins.tooltip.bodyColor = "#edf8f0";
    Chart.defaults.plugins.tooltip.borderColor = "rgba(121,239,182,.25)";
    Chart.defaults.plugins.tooltip.borderWidth = 1;
    Chart.defaults.plugins.tooltip.padding = 12;
    Chart.defaults.plugins.tooltip.cornerRadius = 9;
    Chart.defaults.plugins.tooltip.displayColors = true;
}

const chartGridColor = "rgba(158,207,175,0.09)";

// ==========================================
// HELPER FUNCTIONS
// ==========================================

function populateSelect(id, items, placeholder, valueKey = null, labelKey = null) {
    const select = document.getElementById(id);
    if (!select) return;

    select.replaceChildren();

    const defaultOption = document.createElement("option");
    defaultOption.value = "";
    defaultOption.textContent = placeholder;
    select.appendChild(defaultOption);

    items.forEach(item => {
        const option = document.createElement("option");
        if (typeof item === "object" && item !== null) {
            option.value = item[valueKey];
            option.textContent = item[labelKey];
        } else {
            option.value = item;
            option.textContent = item;
        }
        select.appendChild(option);
    });
}

// ==========================================
// LOAD DROPDOWN OPTIONS
// ==========================================

async function loadOptions() {
    try {
        const data = await fetchJson(API.options);

        populateSelect("state", data.states, "Select state");
        populateSelect("crop", data.crops, "Select crop");
        populateSelect("season", data.seasons, "Select season");

        // Populate crop benchmark dropdown
        populateSelect("cropMetricFilter", data.crops, "Select crop");
        const cropFilterEl = document.getElementById("cropMetricFilter");
        if (cropFilterEl && data.crops.includes("Rice")) {
            cropFilterEl.value = "Rice";
            loadCropBenchmark("Rice");
        } else if (cropFilterEl && data.crops.length > 0) {
            cropFilterEl.value = data.crops[0];
            loadCropBenchmark(data.crops[0]);
        }

        const years = [...data.years];
        const existingYears = new Set(years.map(item => Number(item.value)));

        for (let year = 2021; year <= 2026; year++) {
            if (!existingYears.has(year)) {
                years.push({
                    value: year,
                    label: `${year}-${String(year + 1).slice(-2)} (Experimental)`
                });
            }
        }

        years.sort((a, b) => Number(a.value) - Number(b.value));
        populateSelect("year", years, "Select agricultural year", "value", "label");
    } catch (error) {
        document.getElementById("errorMessage").textContent = error.message;
    }
}

// ==========================================
// LOAD DISTRICTS
// ==========================================

async function loadDistricts(state) {
    const districtSelect = document.getElementById("district");
    districtSelect.disabled = true;

    populateSelect(
        "district",
        [],
        state ? "Loading districts..." : "Select state first"
    );

    if (!state) return;

    try {
        const data = await fetchJson(
            `${API.districts}?state=${encodeURIComponent(state)}`
        );

        populateSelect("district", data.districts, "Select district");
        districtSelect.disabled = data.districts.length === 0;
    } catch (error) {
        populateSelect("district", [], "Unable to load districts");
        document.getElementById("errorMessage").textContent = error.message;
    }
}

// ==========================================
// DATASET STATISTICS & INSIGHTS
// ==========================================

async function loadStatistics() {
    try {
        const data = await fetchJson(API.statistics);

        document.getElementById("statRecords").textContent =
            Number(data.records).toLocaleString("en-IN");

        document.getElementById("statYearRange").textContent =
            `${data.first_year} – ${data.last_year} observations`;

        document.getElementById("statStates").textContent =
            `${data.states} / ${data.districts}`;

        document.getElementById("statDistricts").textContent =
            `${data.states} states · ${data.districts} districts`;

        document.getElementById("statCrops").textContent = data.crops;

        const prodBillions = Number(data.total_production_tonnes) / 1e9;
        document.getElementById("statProduction").textContent =
            prodBillions >= 1
                ? `${prodBillions.toFixed(2)}B t`
                : `${(Number(data.total_production_tonnes) / 1e6).toFixed(1)}M t`;

        document.getElementById("statAvgYield").textContent =
            `${Number(data.avg_yield_tonnes_per_ha).toFixed(2)} t/ha`;

        const insightsList = document.getElementById("insightsList");
        if (insightsList && Array.isArray(data.insights)) {
            insightsList.replaceChildren();
            data.insights.forEach(text => {
                const li = document.createElement("li");
                li.textContent = text;
                insightsList.appendChild(li);
            });
        }
    } catch (error) {
        console.error("Statistics error:", error);
    }
}

// ==========================================
// AGRICULTURAL DATA ANALYTICS CHARTS
// ==========================================

async function loadAnalytics() {
    const note = document.getElementById("analyticsNote");
    try {
        const data = await fetchJson(API.analytics);

        renderCropComparisonChart(data.crop_comparison || []);
        renderStateComparisonChart(data.state_comparison || []);
        renderProductionTrendChart(data.production_trends || []);
        renderSeasonAnalysisChart(data.seasonal_analysis || []);

        if (note) {
            note.textContent = data.note || "Analytics loaded.";
        }
    } catch (error) {
        if (note) {
            note.textContent = error.message;
        }
        console.error("Analytics error:", error);
    }
}

function renderCropComparisonChart(items) {
    const canvas = document.getElementById("cropComparisonChart");
    if (!canvas || !items.length) return;
    if (cropComparisonChart) cropComparisonChart.destroy();

    cropComparisonChart = new Chart(canvas, {
        type: "bar",
        data: {
            labels: items.map(i => i.crop),
            datasets: [{
                label: "Avg Yield (tonnes/ha)",
                data: items.map(i => Number(i.avg_yield)),
                backgroundColor: "rgba(25,195,125,0.82)",
                borderColor: "#19c37d",
                borderWidth: 1,
                borderRadius: 6,
                maxBarThickness: 26
            }]
        },
        options: {
            indexAxis: "y",
            responsive: true,
            maintainAspectRatio: false,
            plugins: { legend: { display: false } },
            scales: {
                x: {
                    beginAtZero: true,
                    grid: { color: chartGridColor },
                    title: { display: true, text: "Tonnes / Hectare", color: "#8fae9b" }
                },
                y: { grid: { display: false }, ticks: { color: "#c5dacc" } }
            }
        }
    });
}

function renderStateComparisonChart(items) {
    const canvas = document.getElementById("stateComparisonChart");
    if (!canvas || !items.length) return;
    if (stateComparisonChart) stateComparisonChart.destroy();

    stateComparisonChart = new Chart(canvas, {
        type: "bar",
        data: {
            labels: items.map(i => i.state),
            datasets: [{
                label: "Production (Million Tonnes)",
                data: items.map(i => Number((i.total_production / 1e6).toFixed(2))),
                backgroundColor: "rgba(75,155,255,0.82)",
                borderColor: "#4b9bff",
                borderWidth: 1,
                borderRadius: 6,
                maxBarThickness: 26
            }]
        },
        options: {
            indexAxis: "y",
            responsive: true,
            maintainAspectRatio: false,
            plugins: { legend: { display: false } },
            scales: {
                x: {
                    beginAtZero: true,
                    grid: { color: chartGridColor },
                    title: { display: true, text: "Million Tonnes", color: "#8fae9b" }
                },
                y: { grid: { display: false }, ticks: { color: "#c5dacc" } }
            }
        }
    });
}

function renderProductionTrendChart(items) {
    const canvas = document.getElementById("productionTrendChart");
    if (!canvas || !items.length) return;
    if (productionTrendChart) productionTrendChart.destroy();

    productionTrendChart = new Chart(canvas, {
        type: "line",
        data: {
            labels: items.map(i => i.year),
            datasets: [{
                label: "Total Production (Million Tonnes)",
                data: items.map(i => Number((i.total_production / 1e6).toFixed(2))),
                borderColor: "#79efb6",
                backgroundColor: "rgba(25,195,125,0.16)",
                fill: true,
                tension: 0.3,
                pointRadius: 3
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: { legend: { position: "bottom", labels: { color: "#c5dacc" } } },
            scales: {
                x: { grid: { color: chartGridColor } },
                y: {
                    beginAtZero: true,
                    grid: { color: chartGridColor },
                    title: { display: true, text: "Million Tonnes", color: "#8fae9b" }
                }
            }
        }
    });
}

function renderSeasonAnalysisChart(items) {
    const canvas = document.getElementById("seasonAnalysisChart");
    if (!canvas || !items.length) return;
    if (seasonAnalysisChart) seasonAnalysisChart.destroy();

    seasonAnalysisChart = new Chart(canvas, {
        type: "bar",
        data: {
            labels: items.map(i => i.season),
            datasets: [{
                label: "Average Yield (tonnes/ha)",
                data: items.map(i => Number(i.avg_yield)),
                backgroundColor: "rgba(173,125,255,0.8)",
                borderColor: "#ad7dff",
                borderWidth: 1,
                borderRadius: 6,
                maxBarThickness: 36
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: { legend: { position: "bottom", labels: { color: "#c5dacc" } } },
            scales: {
                x: { grid: { display: false }, ticks: { color: "#c5dacc" } },
                y: {
                    beginAtZero: true,
                    grid: { color: chartGridColor },
                    title: { display: true, text: "Avg Yield (t/ha)", color: "#8fae9b" }
                }
            }
        }
    });
}

async function loadCropBenchmark(cropName) {
    const container = document.getElementById("cropBenchmarkTable");
    if (!container || !cropName) return;

    try {
        const rows = await fetchJson(
            `${API.cropComparison}?crop=${encodeURIComponent(cropName)}`
        );

        if (!Array.isArray(rows) || rows.length === 0) {
            container.innerHTML =
                `<p class="chart-note">No benchmark test records found for ${cropName}.</p>`;
            return;
        }

        renderTableIntoContainer(container, ["Model", "Crop", "Records", "MAE", "RMSE", "R2"], rows);
    } catch (error) {
        container.innerHTML = `<p class="chart-note">${error.message}</p>`;
    }
}

// ==========================================
// FEATURE IMPORTANCE CHART
// ==========================================

async function loadImportance() {
    try {
        const rawData = await fetchJson(API.importance);

        if (!Array.isArray(rawData) || rawData.length === 0) {
            throw new Error("No feature importance data available.");
        }

        const data = rawData
            .filter(item => Number.isFinite(Number(item.importance)))
            .sort((a, b) => Number(b.importance) - Number(a.importance));

        const canvas = document.getElementById("importanceChart");
        if (!canvas) return;

        if (importanceChart) importanceChart.destroy();

        importanceChart = new Chart(canvas, {
            type: "bar",
            data: {
                labels: data.map(item => item.feature),
                datasets: [{
                    label: "Feature Importance",
                    data: data.map(item => Number(item.importance)),
                    backgroundColor: data.map((_, index) =>
                        `rgba(25,195,125,${Math.max(0.45, 1 - index * 0.055)})`
                    ),
                    borderColor: "#19c37d",
                    borderWidth: 1,
                    borderRadius: 7,
                    borderSkipped: false,
                    barThickness: "flex",
                    maxBarThickness: 25
                }]
            },
            options: {
                indexAxis: "y",
                responsive: true,
                maintainAspectRatio: false,
                plugins: {
                    legend: { display: false },
                    tooltip: {
                        callbacks: {
                            label: ctx => " Importance: " + Number(ctx.raw).toFixed(5)
                        }
                    }
                },
                scales: {
                    x: {
                        beginAtZero: true,
                        title: { display: true, text: "Importance Score", color: "#8fae9b", padding: 12 },
                        grid: { color: chartGridColor, drawBorder: false },
                        border: { display: false },
                        ticks: { color: "#9bb7a5", padding: 8 }
                    },
                    y: {
                        grid: { display: false },
                        border: { display: false },
                        ticks: { color: "#c5dacc", padding: 9 }
                    }
                }
            }
        });
    } catch (error) {
        console.error("Feature importance error:", error);
    }
}

// ==========================================
// UPDATE PREDICTED YIELD KPI & CHART
// ==========================================

function updateStatistics(result) {
    document.getElementById("statYield").textContent =
        Number(result.prediction).toLocaleString("en-IN");
    document.getElementById("statYieldUnit").textContent = result.unit;
}

function renderPredictionComparison(comparison, unit) {
    const wrap = document.getElementById("predictionChartWrap");
    const canvas = document.getElementById("predictionComparisonChart");
    if (!wrap || !canvas || !comparison) return;

    const labels = ["Predicted Yield"];
    const values = [Number(comparison.predicted_yield)];
    const colors = ["rgba(25,195,125,0.88)"];

    if (comparison.state_crop_avg_yield !== null && comparison.state_crop_avg_yield !== undefined) {
        labels.push("State-Crop Avg");
        values.push(Number(comparison.state_crop_avg_yield));
        colors.push("rgba(75,155,255,0.8)");
    }

    if (comparison.crop_avg_yield !== null && comparison.crop_avg_yield !== undefined) {
        labels.push("National Crop Avg");
        values.push(Number(comparison.crop_avg_yield));
        colors.push("rgba(173,125,255,0.8)");
    }

    wrap.hidden = false;
    if (predictionComparisonChart) predictionComparisonChart.destroy();

    predictionComparisonChart = new Chart(canvas, {
        type: "bar",
        data: {
            labels,
            datasets: [{
                label: unit,
                data: values,
                backgroundColor: colors,
                borderRadius: 6,
                maxBarThickness: 32
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: { legend: { display: false } },
            scales: {
                x: { grid: { display: false }, ticks: { color: "#c5dacc" } },
                y: { beginAtZero: true, grid: { color: chartGridColor } }
            }
        }
    });
}

// ==========================================
// SHAP EXPLANATION CHART
// ==========================================

function showExplanation(data, baseline, summary) {
    const canvas = document.getElementById("explanationChart");
    const explanationText = document.getElementById("explanationText");

    if (explanationChart) {
        explanationChart.destroy();
        explanationChart = null;
    }

    if (!Array.isArray(data) || data.length === 0) {
        explanationText.textContent = "Explanation is not available.";
        return;
    }

    const validData = data.filter(item => Number.isFinite(Number(item.impact)));
    const sortedData = [...validData].sort(
        (a, b) => Math.abs(Number(b.impact)) - Math.abs(Number(a.impact))
    );

    explanationChart = new Chart(canvas, {
        type: "bar",
        data: {
            labels: sortedData.map(item => item.feature),
            datasets: [{
                label: "SHAP Contribution",
                data: sortedData.map(item => Number(item.impact)),
                backgroundColor: sortedData.map(item =>
                    Number(item.impact) >= 0
                        ? "rgba(25,195,125,0.85)"
                        : "rgba(255,105,105,0.85)"
                ),
                borderColor: sortedData.map(item =>
                    Number(item.impact) >= 0 ? "#19c37d" : "#ff7272"
                ),
                borderWidth: 1,
                borderRadius: 6,
                borderSkipped: false,
                maxBarThickness: 25
            }]
        },
        options: {
            indexAxis: "y",
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: {
                    display: true,
                    position: "bottom",
                    labels: { color: "#c5dacc", usePointStyle: true, padding: 20 }
                },
                tooltip: {
                    callbacks: {
                        label: ctx => " Contribution: " + Number(ctx.raw).toFixed(6)
                    }
                }
            },
            scales: {
                x: {
                    title: {
                        display: true,
                        text: "Contribution in model log-yield scale",
                        color: "#8fae9b",
                        padding: 12
                    },
                    grid: {
                        color: ctx =>
                            ctx.tick.value === 0 ? "rgba(121,239,182,0.55)" : chartGridColor,
                        lineWidth: ctx => (ctx.tick.value === 0 ? 2 : 1),
                        drawBorder: false
                    },
                    border: { display: false },
                    ticks: { color: "#9bb7a5" }
                },
                y: {
                    grid: { display: false },
                    border: { display: false },
                    ticks: { color: "#c5dacc", padding: 8 }
                }
            }
        }
    });

    explanationText.replaceChildren();

    const heading = document.createElement("h3");
    heading.textContent = "Individual feature contributions";
    explanationText.appendChild(heading);

    if (summary) {
        const summaryP = document.createElement("p");
        summaryP.textContent = summary;
        summaryP.style.color = "#79efb6";
        explanationText.appendChild(summaryP);
    }

    if (baseline !== undefined) {
        const baselineText = document.createElement("p");
        baselineText.textContent = "Model baseline yield: " + baseline;
        explanationText.appendChild(baselineText);
    }

    sortedData.forEach(item => {
        const paragraph = document.createElement("p");
        const impact = Number(item.impact);
        const direction = impact >= 0 ? "Positive contribution" : "Negative contribution";
        paragraph.textContent = `${item.feature}: ${impact.toFixed(6)} (${direction})`;
        explanationText.appendChild(paragraph);
    });

    const note = document.createElement("small");
    note.textContent =
        "SHAP contributions are relative model contributions in log-yield scale, not direct changes in tonnes per hectare.";
    explanationText.appendChild(note);
}

// ==========================================
// MODEL COMPARISON CHART
// ==========================================

async function loadModelComparison() {
    const note = document.getElementById("comparisonNote");

    try {
        const data = await fetchJson(API.modelComparison);

        if (!Array.isArray(data) || data.length === 0) {
            throw new Error("No model comparison data available.");
        }

        const canvas = document.getElementById("modelComparisonChart");
        if (!canvas) return;

        if (modelComparisonChart) modelComparisonChart.destroy();

        modelComparisonChart = new Chart(canvas, {
            type: "bar",
            data: {
                labels: data.map(item => item.Model),
                datasets: [
                    {
                        label: "MAE",
                        data: data.map(item => Number(item.MAE)),
                        backgroundColor: "rgba(25,195,125,0.85)",
                        borderColor: "#19c37d",
                        borderWidth: 1,
                        borderRadius: 7,
                        borderSkipped: false,
                        maxBarThickness: 45
                    },
                    {
                        label: "RMSE",
                        data: data.map(item => Number(item.RMSE)),
                        backgroundColor: "rgba(75,155,255,0.85)",
                        borderColor: "#4b9bff",
                        borderWidth: 1,
                        borderRadius: 7,
                        borderSkipped: false,
                        maxBarThickness: 45
                    }
                ]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                interaction: { intersect: false, mode: "index" },
                plugins: {
                    legend: {
                        display: true,
                        position: "bottom",
                        labels: { color: "#c5dacc", usePointStyle: true, padding: 22 }
                    },
                    tooltip: {
                        callbacks: {
                            label: ctx => ` ${ctx.dataset.label}: ${Number(ctx.raw).toFixed(4)}`
                        }
                    }
                },
                scales: {
                    x: {
                        grid: { display: false },
                        border: { display: false },
                        ticks: { color: "#c5dacc", padding: 10 }
                    },
                    y: {
                        beginAtZero: true,
                        title: { display: true, text: "Prediction Error", color: "#8fae9b", padding: 12 },
                        grid: { color: chartGridColor, drawBorder: false },
                        border: { display: false },
                        ticks: { color: "#9bb7a5", padding: 9 }
                    }
                }
            }
        });

        renderMetricTable("modelComparisonChart", ["Model", "MAE", "RMSE", "R2"], data);

        note.textContent =
            "Lower MAE and RMSE indicate smaller prediction errors. " +
            "R² indicates how well the model explains variation. " +
            "These are sample-based benchmark results; pooled metrics " +
            "combine crops with different yield units.";
    } catch (error) {
        note.textContent = error.message;
        console.error("Model comparison error:", error);
    }
}

// ==========================================
// PROFESSIONAL MODEL METRICS TABLE
// ==========================================

function renderTableIntoContainer(container, columns, data) {
    const wrapper = document.createElement("div");
    wrapper.style.overflowX = "auto";
    wrapper.style.marginTop = "16px";
    wrapper.style.borderTop = "1px solid rgba(255,255,255,.07)";
    wrapper.style.paddingTop = "12px";

    const htmlTable = document.createElement("table");
    htmlTable.style.width = "100%";
    htmlTable.style.borderCollapse = "collapse";
    htmlTable.style.fontSize = "11px";

    const header = document.createElement("tr");
    columns.forEach(column => {
        const th = document.createElement("th");
        th.textContent = column;
        th.style.padding = "12px";
        th.style.textAlign = "left";
        th.style.color = "#79efb6";
        th.style.fontWeight = "700";
        th.style.whiteSpace = "nowrap";
        th.style.borderBottom = "1px solid rgba(121,239,182,.2)";
        header.appendChild(th);
    });
    htmlTable.appendChild(header);

    data.forEach((item, index) => {
        const tr = document.createElement("tr");
        if (index % 2 === 0) tr.style.background = "rgba(255,255,255,.018)";

        columns.forEach(column => {
            const td = document.createElement("td");
            const value = item[column];
            td.textContent =
                typeof value === "number"
                    ? Number.isFinite(value)
                        ? Number.isInteger(value)
                            ? value.toLocaleString("en-IN")
                            : value.toFixed(3)
                        : "--"
                    : (value ?? "--");
            td.style.padding = "12px";
            td.style.color = "#c5dacc";
            td.style.whiteSpace = "nowrap";
            td.style.borderBottom = "1px solid rgba(255,255,255,.06)";
            tr.appendChild(td);
        });

        htmlTable.appendChild(tr);
    });

    wrapper.appendChild(htmlTable);
    container.replaceChildren(wrapper);
}

function renderMetricTable(canvasId, columns, data) {
    const canvas = document.getElementById(canvasId);
    if (!canvas) return;

    const chartContainer = canvas.closest(".chart-container");
    const parent = chartContainer || canvas.parentElement;
    const chartCard = canvas.closest(".chart-card");

    let table = chartCard
        ? chartCard.querySelector(".metric-table")
        : parent.querySelector(".metric-table");

    if (!table) {
        table = document.createElement("div");
        table.className = "metric-table";
        parent.insertAdjacentElement("afterend", table);
    }

    renderTableIntoContainer(table, columns, data);
}

// ==========================================
// EVENT LISTENERS
// ==========================================

document.getElementById("state").addEventListener("change", function () {
    document.getElementById("errorMessage").textContent = "";
    loadDistricts(this.value);
});

const cropFilterSelect = document.getElementById("cropMetricFilter");
if (cropFilterSelect) {
    cropFilterSelect.addEventListener("change", function () {
        if (this.value) loadCropBenchmark(this.value);
    });
}

document.getElementById("predictionForm").addEventListener("submit", async function (event) {
    event.preventDefault();

    const button = document.getElementById("predictButton");
    const error = document.getElementById("errorMessage");

    const input = {
        State: document.getElementById("state").value,
        District: document.getElementById("district").value,
        Crop: document.getElementById("crop").value,
        Year: Number(document.getElementById("year").value),
        Season: document.getElementById("season").value,
        Area: Number(document.getElementById("area").value)
    };

    error.textContent = "";

    if (
        !input.State ||
        !input.District ||
        !input.Crop ||
        !input.Year ||
        !input.Season ||
        !Number.isFinite(input.Area) ||
        input.Area <= 0
    ) {
        error.textContent = "Please complete all fields with valid values.";
        return;
    }

    button.disabled = true;
    button.textContent = "⏳ Generating Prediction...";

    try {
        const result = await fetchJson(API.predict, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(input)
        });

        document.getElementById("yieldResult").textContent =
            Number(result.prediction).toLocaleString("en-IN");
        document.getElementById("yieldUnit").textContent = result.unit;

        document.getElementById("estimatedProduction").textContent =
            `Estimated total production: ${Number(result.estimated_production).toLocaleString("en-IN")} ${result.production_unit}`;

        document.getElementById("recommendation").textContent = result.recommendation;
        document.getElementById("predictionWarning").textContent = result.warning;
        document.getElementById("modelNote").textContent =
            `✦ Generated using ${result.algorithm}`;

        updateStatistics(result);
        renderPredictionComparison(result.comparison, result.unit);
        showExplanation(result.explanations, result.baseline, result.explanation_summary);
    } catch (err) {
        error.textContent = err.message;
    } finally {
        button.disabled = false;
        button.textContent = "✦ Generate AI Prediction";
    }
});

// ==========================================
// MOBILE SIDEBAR
// ==========================================

const menuToggle = document.getElementById("menuToggle");
const sidebar = document.querySelector(".sidebar");
const overlay = document.getElementById("sidebarOverlay");

if (menuToggle && sidebar && overlay) {
    menuToggle.addEventListener("click", function () {
        sidebar.classList.toggle("open");
        overlay.classList.toggle("show");
    });

    overlay.addEventListener("click", function () {
        sidebar.classList.remove("open");
        overlay.classList.remove("show");
    });

    document.querySelectorAll(".nav-item").forEach(link => {
        link.addEventListener("click", function () {
            sidebar.classList.remove("open");
            overlay.classList.remove("show");
        });
    });
}

// ==========================================
// INITIALIZE HARVESTIQ DASHBOARD
// ==========================================

async function initializeDashboard() {
    await Promise.all([
        loadOptions(),
        loadStatistics(),
        loadAnalytics(),
        loadImportance(),
        loadModelComparison()
    ]);
}

initializeDashboard();
