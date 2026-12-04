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

function createChart(canvas, config) {
    if (typeof Chart === "undefined" || !canvas) return null;

    try {
        return new Chart(canvas, config);
    } catch (error) {
        console.warn("Chart rendering is unavailable:", error);
        return null;
    }
}

function setText(id, text) {
    const element = document.getElementById(id);
    if (element) element.textContent = text;
}

const FIELD_RECORDS_KEY = "harvestiq.fieldRecords.v2";
const PREDICTION_STATE_KEY = "harvestiq.predictionState.v1";
const PREDICTION_INPUT_IDS = [
    "fieldName", "state", "district", "crop", "year", "season", "area",
    "areaUnit", "saleUnit", "sellingPrice", "seasonCostTotal"
];
const inrFormatter = new Intl.NumberFormat("en-IN", {
    style: "currency",
    currency: "INR",
    maximumFractionDigits: 0
});

function getPredictionFormInputs() {
    return Object.fromEntries(PREDICTION_INPUT_IDS.map(id => [
        id,
        document.getElementById(id)?.value ?? ""
    ]));
}

function readPredictionState() {
    const stored = localStorage.getItem(PREDICTION_STATE_KEY);
    if (!stored) return null;

    const state = JSON.parse(stored);
    if (!state || typeof state !== "object" || !state.inputs || typeof state.inputs !== "object") {
        throw new Error("Saved prediction details are not in a valid format.");
    }
    return state;
}

function predictionInputsMatch(first, second) {
    return PREDICTION_INPUT_IDS.every(id => String(first?.[id] ?? "") === String(second?.[id] ?? ""));
}

function persistPredictionFormState() {
    if (!document.getElementById("predictionForm")) return;

    try {
        const previous = readPredictionState();
        const inputs = getPredictionFormInputs();
        const result = previous && predictionInputsMatch(previous.inputs, inputs)
            ? previous.result
            : null;
        localStorage.setItem(PREDICTION_STATE_KEY, JSON.stringify({ inputs, result }));
    } catch (error) {
        setText("errorMessage", `Unable to preserve prediction details in this browser: ${error.message}`);
    }
}

function savePredictionResult(result) {
    localStorage.setItem(PREDICTION_STATE_KEY, JSON.stringify({
        inputs: getPredictionFormInputs(),
        result
    }));
}

function restoreSelectValue(id, value) {
    const select = document.getElementById(id);
    if (!select) return;

    const savedValue = String(value ?? "");
    select.value = Array.from(select.options).some(option => option.value === savedValue)
        ? savedValue
        : "";
}

function restorePredictionResult(result) {
    if (!result || !Number.isFinite(Number(result.prediction))
        || !Number.isFinite(Number(result.estimated_production))) {
        return;
    }

    setText("yieldResult", Number(result.prediction).toLocaleString("en-IN"));
    setText("yieldUnit", result.unit || "tonnes/hectare");
    setText(
        "estimatedProduction",
        `Estimated total production: ${Number(result.estimated_production).toLocaleString("en-IN")} ${result.production_unit || "tonnes"}`
    );
    setText("recommendation", result.displayRecommendation || result.recommendation || "Prediction restored.");
    setText("predictionWarning", result.warning || "");
    setText("modelNote", `✦ Generated using ${result.algorithm || "XGBoost Regressor"}`);
    updateStatistics(result);
    renderPredictionComparison(result.comparison, result.unit);
    showExplanation(result.explanations, result.baseline, result.explanation_summary);
}

async function restorePredictionFormState() {
    if (!document.getElementById("predictionForm")) return;

    try {
        const saved = readPredictionState();
        if (!saved) return;
        const inputs = saved.inputs;

        ["fieldName", "area", "areaUnit", "sellingPrice", "seasonCostTotal"].forEach(id => {
            const element = document.getElementById(id);
            if (element && inputs[id] !== undefined && inputs[id] !== null) {
                element.value = String(inputs[id]);
            }
        });

        restoreSelectValue("state", inputs.state);
        const state = document.getElementById("state").value;
        if (state) await loadDistricts(state);
        restoreSelectValue("district", inputs.district);
        restoreSelectValue("crop", inputs.crop);
        updateSellingPriceUnits();
        restoreSelectValue("saleUnit", inputs.saleUnit);
        restoreSelectValue("year", inputs.year);
        restoreSelectValue("season", inputs.season);
        updateSellingPriceLabel();
        setText("areaLabel", `Field size (${document.getElementById("areaUnit").value})`);

        if (saved.result && predictionInputsMatch(inputs, getPredictionFormInputs())) {
            restorePredictionResult(saved.result);
        }
    } catch (error) {
        setText("errorMessage", `Unable to restore saved prediction details: ${error.message}`);
    }
}

function readFieldRecords() {
    const stored = localStorage.getItem(FIELD_RECORDS_KEY);
    if (!stored) return [];

    const records = JSON.parse(stored);
    if (!Array.isArray(records)) {
        throw new Error("Saved field records are not in a valid format.");
    }
    return records;
}

function renderFieldRecords(selectedYear) {
    const body = document.getElementById("fieldRecordsBody");
    const yearFilter = document.getElementById("fieldYearFilter");
    const activityFilter = document.getElementById("fieldActivityFilter");
    if (!body || !yearFilter || !activityFilter) return;

    let records;
    try {
        records = readFieldRecords();
    } catch (error) {
        const message = `Unable to load saved field records: ${error.message}`;
        setText("errorMessage", message);
        body.replaceChildren();
        const row = body.insertRow();
        const cell = row.insertCell();
        cell.colSpan = 10;
        cell.className = "empty-fields";
        cell.setAttribute("role", "alert");
        cell.textContent = message;
        return;
    }

    const years = [...new Set(records.map(record => String(record.year)))].sort((a, b) => Number(b) - Number(a));
    const previousYear = selectedYear || yearFilter.value;
    yearFilter.replaceChildren(new Option("All years", "all"));
    years.forEach(year => yearFilter.add(new Option(year, year)));
    yearFilter.value = years.includes(previousYear) || previousYear === "all"
        ? previousYear
        : (years[0] || "all");

    const visibleRecords = yearFilter.value === "all"
        ? records
        : records.filter(record => String(record.year) === yearFilter.value);
    const activityRecords = activityFilter.value === "all"
        ? visibleRecords
        : visibleRecords.filter(record => record.recordType === activityFilter.value);
    const revenue = activityRecords.reduce((sum, record) => sum + Number(record.revenue || 0), 0);
    const costs = activityRecords.reduce((sum, record) => sum + Number(record.costs || 0), 0);
    const net = revenue - costs;

    setText("annualRevenue", inrFormatter.format(revenue));
    setText("annualCosts", inrFormatter.format(costs));
    setText("annualNet", inrFormatter.format(net));
    setText(
        "annualNetLabel",
        activityRecords.length
            ? `${net >= 0 ? "Estimated profit" : "Estimated loss"} · ${yearFilter.value === "all" ? "all years" : `year ${yearFilter.value}`}`
            : "No field calculations yet"
    );
    const recordLabel = activityFilter.value === "farmer"
        ? "farmer fields"
        : activityFilter.value === "broker"
            ? "broker trades"
            : "field / trade records";
    setText("annualRecordCount", `${activityRecords.length} ${recordLabel}`);

    body.replaceChildren();
    if (!activityRecords.length) {
        const row = body.insertRow();
        const cell = row.insertCell();
        cell.colSpan = 10;
        cell.className = "empty-fields";
        cell.textContent = "No saved records for this selection. Calculate a field estimate or broker trade to add one.";
        return;
    }

    activityRecords
        .slice()
        .sort((a, b) => Number(b.year) - Number(a.year) || a.recordName.localeCompare(b.recordName))
        .forEach(record => {
            const row = body.insertRow();
            const values = [
                record.recordName,
                record.recordType === "broker" ? "Broker trade" : "Farmer field",
                record.year,
                record.recordType === "broker" ? record.crop : `${record.crop} / ${record.season}`,
                record.recordType === "broker"
                    ? "—"
                    : `${Number(record.area).toLocaleString("en-IN")} ${record.areaUnit}`,
                `${Number(record.saleQuantity).toLocaleString("en-IN")} ${record.saleUnit}`,
                inrFormatter.format(record.revenue),
                inrFormatter.format(record.costs),
                inrFormatter.format(record.profit)
            ];
            values.forEach((value, index) => {
                const cell = row.insertCell();
                cell.textContent = value;
                if (index === 8) {
                    cell.className = Number(record.profit) >= 0 ? "profit-value" : "loss-value";
                }
            });

            const actionCell = row.insertCell();
            const removeButton = document.createElement("button");
            removeButton.type = "button";
            removeButton.className = "remove-field-btn";
            removeButton.dataset.recordId = record.id;
            removeButton.textContent = "Remove";
            removeButton.setAttribute("aria-label", `Remove ${record.recordName} ${record.year} record`);
            actionCell.appendChild(removeButton);
        });
}

function renderSavedFieldPredictions() {
    const body = document.getElementById("savedFieldPredictionsBody");
    if (!body) return;

    let predictions;
    try {
        predictions = readFieldRecords()
            .filter(record => record.recordType === "farmer")
            .sort((a, b) => Number(b.year) - Number(a.year));
    } catch (error) {
        setText("savedFieldPredictionsError", `Unable to load saved predictions: ${error.message}`);
        return;
    }
    setText("savedFieldPredictionsError", "");
    setText("savedFieldPredictionCount", `${predictions.length} saved field prediction${predictions.length === 1 ? "" : "s"}`);

    body.replaceChildren();
    if (!predictions.length) {
        const row = body.insertRow();
        const cell = row.insertCell();
        cell.colSpan = 8;
        cell.className = "empty-fields";
        cell.textContent = "No saved field predictions yet. Complete a crop estimate to see it here.";
        return;
    }

    predictions.forEach(record => {
        const row = body.insertRow();
        const values = [
            record.recordName,
            record.year,
            `${record.crop} / ${record.season}`,
            `${Number(record.yield).toLocaleString("en-IN")} ${record.yieldUnit}`,
            `${Number(record.production).toLocaleString("en-IN")} ${record.productionUnit}`,
            inrFormatter.format(record.revenue),
            inrFormatter.format(record.costs),
            inrFormatter.format(record.profit)
        ];
        values.forEach((value, index) => {
            const cell = row.insertCell();
            cell.textContent = value;
            if (index === 7) {
                cell.className = Number(record.profit) >= 0 ? "profit-value" : "loss-value";
            }
        });
    });
}

function saveFieldRecord(record) {
    const records = readFieldRecords();
    const matchingIndex = records.findIndex(item =>
        item.recordType === record.recordType
        && item.recordName.toLowerCase() === record.recordName.toLowerCase()
        && String(item.year) === String(record.year)
        && item.crop === record.crop
        && item.season === record.season
    );
    if (matchingIndex >= 0) {
        record.id = records[matchingIndex].id;
        records[matchingIndex] = record;
    } else {
        records.push(record);
    }
    localStorage.setItem(FIELD_RECORDS_KEY, JSON.stringify(records));
}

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
        populateSelect("brokerCrop", data.crops, "Select crop");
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
        populateSelect("brokerYear", years, "Select agricultural year", "value", "label");
    } catch (error) {
        const errorElement = document.getElementById("errorMessage");
        if (errorElement) errorElement.textContent = error.message;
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
        setText("errorMessage", error.message);
    }
}

// ==========================================
// DATASET STATISTICS & INSIGHTS
// ==========================================

async function loadStatistics() {
    try {
        const data = await fetchJson(API.statistics);
        setText("statRecords", Number(data.records).toLocaleString("en-IN"));
        setText("statYearRange", `${data.first_year} – ${data.last_year} observations`);
        setText("statStates", `${data.states} / ${data.districts}`);
        setText("statDistricts", `${data.states} states · ${data.districts} districts`);
        setText("statCrops", data.crops);

        const prodBillions = Number(data.total_production_tonnes) / 1e9;
        setText("statProduction",
            prodBillions >= 1
                ? `${prodBillions.toFixed(2)}B t`
                : `${(Number(data.total_production_tonnes) / 1e6).toFixed(1)}M t`);
        setText("statAvgYield", `${Number(data.avg_yield_tonnes_per_ha).toFixed(2)} t/ha`);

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

    cropComparisonChart = createChart(canvas, {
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

    stateComparisonChart = createChart(canvas, {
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

    productionTrendChart = createChart(canvas, {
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

    seasonAnalysisChart = createChart(canvas, {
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

        importanceChart = createChart(canvas, {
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
    setText("statYield", Number(result.prediction).toLocaleString("en-IN"));
    setText("statYieldUnit", result.unit);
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

    predictionComparisonChart = createChart(canvas, {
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
    if (!explanationText) return;

    if (explanationChart) {
        explanationChart.destroy();
        explanationChart = null;
    }

    if (!Array.isArray(data) || data.length === 0) {
        explanationText.textContent = summary || "Individual feature contributions are not available for this prediction.";
        return;
    }

    const validData = data.filter(item => Number.isFinite(Number(item.impact)));
    const sortedData = [...validData].sort(
        (a, b) => Math.abs(Number(b.impact)) - Math.abs(Number(a.impact))
    );

    explanationChart = createChart(canvas, {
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

        modelComparisonChart = createChart(canvas, {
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

const stateSelect = document.getElementById("state");
if (stateSelect) {
    stateSelect.addEventListener("change", function () {
        setText("errorMessage", "");
        const districtSelect = document.getElementById("district");
        if (districtSelect) districtSelect.value = "";
        loadDistricts(this.value);
    });
}

const cropFilterSelect = document.getElementById("cropMetricFilter");
if (cropFilterSelect) {
    cropFilterSelect.addEventListener("change", function () {
        if (this.value) loadCropBenchmark(this.value);
    });
}

function updateSellingPriceUnits() {
    const cropSelect = document.getElementById("crop");
    const select = document.getElementById("saleUnit");
    if (!cropSelect || !select) return;
    const crop = cropSelect.value.trim().toLowerCase();
    const choices = crop === "coconut"
        ? [["nut", "Nut", 1], ["100_nuts", "100 nuts", 0.01], ["1000_nuts", "1,000 nuts", 0.001]]
        : ["cotton(lint)", "jute", "mesta"].includes(crop)
            ? [["bale", "Bale", 1]]
            : [["quintal", "Quintal (100 kg)", 10], ["kg", "Kilogram (kg)", 1000], ["tonne", "Tonne", 1]];
    const previousValue = select.value;
    select.replaceChildren(...choices.map(([value, label, factor]) => {
        const option = new Option(label, value);
        option.dataset.factor = String(factor);
        return option;
    }));
    select.value = choices.some(([value]) => value === previousValue) ? previousValue : choices[0][0];
    updateSellingPriceLabel();
}

function updateSellingPriceLabel() {
    const select = document.getElementById("saleUnit");
    setText("priceUnitLabel", select.selectedOptions[0]?.textContent || "selected unit");
}

function updateBrokerUnits() {
    const brokerCrop = document.getElementById("brokerCrop");
    const select = document.getElementById("brokerQuantityUnit");
    if (!brokerCrop || !select) return;
    const crop = brokerCrop.value.trim().toLowerCase();
    const choices = crop === "coconut"
        ? [["nut", "Nut"], ["100_nuts", "100 nuts"], ["1000_nuts", "1,000 nuts"]]
        : ["cotton(lint)", "jute", "mesta"].includes(crop)
            ? [["bale", "Bale"]]
            : [["quintal", "Quintal (100 kg)"], ["kg", "Kilogram (kg)"], ["tonne", "Tonne"]];
    const previousValue = select.value;
    select.replaceChildren(...choices.map(([value, label]) => new Option(label, value)));
    select.value = choices.some(([value]) => value === previousValue) ? previousValue : choices[0][0];
    updateBrokerPriceLabels();
}

function updateBrokerPriceLabels() {
    const unit = document.getElementById("brokerQuantityUnit").selectedOptions[0].textContent;
    document.getElementById("brokerBuyPrice").previousElementSibling.textContent = `Buying price (₹ / ${unit})`;
    document.getElementById("brokerSellPrice").previousElementSibling.textContent = `Selling price (₹ / ${unit})`;
}

function setFinanceMode(mode) {
    const isBroker = mode === "broker";
    document.querySelectorAll(".finance-mode-tab").forEach(button => {
        const active = button.dataset.financeMode === mode;
        button.classList.toggle("active", active);
        button.setAttribute("aria-pressed", String(active));
    });
    document.getElementById("farmerPredictionPanel").hidden = isBroker;
    document.getElementById("farmerResultPanel").hidden = isBroker;
    document.getElementById("brokerPanel").hidden = !isBroker;
}

document.querySelectorAll(".finance-mode-tab").forEach(button => {
    button.addEventListener("click", () => setFinanceMode(button.dataset.financeMode));
});
const cropSelectForUnits = document.getElementById("crop");
if (cropSelectForUnits) cropSelectForUnits.addEventListener("change", updateSellingPriceUnits);
const saleUnitSelect = document.getElementById("saleUnit");
if (saleUnitSelect) saleUnitSelect.addEventListener("change", updateSellingPriceLabel);
const brokerCropSelect = document.getElementById("brokerCrop");
if (brokerCropSelect) brokerCropSelect.addEventListener("change", updateBrokerUnits);
const brokerQuantityUnit = document.getElementById("brokerQuantityUnit");
if (brokerQuantityUnit) brokerQuantityUnit.addEventListener("change", updateBrokerPriceLabels);
const areaUnitSelect = document.getElementById("areaUnit");
if (areaUnitSelect) areaUnitSelect.addEventListener("change", function () {
    setText("areaLabel", `Field size (${this.value})`);
});
const fieldYearFilter = document.getElementById("fieldYearFilter");
if (fieldYearFilter) fieldYearFilter.addEventListener("change", function () {
    renderFieldRecords(this.value);
});
const fieldActivityFilter = document.getElementById("fieldActivityFilter");
if (fieldActivityFilter) fieldActivityFilter.addEventListener("change", function () {
    renderFieldRecords();
});
const fieldRecordsBody = document.getElementById("fieldRecordsBody");
if (fieldRecordsBody) fieldRecordsBody.addEventListener("click", function (event) {
    const button = event.target.closest(".remove-field-btn");
    if (!button) return;

    try {
        const remaining = readFieldRecords().filter(record => record.id !== button.dataset.recordId);
        localStorage.setItem(FIELD_RECORDS_KEY, JSON.stringify(remaining));
        renderFieldRecords();
    } catch (error) {
        setText("errorMessage", `Unable to remove the field record: ${error.message}`);
    }
});
const clearFieldRecords = document.getElementById("clearFieldRecords");
if (clearFieldRecords) clearFieldRecords.addEventListener("click", function () {
    if (!confirm("Clear all field profit/loss records saved in this browser?")) return;
    try {
        localStorage.removeItem(FIELD_RECORDS_KEY);
        renderFieldRecords("all");
    } catch (error) {
        setText("errorMessage", `Unable to clear saved field records: ${error.message}`);
    }
});

const predictionForm = document.getElementById("predictionForm");
if (predictionForm) ["input", "change"].forEach(eventName => {
    predictionForm.addEventListener(eventName, persistPredictionFormState);
});
if (predictionForm) predictionForm.addEventListener("submit", async function (event) {
    event.preventDefault();

    const button = document.getElementById("predictButton");
    const error = document.getElementById("errorMessage");
    const persistenceErrors = [];

    const fieldName = document.getElementById("fieldName").value.trim();
    const enteredArea = Number(document.getElementById("area").value);
    const areaUnit = document.getElementById("areaUnit").value;
    const input = {
        State: document.getElementById("state").value,
        District: document.getElementById("district").value,
        Crop: document.getElementById("crop").value,
        Year: Number(document.getElementById("year").value),
        Season: document.getElementById("season").value,
        Area: enteredArea * (areaUnit === "acres" ? 0.40468564224 : 1)
    };
    const sellingPrice = Number(document.getElementById("sellingPrice").value);
    const fieldCosts = Number(document.getElementById("seasonCostTotal").value);
    const saleUnitSelect = document.getElementById("saleUnit");
    const saleUnit = saleUnitSelect.value;
    const saleUnitFactor = Number(saleUnitSelect.selectedOptions[0]?.dataset.factor);

    error.textContent = "";

    if (
        !fieldName ||
        !input.State ||
        !input.District ||
        !input.Crop ||
        !input.Year ||
        !input.Season ||
        !Number.isFinite(input.Area) ||
        input.Area <= 0 ||
        !Number.isFinite(sellingPrice) ||
        sellingPrice < 0 ||
        !Number.isFinite(fieldCosts) ||
        fieldCosts < 0 ||
        !Number.isFinite(saleUnitFactor) ||
        saleUnitFactor <= 0
    ) {
        error.textContent = "Enter the field details, market price, and total field costs. Cost must be the whole-season total, not a per-area rate.";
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

        const prediction = Number(result.prediction);
        const estimatedProduction = Number(result.estimated_production);

        if (!Number.isFinite(prediction) || !Number.isFinite(estimatedProduction)) {
            throw new Error("The server returned an invalid prediction result.");
        }

        setText("yieldResult", prediction.toLocaleString("en-IN"));
        setText("yieldUnit", result.unit || "tonnes/hectare");
        setText(
            "estimatedProduction",
            `Estimated total production: ${estimatedProduction.toLocaleString("en-IN")} ${result.production_unit || "tonnes"}`
        );
        setText("recommendation", result.recommendation || "Consider local conditions before making agricultural decisions.");
        setText("predictionWarning", result.warning || "");
        setText("modelNote", `✦ Generated using ${result.algorithm || "XGBoost Regressor"}`);

        const saleQuantity = estimatedProduction * saleUnitFactor;
        const revenue = saleQuantity * sellingPrice;
        const costs = fieldCosts;
        const fieldRecord = {
            id: `${Date.now()}-${Math.random().toString(36).slice(2)}`,
            recordType: "farmer",
            recordName: fieldName,
            state: input.State,
            district: input.District,
            crop: input.Crop,
            year: input.Year,
            season: input.Season,
            area: enteredArea,
            areaUnit,
            areaHectares: input.Area,
            yield: prediction,
            yieldUnit: result.unit || "tonnes/hectare",
            production: estimatedProduction,
            productionUnit: result.production_unit || "tonnes",
            saleQuantity,
            saleUnit,
            sellingPrice,
            fieldCosts,
            revenue,
            costs,
            profit: revenue - costs
        };
        let fieldRecordSaved = false;
        try {
            saveFieldRecord(fieldRecord);
            fieldRecordSaved = true;
        } catch (storageError) {
            persistenceErrors.push(`Field calculation could not be saved in this browser: ${storageError.message}`);
        }
        if (fieldRecordSaved) {
            const activityFilter = document.getElementById("fieldActivityFilter");
            if (activityFilter) {
                activityFilter.value = "farmer";
                renderFieldRecords(String(input.Year));
            }
        }
        const displayRecommendation =
            `For ${fieldName}: estimated harvest ${saleQuantity.toLocaleString("en-IN")} ${saleUnitSelect.selectedOptions[0].textContent}, revenue ${inrFormatter.format(revenue)}, total field costs ${inrFormatter.format(costs)}, net ${fieldRecord.profit >= 0 ? "profit" : "loss"} ${inrFormatter.format(Math.abs(fieldRecord.profit))}.`;
        setText("recommendation", displayRecommendation);

        updateStatistics(result);
        renderPredictionComparison(result.comparison, result.unit);
        showExplanation(result.explanations, result.baseline, result.explanation_summary);
        try {
            savePredictionResult({
                prediction,
                estimated_production: estimatedProduction,
                unit: result.unit || "tonnes/hectare",
                production_unit: result.production_unit || "tonnes",
                recommendation: result.recommendation || "",
                displayRecommendation,
                warning: result.warning || "",
                algorithm: result.algorithm || "XGBoost Regressor",
                comparison: result.comparison,
                explanations: result.explanations,
                baseline: result.baseline,
                explanation_summary: result.explanation_summary
            });
        } catch (storageError) {
            persistenceErrors.push(`Prediction screen state could not be saved in this browser: ${storageError.message}`);
        }
        error.textContent = persistenceErrors.join(" ");
    } catch (err) {
        error.textContent = err.message;
    } finally {
        button.disabled = false;
        button.textContent = "✦ Generate AI Prediction";
    }
});

const brokerForm = document.getElementById("brokerForm");
if (brokerForm) brokerForm.addEventListener("submit", function (event) {
    event.preventDefault();
    const error = document.getElementById("brokerErrorMessage");
    error.textContent = "";

    const recordName = document.getElementById("brokerDealName").value.trim();
    const crop = document.getElementById("brokerCrop").value;
    const year = Number(document.getElementById("brokerYear").value);
    const saleUnitSelect = document.getElementById("brokerQuantityUnit");
    const saleUnit = saleUnitSelect.value;
    const quantity = Number(document.getElementById("brokerQuantity").value);
    const buyPrice = Number(document.getElementById("brokerBuyPrice").value);
    const sellPrice = Number(document.getElementById("brokerSellPrice").value);
    const extraCosts = Number(document.getElementById("brokerExtraCosts").value);

    if (
        !recordName || !crop || !Number.isInteger(year) || year < 1997 || year > 2026
        || !saleUnit || !Number.isFinite(quantity) || quantity <= 0
        || !Number.isFinite(buyPrice) || buyPrice < 0
        || !Number.isFinite(sellPrice) || sellPrice < 0
        || !Number.isFinite(extraCosts) || extraCosts < 0
    ) {
        error.textContent = "Enter a deal name, crop, year, positive quantity, and valid prices and extra costs.";
        return;
    }

    const revenue = quantity * sellPrice;
    const costs = quantity * buyPrice + extraCosts;
    const profit = revenue - costs;
    const record = {
        id: `${Date.now()}-${Math.random().toString(36).slice(2)}`,
        recordType: "broker",
        recordName,
        crop,
        year,
        season: "Trade",
        saleQuantity: quantity,
        saleUnit,
        buyPrice,
        sellPrice,
        extraCosts,
        revenue,
        costs,
        profit
    };

    let tradeRecordSaved = false;
    try {
        saveFieldRecord(record);
        tradeRecordSaved = true;
    } catch (storageError) {
        error.textContent = `Trade calculated, but could not be saved in this browser: ${storageError.message}`;
    }

    document.getElementById("brokerResult").hidden = false;
    setText("brokerRevenue", inrFormatter.format(revenue));
    setText("brokerCosts", inrFormatter.format(costs));
    setText("brokerNet", `${profit < 0 ? "Loss " : "Profit "}${inrFormatter.format(Math.abs(profit))}`);
    if (tradeRecordSaved) {
        const activityFilter = document.getElementById("fieldActivityFilter");
        if (activityFilter) {
            activityFilter.value = "broker";
            renderFieldRecords(String(year));
        }
    }
});

// ==========================================
// MOBILE SIDEBAR
// ==========================================

document.querySelectorAll(".sidebar nav").forEach(nav => {
    const recordsLink = nav.querySelector('a[href="/financial-records"]');
    if (recordsLink) nav.appendChild(recordsLink);
});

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
    renderFieldRecords();
    renderSavedFieldPredictions();
    await Promise.all([
        loadOptions(),
        loadStatistics(),
        loadAnalytics(),
        loadImportance(),
        loadModelComparison()
    ]);
    updateSellingPriceUnits();
    updateBrokerUnits();
    updateBrokerPriceLabels();
    const areaUnit = document.getElementById("areaUnit");
    if (areaUnit) setText("areaLabel", `Field size (${areaUnit.value})`);
    await restorePredictionFormState();
}

initializeDashboard();
