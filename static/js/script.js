
let importanceChart = null;
let explanationChart = null;
let modelComparisonChart = null;

// API endpoints
const API = {
    options: "/api/options",
    districts: "/api/districts",
    statistics: "/api/statistics",
    importance: "/api/importance",
    predict: "/api/predict",
    modelComparison: "/api/model-comparison"
};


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

function populateSelect(
    id,
    items,
    placeholder,
    valueKey = null,
    labelKey = null
) {
    const select = document.getElementById(id);

    if (!select) return;

    select.replaceChildren();

    const defaultOption = document.createElement("option");
    defaultOption.value = "";
    defaultOption.textContent = placeholder;

    select.appendChild(defaultOption);

    items.forEach(item => {
        const option = document.createElement("option");

        if (typeof item === "object") {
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
        const response = await fetch(API.options);

        if (!response.ok) {
            throw new Error("Unable to load agricultural options.");
        }

        const data = await response.json();

        populateSelect("state", data.states, "Select state");
        populateSelect("crop", data.crops, "Select crop");
        populateSelect("season", data.seasons, "Select season");

        // Historical years supplied by the dataset
        const years = [...data.years];

        // Add experimental future years without duplicates
        const existingYears = new Set(
            years.map(item => Number(item.value))
        );

        for (let year = 2021; year <= 2026; year++) {
            if (!existingYears.has(year)) {
                years.push({
                    value: year,
                    label: `${year}-${String(year + 1).slice(-2)} (Experimental)`
                });
            }
        }

        years.sort((a, b) => Number(a.value) - Number(b.value));

        populateSelect(
            "year",
            years,
            "Select agricultural year",
            "value",
            "label"
        );

    } catch (error) {
        document.getElementById("errorMessage").textContent =
            error.message;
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
        const response = await fetch(
            `${API.districts}?state=${encodeURIComponent(state)}`
        );

        if (!response.ok) {
            throw new Error("Unable to load districts.");
        }

        const data = await response.json();

        populateSelect(
            "district",
            data.districts,
            "Select district"
        );

        districtSelect.disabled = data.districts.length === 0;

    } catch (error) {
        populateSelect("district", [], "Unable to load districts");

        document.getElementById("errorMessage").textContent =
            error.message;
    }
}


// ==========================================
// DATASET STATISTICS
// ==========================================

async function loadStatistics() {
    try {
        const response = await fetch(API.statistics);

        if (!response.ok) {
            throw new Error("Unable to load dataset statistics.");
        }

        const data = await response.json();

        document.getElementById("statRecords").textContent =
            Number(data.records).toLocaleString("en-IN");

        document.getElementById("statStates").textContent =
            data.states;

        document.getElementById("statCrops").textContent =
            data.crops;

    } catch (error) {
        console.error("Statistics error:", error);
    }
}


// ==========================================
// FEATURE IMPORTANCE CHART
// ==========================================

async function loadImportance() {
    try {
        const response = await fetch(API.importance);

        if (!response.ok) {
            throw new Error("Unable to load feature importance.");
        }

        const rawData = await response.json();

        if (!Array.isArray(rawData) || rawData.length === 0) {
            throw new Error("No feature importance data available.");
        }

        // Sort features from highest to lowest importance
        const data = rawData
            .filter(item => Number.isFinite(Number(item.importance)))
            .sort((a, b) =>
                Number(b.importance) - Number(a.importance)
            );

        const canvas = document.getElementById("importanceChart");

        if (!canvas) return;

        if (importanceChart) {
            importanceChart.destroy();
        }

        importanceChart = new Chart(canvas, {
            type: "bar",

            data: {
                labels: data.map(item => item.feature),

                datasets: [{
                    label: "Feature Importance",

                    data: data.map(item => Number(item.importance)),

                    backgroundColor: data.map((item, index) => {
                        const opacity = Math.max(
                            0.45,
                            1 - index * 0.055
                        );

                        return `rgba(25,195,125,${opacity})`;
                    }),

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

                interaction: {
                    intersect: false,
                    mode: "index"
                },

                animation: {
                    duration: 1000,
                    easing: "easeOutQuart"
                },

                plugins: {
                    legend: {
                        display: false
                    },

                    tooltip: {
                        callbacks: {
                            label: context =>
                                " Importance: " +
                                Number(context.raw).toFixed(5)
                        }
                    }
                },

                scales: {
                    x: {
                        beginAtZero: true,

                        title: {
                            display: true,
                            text: "Importance Score",
                            color: "#8fae9b",
                            padding: 12
                        },

                        grid: {
                            color: chartGridColor,
                            drawBorder: false
                        },

                        border: {
                            display: false
                        },

                        ticks: {
                            color: "#9bb7a5",
                            padding: 8
                        }
                    },

                    y: {
                        grid: {
                            display: false
                        },

                        border: {
                            display: false
                        },

                        ticks: {
                            color: "#c5dacc",
                            padding: 9
                        }
                    }
                }
            }
        });

    } catch (error) {
        console.error("Feature importance error:", error);
    }
}


// ==========================================
// UPDATE PREDICTED YIELD KPI
// ==========================================

function updateStatistics(result) {
    document.getElementById("statYield").textContent =
        Number(result.prediction).toLocaleString("en-IN");

    document.getElementById("statYieldUnit").textContent =
        result.unit;
}


// ==========================================
// SHAP EXPLANATION CHART
// ==========================================

function showExplanation(data, baseline) {
    const canvas = document.getElementById("explanationChart");
    const explanationText =
        document.getElementById("explanationText");

    if (explanationChart) {
        explanationChart.destroy();
        explanationChart = null;
    }

    if (!Array.isArray(data) || data.length === 0) {
        explanationText.textContent =
            "Explanation is not available.";

        return;
    }

    const validData = data.filter(item =>
        Number.isFinite(Number(item.impact))
    );

    // Sort by absolute contribution to show strongest factors first
    const sortedData = [...validData].sort(
        (a, b) =>
            Math.abs(Number(b.impact)) -
            Math.abs(Number(a.impact))
    );

    explanationChart = new Chart(canvas, {
        type: "bar",

        data: {
            labels: sortedData.map(item => item.feature),

            datasets: [{
                label: "Model Contribution",

                data: sortedData.map(item =>
                    Number(item.impact)
                ),

                backgroundColor: sortedData.map(item =>
                    Number(item.impact) >= 0
                        ? "rgba(25,195,125,0.85)"
                        : "rgba(255,105,105,0.85)"
                ),

                borderColor: sortedData.map(item =>
                    Number(item.impact) >= 0
                        ? "#19c37d"
                        : "#ff7272"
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

            animation: {
                duration: 900,
                easing: "easeOutQuart"
            },

            plugins: {
                legend: {
                    display: true,

                    position: "bottom",

                    labels: {
                        color: "#c5dacc",
                        usePointStyle: true,
                        pointStyle: "rectRounded",
                        padding: 20
                    }
                },

                tooltip: {
                    callbacks: {
                        label: context => {
                            const value = Number(context.raw);

                            return " Contribution: " +
                                value.toFixed(6);
                        }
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
                        color: context =>
                            context.tick.value === 0
                                ? "rgba(121,239,182,0.55)"
                                : chartGridColor,

                        lineWidth: context =>
                            context.tick.value === 0 ? 2 : 1,

                        drawBorder: false
                    },

                    border: {
                        display: false
                    },

                    ticks: {
                        color: "#9bb7a5"
                    }
                },

                y: {
                    grid: {
                        display: false
                    },

                    border: {
                        display: false
                    },

                    ticks: {
                        color: "#c5dacc",
                        padding: 8
                    }
                }
            }
        }
    });

    // Build explanation text safely
    explanationText.replaceChildren();

    const heading = document.createElement("h3");
    heading.textContent = "Individual feature contributions";

    explanationText.appendChild(heading);

    if (baseline !== undefined) {
        const baselineText = document.createElement("p");

        baselineText.textContent =
            "Model baseline yield: " + baseline;

        explanationText.appendChild(baselineText);
    }

    sortedData.forEach(item => {
        const paragraph = document.createElement("p");

        const impact = Number(item.impact);

        const direction = impact >= 0
            ? "Positive contribution"
            : "Negative contribution";

        paragraph.textContent =
            item.feature + ": " +
            impact.toFixed(6) +
            " (" + direction + ")";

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
        const response = await fetch(API.modelComparison);

        if (!response.ok) {
            throw new Error("Unable to load model comparison.");
        }

        const data = await response.json();

        if (!Array.isArray(data) || data.length === 0) {
            throw new Error("No model comparison data available.");
        }

        const canvas =
            document.getElementById("modelComparisonChart");

        if (!canvas) return;

        if (modelComparisonChart) {
            modelComparisonChart.destroy();
        }

        modelComparisonChart = new Chart(canvas, {
            type: "bar",

            data: {
                labels: data.map(item => item.Model),

                datasets: [
                    {
                        label: "MAE",

                        data: data.map(item =>
                            Number(item.MAE)
                        ),

                        backgroundColor: "rgba(25,195,125,0.85)",
                        borderColor: "#19c37d",
                        borderWidth: 1,
                        borderRadius: 7,
                        borderSkipped: false,
                        maxBarThickness: 45
                    },

                    {
                        label: "RMSE",

                        data: data.map(item =>
                            Number(item.RMSE)
                        ),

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

                animation: {
                    duration: 1000,
                    easing: "easeOutQuart"
                },

                interaction: {
                    intersect: false,
                    mode: "index"
                },

                plugins: {
                    legend: {
                        display: true,

                        position: "bottom",

                        labels: {
                            color: "#c5dacc",
                            usePointStyle: true,
                            pointStyle: "rectRounded",
                            padding: 22
                        }
                    },

                    tooltip: {
                        callbacks: {
                            label: context =>
                                " " + context.dataset.label +
                                ": " +
                                Number(context.raw).toFixed(4)
                        }
                    }
                },

                scales: {
                    x: {
                        grid: {
                            display: false
                        },

                        border: {
                            display: false
                        },

                        ticks: {
                            color: "#c5dacc",
                            padding: 10
                        }
                    },

                    y: {
                        beginAtZero: true,

                        title: {
                            display: true,
                            text: "Prediction Error",
                            color: "#8fae9b",
                            padding: 12
                        },

                        grid: {
                            color: chartGridColor,
                            drawBorder: false
                        },

                        border: {
                            display: false
                        },

                        ticks: {
                            color: "#9bb7a5",
                            padding: 9
                        }
                    }
                }
            }
        });

        renderMetricTable(
            "modelComparisonChart",
            ["Model", "MAE", "RMSE", "R2"],
            data
        );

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

        // Keep the table outside the fixed-height chart area
        parent.insertAdjacentElement("afterend", table);
    }

    const wrapper = document.createElement("div");

    wrapper.style.overflowX = "auto";
    wrapper.style.marginTop = "22px";
    wrapper.style.borderTop =
        "1px solid rgba(255,255,255,.07)";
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
        th.style.borderBottom =
            "1px solid rgba(121,239,182,.2)";

        header.appendChild(th);
    });

    htmlTable.appendChild(header);

    data.forEach((item, index) => {
        const tr = document.createElement("tr");

        if (index % 2 === 0) {
            tr.style.background =
                "rgba(255,255,255,.018)";
        }

        columns.forEach(column => {
            const td = document.createElement("td");

            const value = item[column];

            if (typeof value === "number") {
                td.textContent = Number.isFinite(value)
                    ? value.toFixed(3)
                    : "--";
            } else {
                td.textContent = value ?? "--";
            }

            td.style.padding = "12px";
            td.style.color = "#c5dacc";
            td.style.whiteSpace = "nowrap";
            td.style.borderBottom =
                "1px solid rgba(255,255,255,.06)";

            tr.appendChild(td);
        });

        htmlTable.appendChild(tr);
    });

    wrapper.appendChild(htmlTable);
    table.replaceChildren(wrapper);
}


// ==========================================
// HANDLE STATE SELECTION
// ==========================================

document.getElementById("state").addEventListener(
    "change",
    function () {
        document.getElementById("errorMessage").textContent = "";
        loadDistricts(this.value);
    }
);


// ==========================================
// PREDICTION FORM
// ==========================================

document.getElementById("predictionForm").addEventListener(
    "submit",
    async function (event) {

        event.preventDefault();

        const button =
            document.getElementById("predictButton");

        const error =
            document.getElementById("errorMessage");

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
            error.textContent =
                "Please complete all fields with valid values.";

            return;
        }

        button.disabled = true;
        button.textContent = "Generating Prediction...";

        try {
            const response = await fetch(API.predict, {
                method: "POST",

                headers: {
                    "Content-Type": "application/json"
                },

                body: JSON.stringify(input)
            });

            const result = await response.json();

            if (!response.ok) {
                throw new Error(
                    result.error || "Prediction failed."
                );
            }

            // Display predicted yield
            document.getElementById("yieldResult").textContent =
                Number(result.prediction).toLocaleString("en-IN");

            document.getElementById("yieldUnit").textContent =
                result.unit;

            // Display recommendation
            document.getElementById("recommendation").textContent =
                result.recommendation;

            // Display model warning
            document.getElementById("predictionWarning").textContent =
                result.warning;

            // Display model algorithm
            document.getElementById("modelNote").textContent =
                "✦ Generated using " + result.algorithm;

            // Update KPI
            updateStatistics(result);

            // Display SHAP explanation
            showExplanation(
                result.explanations,
                result.baseline
            );

        } catch (err) {
            error.textContent = err.message;

        } finally {
            button.disabled = false;
            button.textContent = "✦ Generate AI Prediction";
        }
    }
);


// ==========================================
// MOBILE SIDEBAR
// ==========================================

const menuToggle = document.getElementById("menuToggle");
const sidebar = document.querySelector(".sidebar");
const overlay = document.getElementById("sidebarOverlay");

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


// ==========================================
// INITIALIZE HARVESTIQ DASHBOARD
// ==========================================

async function initializeDashboard() {
    await Promise.all([
        loadOptions(),
        loadStatistics(),
        loadImportance(),
        loadModelComparison()
    ]);
}

initializeDashboard();
