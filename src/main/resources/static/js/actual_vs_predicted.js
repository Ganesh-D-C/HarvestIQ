let avpChart = null;
let filtersInitialized = false;

async function fetchJson(url) {
    const response = await fetch(url);
    const contentType = response.headers.get("content-type") || "";
    if (!contentType.includes("application/json")) {
        throw new Error(`Unexpected non-JSON response (HTTP ${response.status}).`);
    }
    const payload = await response.json();
    if (!response.ok) {
        throw new Error(payload.error || `Request failed (${response.status}).`);
    }
    return payload;
}

function fillSelect(id, values, label) {
    const el = document.getElementById(id);
    if (!el) return;
    const current = el.value;
    el.replaceChildren();
    const first = document.createElement("option");
    first.value = "";
    first.textContent = label;
    el.appendChild(first);
    values.forEach(v => {
        const opt = document.createElement("option");
        opt.value = v;
        opt.textContent = v;
        el.appendChild(opt);
    });
    el.value = current;
}

async function loadActualVsPredicted() {
    const errorEl = document.getElementById("avpError");
    errorEl.textContent = "";

    const crop = document.getElementById("avpCrop").value;
    const state = document.getElementById("avpState").value;
    const year = document.getElementById("avpYear").value;

    const params = new URLSearchParams();
    if (crop) params.set("crop", crop);
    if (state) params.set("state", state);
    if (year) params.set("year", year);

    const url = "/api/actual-vs-predicted" + (params.toString() ? `?${params}` : "");

    try {
        const res = await fetchJson(url);

        if (!filtersInitialized && res.filters) {
            fillSelect("avpCrop", res.filters.crops || [], "All Crops");
            fillSelect("avpState", res.filters.states || [], "All States");
            fillSelect("avpYear", res.filters.years || [], "All Years");
            filtersInitialized = true;
        }

        document.getElementById("avpRecords").textContent =
            Number(res.records || 0).toLocaleString("en-IN");

        const metrics = res.metrics || {};
        document.getElementById("avpMae").textContent =
            metrics.mae !== undefined ? Number(metrics.mae).toFixed(3) : "--";
        document.getElementById("avpRmse").textContent =
            metrics.rmse !== undefined ? Number(metrics.rmse).toFixed(3) : "--";
        document.getElementById("avpR2").textContent =
            metrics.r2 !== null && metrics.r2 !== undefined ? Number(metrics.r2).toFixed(3) : "--";

        renderScatter(res.data || []);
        renderTable(res.data || []);
    } catch (err) {
        errorEl.textContent = err.message;
    }
}

function renderScatter(rows) {
    const canvas = document.getElementById("avpScatterChart");
    if (!canvas) return;
    if (avpChart) avpChart.destroy();

    const points = rows.slice(0, 300).map(r => ({
        x: Number(r.Actual_Yield),
        y: Number(r.Predicted_Yield)
    }));

    avpChart = new Chart(canvas, {
        type: "scatter",
        data: {
            datasets: [{
                label: "Actual vs Predicted Yield",
                data: points,
                backgroundColor: "rgba(25,195,125,0.65)",
                borderColor: "#79efb6",
                pointRadius: 4
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: { legend: { labels: { color: "#c5dacc" } } },
            scales: {
                x: {
                    title: { display: true, text: "Actual Yield", color: "#8fae9b" },
                    grid: { color: "rgba(158,207,175,0.09)" }
                },
                y: {
                    title: { display: true, text: "Predicted Yield", color: "#8fae9b" },
                    grid: { color: "rgba(158,207,175,0.09)" }
                }
            }
        }
    });
}

function renderTable(rows) {
    const container = document.getElementById("avpTableContainer");
    if (!container) return;

    if (!rows.length) {
        container.innerHTML = '<p class="chart-note">No matching holdout records found.</p>';
        return;
    }

    const wrapper = document.createElement("div");
    wrapper.style.overflowX = "auto";

    const table = document.createElement("table");
    table.style.width = "100%";
    table.style.borderCollapse = "collapse";
    table.style.fontSize = "12px";

    const cols = ["State", "District", "Year", "Crop", "Season", "Actual_Yield", "Predicted_Yield"];
    const thead = document.createElement("tr");
    cols.forEach(c => {
        const th = document.createElement("th");
        th.textContent = c.replaceAll("_", " ");
        th.style.padding = "10px";
        th.style.textAlign = "left";
        th.style.color = "#79efb6";
        th.style.borderBottom = "1px solid rgba(121,239,182,.2)";
        thead.appendChild(th);
    });
    table.appendChild(thead);

    rows.slice(0, 50).forEach((row, idx) => {
        const tr = document.createElement("tr");
        if (idx % 2 === 0) tr.style.background = "rgba(255,255,255,.02)";
        cols.forEach(c => {
            const td = document.createElement("td");
            const val = row[c];
            td.textContent =
                typeof val === "number" && !Number.isInteger(val)
                    ? val.toFixed(3)
                    : (val ?? "--");
            td.style.padding = "10px";
            td.style.color = "#c5dacc";
            td.style.borderBottom = "1px solid rgba(255,255,255,.05)";
            tr.appendChild(td);
        });
        table.appendChild(tr);
    });

    wrapper.appendChild(table);
    container.replaceChildren(wrapper);
}

document.getElementById("applyAvpBtn").addEventListener("click", loadActualVsPredicted);
document.getElementById("resetAvpBtn").addEventListener("click", () => {
    document.getElementById("avpCrop").value = "";
    document.getElementById("avpState").value = "";
    document.getElementById("avpYear").value = "";
    loadActualVsPredicted();
});

const menuToggle = document.getElementById("menuToggle");
const sidebar = document.querySelector(".sidebar");
const overlay = document.getElementById("sidebarOverlay");
if (menuToggle && sidebar && overlay) {
    menuToggle.addEventListener("click", () => {
        sidebar.classList.toggle("open");
        overlay.classList.toggle("show");
    });
    overlay.addEventListener("click", () => {
        sidebar.classList.remove("open");
        overlay.classList.remove("show");
    });
}

loadActualVsPredicted();
