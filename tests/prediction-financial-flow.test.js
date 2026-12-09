const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");

const projectRoot = path.resolve(__dirname, "..");
const script = fs.readFileSync(
    path.join(projectRoot, "src", "main", "resources", "static", "js", "script.js"),
    "utf8"
).replace(/\r\n/g, "\n");
const explainablePage = fs.readFileSync(
    path.join(projectRoot, "src", "main", "resources", "templates", "explainable_ai.html"),
    "utf8"
);

function extract(startMarker, endMarker) {
    const start = script.indexOf(startMarker);
    const end = script.indexOf(endMarker, start);
    assert.notEqual(start, -1, `Missing source marker: ${startMarker}`);
    assert.notEqual(end, -1, `Missing source marker: ${endMarker}`);
    return script.slice(start, end);
}

const readRecordsSource = extract(
    "function readFieldRecords() {",
    "\n\nfunction renderFieldRecords"
);
const saveRecordSource = extract(
    "function saveFieldRecord(record) {",
    "\n\n// ==========================================\n// HELPER FUNCTIONS"
);
const savedPredictionsSource = extract(
    "function renderSavedFieldPredictions() {",
    "\n\nfunction saveFieldRecord"
);
const predictionStateSource = extract(
    "const PREDICTION_STATE_KEY =",
    "\nfunction readFieldRecords()"
);
const financialNavSource = extract(
    "document.querySelectorAll(\".sidebar nav\").forEach(nav => {",
    "\n\nconst menuToggle"
);
const farmerHandlerSource = extract(
    "const predictionForm = document.getElementById(\"predictionForm\");",
    "\n\nconst brokerForm ="
);
const brokerHandlerSource = extract(
    "const brokerForm = document.getElementById(\"brokerForm\");",
    "\n\n// ==========================================\n// MOBILE SIDEBAR"
);

function createHarness(storageFails) {
    const elements = new Map();
    const recordsKey = "harvestiq.fieldRecords.v2";
    const storedValues = new Map();
    const localStorage = {
        getItem(key) {
            return storedValues.get(key) ?? null;
        },
        setItem(key, value) {
            if (storageFails) throw new Error("QuotaExceededError");
            storedValues.set(key, String(value));
        }
    };

    function addElement(id, value = "") {
        const element = {
            id,
            value,
            textContent: "",
            hidden: false,
            disabled: false,
            listeners: {},
            addEventListener(type, callback) {
                this.listeners[type] = callback;
            }
        };
        elements.set(id, element);
        return element;
    }

    [
        "predictionForm", "brokerForm", "fieldName", "state", "district", "crop",
        "year", "season", "area", "areaUnit", "saleUnit", "sellingPrice",
        "seasonCostTotal", "predictButton", "errorMessage", "yieldResult",
        "yieldUnit", "estimatedProduction", "recommendation", "predictionWarning",
        "modelNote", "brokerDealName", "brokerCrop", "brokerYear",
        "brokerQuantityUnit", "brokerQuantity", "brokerBuyPrice", "brokerSellPrice",
        "brokerExtraCosts", "brokerErrorMessage", "brokerResult", "brokerRevenue",
        "brokerCosts", "brokerNet"
    ].forEach(id => addElement(id));

    Object.assign(elements.get("fieldName"), { value: "North Plot" });
    Object.assign(elements.get("state"), { value: "State A" });
    Object.assign(elements.get("district"), { value: "District A" });
    Object.assign(elements.get("crop"), { value: "Rice" });
    Object.assign(elements.get("year"), { value: "2020" });
    Object.assign(elements.get("season"), { value: "Kharif" });
    Object.assign(elements.get("area"), { value: "2" });
    Object.assign(elements.get("areaUnit"), { value: "hectares" });
    Object.assign(elements.get("sellingPrice"), { value: "100" });
    Object.assign(elements.get("seasonCostTotal"), { value: "50" });
    Object.assign(elements.get("saleUnit"), {
        selectedOptions: [{ textContent: "Quintal", dataset: { factor: "10" } }]
    });
    Object.assign(elements.get("brokerDealName"), { value: "Market Trade" });
    Object.assign(elements.get("brokerCrop"), { value: "Rice" });
    Object.assign(elements.get("brokerYear"), { value: "2020" });
    Object.assign(elements.get("brokerQuantityUnit"), {
        value: "quintal",
        selectedOptions: [{ textContent: "Quintal" }]
    });
    Object.assign(elements.get("brokerQuantity"), { value: "5" });
    Object.assign(elements.get("brokerBuyPrice"), { value: "10" });
    Object.assign(elements.get("brokerSellPrice"), { value: "20" });
    Object.assign(elements.get("brokerExtraCosts"), { value: "3" });
    elements.get("brokerResult").hidden = true;

    const document = {
        getElementById: id => elements.get(id) || null
    };
    const { saveFieldRecord } = new Function(
        "localStorage",
        "FIELD_RECORDS_KEY",
        `${readRecordsSource}\n${saveRecordSource}\nreturn { saveFieldRecord };`
    )(localStorage, recordsKey);
    let recordRefreshes = 0;
    const dependencies = {
        document,
        API: { predict: "/api/predict" },
        fetchJson: async () => ({
            prediction: 1.25,
            estimated_production: 2.5,
            unit: "tonnes/hectare",
            production_unit: "tonnes",
            algorithm: "XGBoost",
            recommendation: "Model recommendation.",
            warning: "",
            comparison: { predicted_yield: 1.25, crop_avg_yield: 1, state_crop_avg_yield: 1.1 }
        }),
        setText(id, value) {
            const element = document.getElementById(id);
            if (element) element.textContent = value;
        },
        inrFormatter: new Intl.NumberFormat("en-IN", {
            style: "currency",
            currency: "INR",
            maximumFractionDigits: 0
        }),
        saveFieldRecord,
        renderFieldRecords() {
            recordRefreshes++;
        },
        persistPredictionFormState() {},
        savePredictionResult() {},
        updateStatistics() {},
        renderPredictionComparison() {}
    };

    new Function(...Object.keys(dependencies), farmerHandlerSource)(...Object.values(dependencies));
    new Function("document", "saveFieldRecord", "renderFieldRecords", "setText", "inrFormatter", brokerHandlerSource)(
        document,
        saveFieldRecord,
        dependencies.renderFieldRecords,
        dependencies.setText,
        dependencies.inrFormatter
    );

    return {
        elements,
        recordRefreshCount: () => recordRefreshes,
        records: () => JSON.parse(storedValues.get(recordsKey) || "[]")
    };
}

test("Explainable AI only shows global feature importance", () => {
    assert.match(explainablePage, /Global Feature Importance/);
    assert.doesNotMatch(explainablePage, /Individual Prediction Explanation|explanationChart|explanationText/);
    assert.doesNotMatch(script, /\bshowExplanation\b|explanationChart/);
});

test("farmer and broker calculations save records without the records-page filter", async () => {
    const app = createHarness(false);

    await app.elements.get("predictionForm").listeners.submit({ preventDefault() {} });
    assert.match(app.elements.get("recommendation").textContent, /2,500/);
    assert.match(app.elements.get("recommendation").textContent, /2,450/);
    assert.equal(app.elements.get("errorMessage").textContent, "");
    assert.equal(app.records()[0].recordType, "farmer");

    await app.elements.get("brokerForm").listeners.submit({ preventDefault() {} });
    assert.equal(app.elements.get("brokerResult").hidden, false);
    assert.match(app.elements.get("brokerNet").textContent, /Profit.*47/);
    assert.equal(app.records().length, 2);
    assert.equal(app.recordRefreshCount(), 0);
});

test("financial results remain visible and storage failures are reported", async () => {
    const app = createHarness(true);

    await app.elements.get("predictionForm").listeners.submit({ preventDefault() {} });
    assert.match(app.elements.get("recommendation").textContent, /2,450/);
    assert.match(app.elements.get("errorMessage").textContent, /QuotaExceededError/);

    await app.elements.get("brokerForm").listeners.submit({ preventDefault() {} });
    assert.equal(app.elements.get("brokerResult").hidden, false);
    assert.match(app.elements.get("brokerNet").textContent, /Profit.*47/);
    assert.match(app.elements.get("brokerErrorMessage").textContent, /QuotaExceededError/);
});

test("saved predictions are reloaded from browser storage on the analytics page", () => {
    const record = {
        recordType: "farmer",
        recordName: "North Plot",
        year: 2024,
        crop: "Rice",
        season: "Kharif",
        yield: 3.2,
        yieldUnit: "tonnes/hectare",
        production: 64,
        productionUnit: "tonnes",
        revenue: 300,
        costs: 120,
        profit: 180
    };
    const body = {
        rows: [],
        replaceChildren() {
            this.rows = [];
        },
        insertRow() {
            const row = {
                cells: [],
                insertCell() {
                    const cell = { textContent: "", className: "" };
                    this.cells.push(cell);
                    return cell;
                }
            };
            this.rows.push(row);
            return row;
        }
    };
    const elements = new Map([
        ["savedFieldPredictionsBody", body],
        ["savedFieldPredictionCount", { textContent: "" }],
        ["savedFieldPredictionsError", { textContent: "" }]
    ]);
    const localStorage = {
        getItem: () => JSON.stringify([record])
    };
    const document = {
        getElementById: id => elements.get(id) || null
    };
    const setText = (id, value) => {
        const element = document.getElementById(id);
        if (element) element.textContent = value;
    };
    const renderPredictions = new Function(
        "localStorage",
        "FIELD_RECORDS_KEY",
        "document",
        "setText",
        "inrFormatter",
        `${readRecordsSource}\n${savedPredictionsSource}\nreturn renderSavedFieldPredictions;`
    )(
        localStorage,
        "harvestiq.fieldRecords.v2",
        document,
        setText,
        new Intl.NumberFormat("en-IN", { style: "currency", currency: "INR" })
    );

    renderPredictions();

    assert.equal(elements.get("savedFieldPredictionCount").textContent, "1 saved field prediction");
    assert.equal(body.rows.length, 1);
    assert.equal(body.rows[0].cells[0].textContent, "North Plot");
    assert.equal(body.rows[0].cells[2].textContent, "Rice / Kharif");
    assert.equal(body.rows[0].cells[7].textContent.includes("180"), true);
});

test("prediction form inputs and result survive navigation and stale results clear after edits", async () => {
    const storedValues = new Map();
    const storage = {
        getItem(key) {
            return storedValues.get(key) ?? null;
        },
        setItem(key, value) {
            storedValues.set(key, String(value));
        }
    };

    function createPage() {
        const elements = new Map();
        function add(id, value = "") {
            const element = { id, value, textContent: "", options: [] };
            elements.set(id, element);
            return element;
        }
        function addSelect(id, values) {
            const select = add(id);
            select.options = values.map(value => ({ value }));
            return select;
        }

        add("predictionForm");
        add("fieldName");
        add("area");
        add("sellingPrice");
        add("seasonCostTotal");
        addSelect("state", ["", "State A"]);
        addSelect("district", [""]);
        addSelect("crop", ["", "Rice"]);
        addSelect("year", ["", "2024"]);
        addSelect("season", ["", "Kharif"]);
        addSelect("areaUnit", ["", "hectares", "acres"]);
        addSelect("saleUnit", ["", "quintal", "kg"]);
        [
            "areaLabel", "priceUnitLabel", "yieldResult", "yieldUnit",
            "estimatedProduction", "recommendation", "predictionWarning", "modelNote"
        ].forEach(id => add(id));

        const document = { getElementById: id => elements.get(id) || null };
        const dependencies = {
            localStorage: storage,
            document,
            setText(id, value) {
                const element = document.getElementById(id);
                if (element) element.textContent = value;
            },
            async loadDistricts() {
                elements.get("district").options = [{ value: "" }, { value: "District A" }];
            },
            updateSellingPriceUnits() {},
            updateSellingPriceLabel() {},
            updateStatistics() {},
            renderPredictionComparison() {},
            showExplanation() {}
        };
        const state = new Function(
            ...Object.keys(dependencies),
            `${predictionStateSource}\nreturn { persistPredictionFormState, savePredictionResult, restorePredictionFormState };`
        )(...Object.values(dependencies));
        return { elements, state };
    }

    const firstPage = createPage();
    Object.assign(firstPage.elements.get("fieldName"), { value: "North Plot" });
    Object.assign(firstPage.elements.get("state"), { value: "State A" });
    Object.assign(firstPage.elements.get("district"), { value: "District A" });
    Object.assign(firstPage.elements.get("crop"), { value: "Rice" });
    Object.assign(firstPage.elements.get("year"), { value: "2024" });
    Object.assign(firstPage.elements.get("season"), { value: "Kharif" });
    Object.assign(firstPage.elements.get("area"), { value: "2.5" });
    Object.assign(firstPage.elements.get("areaUnit"), { value: "hectares" });
    Object.assign(firstPage.elements.get("saleUnit"), { value: "quintal" });
    Object.assign(firstPage.elements.get("sellingPrice"), { value: "100" });
    Object.assign(firstPage.elements.get("seasonCostTotal"), { value: "250" });
    firstPage.state.persistPredictionFormState();
    firstPage.state.savePredictionResult({
        prediction: 3.2,
        estimated_production: 8,
        unit: "tonnes/hectare",
        production_unit: "tonnes",
        recommendation: "Use local guidance.",
        displayRecommendation: "North Plot: estimated harvest 80 quintal."
    });

    const nextPage = createPage();
    await nextPage.state.restorePredictionFormState();

    assert.equal(nextPage.elements.get("fieldName").value, "North Plot");
    assert.equal(nextPage.elements.get("state").value, "State A");
    assert.equal(nextPage.elements.get("district").value, "District A");
    assert.equal(nextPage.elements.get("crop").value, "Rice");
    assert.equal(nextPage.elements.get("year").value, "2024");
    assert.equal(nextPage.elements.get("season").value, "Kharif");
    assert.equal(nextPage.elements.get("area").value, "2.5");
    assert.equal(nextPage.elements.get("saleUnit").value, "quintal");
    assert.equal(nextPage.elements.get("yieldResult").textContent, "3.2");
    assert.equal(nextPage.elements.get("estimatedProduction").textContent, "Estimated total production: 8 tonnes");
    assert.equal(
        nextPage.elements.get("recommendation").textContent,
        "North Plot: estimated harvest 80 quintal."
    );

    nextPage.elements.get("area").value = "4";
    nextPage.state.persistPredictionFormState();
    const savedState = JSON.parse(storedValues.get("harvestiq.predictionState.v1"));
    assert.equal(savedState.inputs.area, "4");
    assert.equal(savedState.result, null);
});

test("Records & Profitability is moved to the end of the sidebar navigation", () => {
    const links = [
        { href: "/" },
        { href: "/financial-records" },
        { href: "/data-analytics" }
    ];
    const nav = {
        querySelector(selector) {
            assert.equal(selector, 'a[href="/financial-records"]');
            return links.find(link => link.href === "/financial-records");
        },
        appendChild(link) {
            links.splice(links.indexOf(link), 1);
            links.push(link);
        }
    };
    new Function("document", financialNavSource)({
        querySelectorAll(selector) {
            assert.equal(selector, ".sidebar nav");
            return [nav];
        }
    });

    assert.equal(links.at(-1).href, "/financial-records");

    const actualVsPredicted = fs.readFileSync(
        path.join(projectRoot, "src", "main", "resources", "templates", "actual_vs_predicted.html"),
        "utf8"
    );
    const templateNav = actualVsPredicted.match(/<nav>([\s\S]*?)<\/nav>/);
    assert.ok(templateNav);
    const hrefs = [...templateNav[1].matchAll(/<a\b[^>]*href="([^"]+)"/g)].map(match => match[1]);
    assert.equal(hrefs.at(-1), "/financial-records");
});
