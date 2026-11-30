const imageInput = document.getElementById("leafImage");
const dropzone = document.getElementById("uploadDropzone");
const preview = document.getElementById("imagePreview");
const previewContainer = document.getElementById("previewContainer");
const analyzeButton = document.getElementById("analyzeButton");
const statusMessage = document.getElementById("statusMessage");
const resultSection = document.getElementById("resultSection");

let selectedImage = null;
let previewUrl = null;

function showStatus(message, type = "normal") {
    statusMessage.textContent = message;
    statusMessage.style.color = type === "error" ? "#ff9999" : "#79efb6";
}

async function fetchJson(url, options = {}) {
    const response = await fetch(url, options);
    const contentType = response.headers.get("content-type") || "";

    if (!contentType.includes("application/json")) {
        throw new Error(
            response.ok
                ? "Server returned an unexpected non-JSON response."
                : `Server error (HTTP ${response.status}). Please try again.`
        );
    }

    const data = await response.json();

    if (!response.ok || data.success === false) {
        throw new Error(data.error || `Prediction failed (HTTP ${response.status}).`);
    }

    return data;
}

function handleSelectedFile(file) {
    if (!file) return;

    const validTypes = ["image/jpeg", "image/png"];
    const validExt = /\.(jpe?g|png)$/i.test(file.name || "");

    if (!validTypes.includes(file.type) && !validExt) {
        showStatus("Unsupported format. Please select a JPG, JPEG, or PNG image.", "error");
        imageInput.value = "";
        return;
    }

    if (file.size > 10 * 1024 * 1024) {
        showStatus("Image exceeds 10 MB limit. Please choose a smaller image.", "error");
        imageInput.value = "";
        return;
    }

    selectedImage = file;

    if (previewUrl) URL.revokeObjectURL(previewUrl);
    previewUrl = URL.createObjectURL(file);

    preview.onload = () => {
        previewContainer.hidden = false;
    };

    preview.onerror = () => {
        showStatus("Unable to preview this image.", "error");
    };

    preview.src = previewUrl;
    analyzeButton.disabled = false;
    resultSection.hidden = true;

    showStatus(`Selected: ${file.name}`);
}

imageInput.addEventListener("change", function () {
    handleSelectedFile(this.files[0]);
});

if (dropzone) {
    ["dragenter", "dragover"].forEach(eventName => {
        dropzone.addEventListener(eventName, event => {
            event.preventDefault();
            event.stopPropagation();
            dropzone.classList.add("drag-over");
        });
    });

    ["dragleave", "drop"].forEach(eventName => {
        dropzone.addEventListener(eventName, event => {
            event.preventDefault();
            event.stopPropagation();
            dropzone.classList.remove("drag-over");
        });
    });

    dropzone.addEventListener("drop", event => {
        const droppedFile = event.dataTransfer && event.dataTransfer.files[0];
        if (droppedFile) {
            handleSelectedFile(droppedFile);
        }
    });
}

document.getElementById("removeImage").addEventListener("click", function () {
    imageInput.value = "";
    selectedImage = null;

    if (previewUrl) URL.revokeObjectURL(previewUrl);
    previewUrl = null;

    preview.src = "";
    previewContainer.hidden = true;
    analyzeButton.disabled = true;
    resultSection.hidden = true;

    showStatus("Image removed.");
});

// Rough visual estimate only; not disease segmentation.
function estimateAffectedArea(image) {
    if (!image.complete || !image.naturalWidth) return null;

    const canvas = document.createElement("canvas");
    const ctx = canvas.getContext("2d");

    const scale = Math.min(1, 400 / image.naturalWidth);
    canvas.width = Math.max(1, Math.round(image.naturalWidth * scale));
    canvas.height = Math.max(1, Math.round(image.naturalHeight * scale));

    ctx.drawImage(image, 0, 0, canvas.width, canvas.height);
    const pixels = ctx.getImageData(0, 0, canvas.width, canvas.height).data;

    let leafPixels = 0;
    let discoloredPixels = 0;

    for (let i = 0; i < pixels.length; i += 4) {
        const r = pixels[i];
        const g = pixels[i + 1];
        const b = pixels[i + 2];

        const max = Math.max(r, g, b);
        const min = Math.min(r, g, b);
        const delta = max - min;

        let hue = 0;
        if (delta !== 0) {
            if (max === r) {
                hue = 60 * (((g - b) / delta) % 6);
            } else if (max === g) {
                hue = 60 * ((b - r) / delta + 2);
            } else {
                hue = 60 * ((r - g) / delta + 4);
            }
        }
        if (hue < 0) hue += 360;

        const saturation = max === 0 ? 0 : (delta / max) * 100;

        if (hue >= 20 && hue <= 100 && saturation > 25 && max > 35) {
            leafPixels++;
            if (
                (hue >= 20 && hue <= 38 && saturation > 45) ||
                (hue <= 30 && saturation > 40 && max < 180)
            ) {
                discoloredPixels++;
            }
        }
    }

    if (leafPixels < 100) return null;
    return ((discoloredPixels / leafPixels) * 100).toFixed(1);
}

function displayText(id, value) {
    const el = document.getElementById(id);
    if (el) el.textContent = value || "Information unavailable.";
}

analyzeButton.addEventListener("click", async function () {
    if (!selectedImage) return;

    const formData = new FormData();
    formData.append("image", selectedImage);

    analyzeButton.disabled = true;
    analyzeButton.textContent = "⏳ Analyzing Image...";
    resultSection.hidden = true;

    showStatus("AI is analyzing your plant image. Please wait...");

    try {
        const data = await fetchJson("/api/disease-predict", {
            method: "POST",
            body: formData
        });

        const guide = data.disease_info || {};

        displayText("plantName", guide.crop || "Unknown");
        displayText(
            "predictionName",
            (guide.disease || data.prediction || "Unknown").replaceAll("_", " ")
        );
        displayText("confidenceValue", Number(data.confidence).toFixed(1) + "%");

        const affected = estimateAffectedArea(preview);
        displayText("affectedPercent", affected === null ? "Unavailable" : affected + "%");

        displayText("symptoms", guide.symptoms);
        displayText("causes", guide.causes);
        displayText("prevention", guide.prevention || guide.management);
        displayText("treatment", guide.treatment || guide.management);
        displayText("management", guide.management);

        const warning =
            data.warning ||
            "Experimental prediction. Please verify with an agricultural expert.";

        displayText(
            "predictionWarning",
            Number(data.confidence) < 60
                ? warning + " Model confidence is low; do not rely on this result alone."
                : warning
        );

        const topList = document.getElementById("topPredictions");
        topList.replaceChildren();

        (data.top_predictions || []).forEach(item => {
            const li = document.createElement("li");
            li.className = "prediction-bar-row";

            const labelRow = document.createElement("div");
            labelRow.className = "prediction-bar-label";

            const nameSpan = document.createElement("span");
            nameSpan.textContent = (item.disease || "Unknown").replaceAll("_", " ");

            const pctSpan = document.createElement("strong");
            const pct = Math.max(0, Math.min(100, Number(item.confidence) || 0));
            pctSpan.textContent = pct.toFixed(1) + "%";

            labelRow.appendChild(nameSpan);
            labelRow.appendChild(pctSpan);

            const track = document.createElement("div");
            track.className = "prediction-bar-track";

            const fill = document.createElement("div");
            fill.className = "prediction-bar-fill";
            fill.style.width = `${pct}%`;

            track.appendChild(fill);
            li.appendChild(labelRow);
            li.appendChild(track);
            topList.appendChild(li);
        });

        resultSection.hidden = false;
        showStatus("Analysis completed successfully.");
    } catch (error) {
        showStatus(error.message || "Something went wrong.", "error");
    } finally {
        analyzeButton.disabled = !selectedImage;
        analyzeButton.textContent = "✦ Analyze Plant Image";
    }
});

// Mobile sidebar
const menuToggle = document.getElementById("menuToggle");
const sidebar = document.getElementById("sidebar");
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
