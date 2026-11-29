
const imageInput = document.getElementById("leafImage");
const preview = document.getElementById("imagePreview");
const previewContainer = document.getElementById("previewContainer");
const analyzeButton = document.getElementById("analyzeButton");
const statusMessage = document.getElementById("statusMessage");
const resultSection = document.getElementById("resultSection");

let selectedImage = null;
let previewUrl = null;

function showStatus(message, type = "normal") {
    statusMessage.textContent = message;
    statusMessage.style.color =
        type === "error" ? "#ff9999" : "#79efb6";
}

imageInput.addEventListener("change", function () {
    const file = this.files[0];

    if (!file) return;

    if (!["image/jpeg", "image/png"].includes(file.type)) {
        showStatus("Please select a JPG or PNG image.", "error");
        this.value = "";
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

    showStatus("Image selected successfully.");
});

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

    const pixels = ctx.getImageData(
        0, 0, canvas.width, canvas.height
    ).data;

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

        const saturation = max === 0 ? 0 : delta / max * 100;

        // Approximate green/yellow leaf-coloured pixels.
        if (hue >= 20 && hue <= 100 && saturation > 25 && max > 35) {
            leafPixels++;

            // Approximate brown or yellow visual discoloration.
            if (
                (hue >= 20 && hue <= 38 && saturation > 45) ||
                (hue <= 30 && saturation > 40 && max < 180)
            ) {
                discoloredPixels++;
            }
        }
    }

    if (leafPixels < 100) return null;

    return (discoloredPixels / leafPixels * 100).toFixed(1);
}

function displayText(id, value) {
    document.getElementById(id).textContent = value || "Information unavailable.";
}

analyzeButton.addEventListener("click", async function () {
    if (!selectedImage) return;

    const formData = new FormData();
    formData.append("image", selectedImage);

    analyzeButton.disabled = true;
    analyzeButton.textContent = "Analyzing...";
    resultSection.hidden = true;

    showStatus("AI is analyzing your plant image. Please wait...");

    try {
        const response = await fetch("/api/disease-predict", {
            method: "POST",
            body: formData
        });

        const data = await response.json();

        if (!response.ok || !data.success) {
            throw new Error(data.error || "Prediction failed.");
        }

        const guide = data.disease_info || {};

        displayText("plantName", guide.crop || "Unknown");
        displayText(
            "predictionName",
            (guide.disease || data.prediction || "Unknown").replaceAll("_", " ")
        );

        displayText(
            "confidenceValue",
            Number(data.confidence).toFixed(1) + "%"
        );

        const affected = estimateAffectedArea(preview);

        displayText(
            "affectedPercent",
            affected === null ? "Unavailable" : affected + "%"
        );

        displayText("symptoms", guide.symptoms);
        displayText("causes", guide.causes);
        displayText("management", guide.management);

        const warning = data.warning ||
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

            li.textContent =
                (item.disease || "Unknown").replaceAll("_", " ") +
                " — " +
                Number(item.confidence).toFixed(1) +
                "%";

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
