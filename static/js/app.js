document.addEventListener("DOMContentLoaded", () => {
    const dropZone = document.getElementById("dropZone");
    const imageInput = document.getElementById("imageInput");
    const dropPrompt = document.getElementById("dropPrompt");
    const imagePreview = document.getElementById("imagePreview");
    const analyzeBtn = document.getElementById("analyzeBtn");
    const uploadForm = document.getElementById("uploadForm");
    const statusMessage = document.getElementById("statusMessage");
    const resultsSection = document.getElementById("resultsSection");

    let currentFile = null;

    dropZone.addEventListener("click", () => imageInput.click());

    dropZone.addEventListener("dragover", (e) => {
        e.preventDefault();
        dropZone.style.borderColor = "#06b6d4";
    });

    dropZone.addEventListener("dragleave", () => {
        dropZone.style.borderColor = "#374151";
    });

    dropZone.addEventListener("drop", (e) => {
        e.preventDefault();
        dropZone.style.borderColor = "#374151";
        if (e.dataTransfer.files && e.dataTransfer.files[0]) {
            handleFile(e.dataTransfer.files[0]);
        }
    });

    imageInput.addEventListener("change", (e) => {
        if (e.target.files && e.target.files[0]) {
            handleFile(e.target.files[0]);
        }
    });

    function handleFile(file) {
        currentFile = file;
        const reader = new FileReader();
        reader.onload = (event) => {
            imagePreview.src = event.target.result;
            imagePreview.classList.remove("hidden");
            dropPrompt.classList.add("hidden");
            analyzeBtn.disabled = false;
        };
        reader.readAsDataURL(file);
    }

    uploadForm.addEventListener("submit", async (e) => {
        e.preventDefault();
        if (!currentFile) return;

        analyzeBtn.disabled = true;
        analyzeBtn.textContent = "ANALYZING SPECIMEN...";

        const formData = new FormData();
        formData.append("file", currentFile);

        try {
            const response = await fetch("/analyze", {
                method: "POST",
                body: formData
            });

            if (!response.ok) {
                const errData = await response.json();
                throw new Error(errData.detail || "Analysis request failed.");
            }

            const data = await response.json();
            renderResults(data);
        } catch (err) {
            alert("Error: " + err.message);
        } finally {
            analyzeBtn.disabled = false;
            analyzeBtn.textContent = "ANALYZE IMAGE";
        }
    });

    function renderResults(res) {
        resultsSection.classList.remove("hidden");

        // Verdict & Technique
        const verdict = res.fusion?.classification || "UNKNOWN";
        const verdictEl = document.getElementById("verdictText");
        verdictEl.textContent = `${verdict} (${res.fusion?.confidence_percentage}%)`;

        const banner = document.getElementById("verdictBanner");
        if (verdict === "LIKELY STEGO") {
            banner.style.borderColor = "#ef4444";
            verdictEl.style.color = "#ef4444";
        } else if (verdict === "COVER") {
            banner.style.borderColor = "#10b981";
            verdictEl.style.color = "#10b981";
        } else {
            banner.style.borderColor = "#f59e0b";
            verdictEl.style.color = "#f59e0b";
        }

        document.getElementById("techniqueText").textContent =
            `${res.fusion?.technique} (${res.fusion?.technique_confidence}%)`;

        // Image Information
        document.getElementById("infoFormat").textContent = res.image?.format || "-";
        document.getElementById("infoDimensions").textContent = res.image?.dimensions || "-";
        document.getElementById("infoChannels").textContent = `${res.image?.channels} (${res.image?.color_mode})`;
        document.getElementById("infoSize").textContent = res.image?.size_formatted || "-";
        document.getElementById("infoHash").textContent = res.image?.sha256 || "-";

        // Traditional Stats
        document.getElementById("statLsb").textContent =
            res.traditional_analysis?.lsb?.summary?.lsb_anomaly_score || "-";
        document.getElementById("statChi").textContent =
            res.traditional_analysis?.chi_square?.average_indication_score || "-";
        document.getElementById("statCorr").textContent =
            res.traditional_analysis?.pixel_correlation?.overall_correlation || "-";
        document.getElementById("statEntropy").textContent =
            `${res.traditional_analysis?.entropy?.average_lsb_entropy} / 1.0000`;

        // CNN Stats
        document.getElementById("cnnStego").textContent =
            `${((res.cnn_analysis?.stego_probability || 0) * 100).toFixed(2)}%`;
        document.getElementById("cnnCover").textContent =
            `${((res.cnn_analysis?.cover_probability || 0) * 100).toFixed(2)}%`;
        document.getElementById("cnnTech").textContent =
            `${res.cnn_analysis?.technique} (${((res.cnn_analysis?.technique_probability || 0) * 100).toFixed(1)}%)`;
        document.getElementById("cnnEngine").textContent = res.cnn_analysis?.model_engine || "PyTorch StegoNet";

        // Extraction
        const ext = res.extraction || {};
        document.getElementById("extStatus").textContent = ext.status || "FAILED";
        if (ext.recovered_text) {
            document.getElementById("recoveredTextContainer").classList.remove("hidden");
            document.getElementById("recoveredText").textContent = ext.recovered_text;
        } else {
            document.getElementById("recoveredTextContainer").classList.add("hidden");
        }
        document.getElementById("extractionInterp").textContent = ext.interpretation || ext.message || "";

        // Report links
        if (res.report) {
            document.getElementById("btnDownloadJson").href = res.report.json_url;
            document.getElementById("btnViewHtml").href = res.report.html_url;
        }

        resultsSection.scrollIntoView({ behavior: "smooth" });
    }
});
