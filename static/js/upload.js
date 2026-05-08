/* static/js/upload.js */

// ── Drop zone setup ───────────────────────────────────────────────────────
document.querySelectorAll(".drop-zone").forEach(zone => {
  const inputName = zone.dataset.input;
  const input     = zone.querySelector("input[type=file]");
  const previewId = zone.id.replace("Drop", "Preview");
  const preview   = document.getElementById(previewId);

  zone.addEventListener("click", () => input.click());

  zone.addEventListener("dragover", e => {
    e.preventDefault();
    zone.classList.add("active");
  });
  zone.addEventListener("dragleave", () => zone.classList.remove("active"));

  zone.addEventListener("drop", e => {
    e.preventDefault();
    zone.classList.remove("active");
    const file = e.dataTransfer.files[0];
    if (file) setFile(input, file, zone, preview);
  });

  input.addEventListener("change", () => {
    if (input.files[0]) setFile(input, input.files[0], zone, preview);
  });
});

function setFile(input, file, zone, preview) {
  // Create a new DataTransfer to inject file into input
  const dt = new DataTransfer();
  dt.items.add(file);
  input.files = dt.files;

  zone.classList.add("has-file");
  preview.textContent = `✓ ${file.name} (${(file.size/1024).toFixed(1)} KB)`;

  // Image preview for spiral
  if (zone.id === "spiralDrop" && file.type.startsWith("image/")) {
    const thumbEl = document.getElementById("spiralThumb");
    const wrap    = document.getElementById("spiralImgPreview");
    if (thumbEl && wrap) {
      const reader = new FileReader();
      reader.onload = e => { thumbEl.src = e.target.result; wrap.style.display = "block"; };
      reader.readAsDataURL(file);
    }
  }
}

// ── Form submission ───────────────────────────────────────────────────────
const form      = document.getElementById("uploadForm");
const progress  = document.getElementById("progressBar");
const fill      = document.getElementById("progressFill");
const label     = document.getElementById("progressLabel");
const errBox    = document.getElementById("errorMsg");
const btn       = document.getElementById("analyzeBtn");
const demoBtn   = document.getElementById("demoBtn");

const STEPS = [
  [15,  "Uploading files..."],
  [30,  "Extracting voice features..."],
  [50,  "Analyzing gait patterns..."],
  [65,  "Processing spiral drawing..."],
  [80,  "Running fusion model..."],
  [90,  "Generating AI report..."],
  [98,  "Building dashboard..."],
];

function showProgress(pct, text) {
  progress.style.display = "block";
  fill.style.width = pct + "%";
  label.textContent = text;
}

// Keeps looping so the bar never appears frozen
function animateProgress() {
  let i = 0;
  let elapsed = 0;
  const slow_msgs = [
    "Loading AI models (first run)...",
    "Extracting biomarkers...",
    "Almost there — running fusion...",
    "Generating clinical report...",
    "Finalising results...",
  ];
  let slowIdx = 0;

  const ticker = setInterval(() => {
    elapsed++;
    if (i < STEPS.length) {
      showProgress(STEPS[i][0], STEPS[i][1]);
      i++;
    } else {
      // Pulse between 92–98 with slow messages so it looks alive
      const pct = 92 + (elapsed % 7);
      showProgress(pct, slow_msgs[slowIdx % slow_msgs.length] + " (" + elapsed + "s)");
      slowIdx++;
    }
  }, 1000);
  return ticker;
}

form.addEventListener("submit", async e => {
  e.preventDefault();
  errBox.style.display = "none";
  btn.disabled = true;
  btn.textContent = " Analyzing...";

  const ticker = animateProgress();
  const data   = new FormData(form);

  try {
    const res  = await fetch("/api/predict", { method: "POST", body: data });
    const json = await res.json();

    clearInterval(ticker);
    showProgress(100, "Complete!");

    if (json.success) {
      setTimeout(() => { window.location.href = "/dashboard?id=" + json.result_id; }, 600);
    } else {
      throw new Error(json.error || "Server error");
    }
  } catch (err) {
    clearInterval(ticker);
    progress.style.display = "none";
    errBox.style.display   = "block";
    errBox.textContent     = "Error: " + err.message;
    btn.disabled   = false;
    btn.textContent = " Analyze Patient";
  }
});

demoBtn.addEventListener("click", async () => {
  demoBtn.disabled    = true;
  demoBtn.textContent = " Loading demo...";
  const ticker = animateProgress();

  try {
    const res  = await fetch("/api/demo");
    const json = await res.json();
    clearInterval(ticker);
    showProgress(100, "Demo ready!");

    if (json.success) {
      setTimeout(() => { window.location.href = "/dashboard?id=" + json.result_id; }, 600);
    }
  } catch (err) {
    clearInterval(ticker);
    errBox.style.display = "block";
    errBox.textContent   = "Demo failed: " + err.message;
  } finally {
    demoBtn.disabled    = false;
    demoBtn.textContent = " Run Demo";
  }
});
