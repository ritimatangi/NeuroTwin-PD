/* static/js/dashboard.js */

// Read result_id from URL: /dashboard?id=<uuid>
const params   = new URLSearchParams(window.location.search);
const resultId = params.get("id");

if (resultId) {
  fetch("/api/result/" + resultId)
    .then(r => r.json())
    .then(j => {
      if (j.success) {
        renderAll(j.data);
      } else {
        // Result expired or not found — fall back to demo
        loadDemo();
      }
    })
    .catch(() => loadDemo());
} else {
  loadDemo();
}

function loadDemo() {
  fetch("/api/demo")
    .then(r => r.json())
    .then(j => { if (j.success) renderAll(j.data); });
}

function renderAll(d) {
  window.PARK_DATA = d;          // ← expose for chat_pdf.js (PDF + chatbot context)
  renderPatientBar(d.patient, d.summary);
  renderSummaryCards(d.summary);
  renderProgressionChart(d.charts.progression);
  renderContributionChart(d.charts.contributions);
  renderRiskChart(d.charts.risk_badge);
  renderBarChart("voiceChart", d.charts.voice_features, "#3498db");
  renderBarChart("gaitChart",  d.charts.gait_features,  "#2ecc71");
  renderBarChart("hwChart",    d.charts.hw_features,    "#e67e22");
  renderReport(d.report);
}

// ── Patient bar ───────────────────────────────────────────────────────────
function renderPatientBar(p, s) {
  if (!p) return;
  const nameEl = document.getElementById("patName");
  if (nameEl) nameEl.textContent = p.patient_name || "Patient";
  setText("patAge", p.age + " yr");
  setText("patSex", p.sex || "—");
  setText("patDur", p.disease_duration_years || "—");
  setText("patMed", p.on_medication ? "Yes" : "No");
  const badge = document.getElementById("riskBadge");
  if (badge) {
    badge.textContent = s.risk_label || "—";
    badge.style.background = s.risk_color || "#f39c12";
  }
}

// ── Summary cards ─────────────────────────────────────────────────────────
function renderSummaryCards(s) {
  if (!s) return;
  setText("motorVal", s.motor_updrs?.toFixed(1) ?? "—");
  setText("totalVal", s.total_updrs?.toFixed(1) ?? "—");
  setText("f3Val",   s.forecast_3m?.toFixed(1)  ?? "—");
  setText("f12Val",  s.forecast_12m?.toFixed(1) ?? "—");

  setWidth("motorBar", (s.motor_updrs / 56 * 100) + "%", s.risk_color);
  setWidth("totalBar", (s.total_updrs / 108 * 100) + "%", s.risk_color);

  const pill = document.getElementById("riskPill");
  if (pill) {
    pill.textContent = s.risk_label;
    pill.style.background = s.risk_color;
  }
}

// ── Progression line chart ────────────────────────────────────────────────
function renderProgressionChart(ch) {
  if (!ch) return;
  const upper = ch.y.map((v, i) => v + (ch.conf[i] || 0));
  const lower = ch.y.map((v, i) => v - (ch.conf[i] || 0));

  Plotly.newPlot("progressionChart", [
    {
      x: [...ch.x, ...ch.x.slice().reverse()],
      y: [...upper, ...lower.slice().reverse()],
      fill: "toself", fillcolor: ch.color + "22",
      line: { color: "transparent" },
      name: "Confidence", showlegend: false, type: "scatter"
    },
    {
      x: ch.x, y: ch.y,
      mode: "lines+markers",
      line: { color: ch.color, width: 3 },
      marker: { size: 9, color: ch.color },
      name: "UPDRS Forecast", type: "scatter"
    }
  ], layout({
    title: "", xaxis: { title: ch.x_label }, yaxis: { title: ch.y_label }
  }), config());
}

// ── Contribution donut ────────────────────────────────────────────────────
function renderContributionChart(ch) {
  if (!ch) return;
  Plotly.newPlot("contributionChart", [{
    labels: ch.labels, values: ch.values,
    marker: { colors: ch.colors },
    hole: 0.45, type: "pie",
    textinfo: "label+percent",
    textfont: { size: 13 }
  }], layout({ title: "", showlegend: false }), config());
}

// ── Risk bar chart ────────────────────────────────────────────────────────
function renderRiskChart(ch) {
  if (!ch) return;
  const colors = ["#27ae60", "#f39c12", "#e74c3c"];
  Plotly.newPlot("riskChart", [{
    x: ch.risk_labels, y: ch.probs.map(p => +(p * 100).toFixed(1)),
    marker: { color: colors },
    type: "bar", text: ch.probs.map(p => (p*100).toFixed(1) + "%"),
    textposition: "outside"
  }], layout({
    title: "", yaxis: { title: "Probability (%)", range: [0, 110] },
    xaxis: { title: "Risk Class" }
  }), config());
}

// ── Horizontal bar chart ──────────────────────────────────────────────────
function renderBarChart(containerId, ch, color) {
  if (!ch) return;
  const labels = ch.labels.slice().reverse();
  const values = ch.values.slice().reverse();
  const maxVal = Math.max(...values);

  Plotly.newPlot(containerId, [{
    x: values, y: labels,
    orientation: "h", type: "bar",
    marker: { color: color + "cc" },
    text: values.map(v => v.toFixed(4)),
    textposition: "auto",
    insidetextanchor: "end",
    cliponaxis: false,
  }], layout({
    title: "",
    margin: { l: 140, r: 60, t: 10, b: 30 },
    xaxis: { title: "Importance", range: [0, maxVal * 1.25] }
  }), config());
}

// ── Clinical report ───────────────────────────────────────────────────────
function renderReport(text) {
  const el = document.getElementById("reportText");
  if (!el || !text) return;

  // Convert common markdown to HTML
  let html = text
    // Code blocks (before other processing)
    .replace(/```[\s\S]*?```/g, m => `<pre>${m.replace(/```/g, "")}</pre>`)
    // H3 headers
    .replace(/^### (.+)$/gm, "<h3>$1</h3>")
    // H2 headers
    .replace(/^## (.+)$/gm, "<h2>$1</h2>")
    // H1 headers
    .replace(/^# (.+)$/gm, "<h1>$1</h1>")
    // Bold
    .replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>")
    // Italic
    .replace(/\*(.+?)\*/g, "<em>$1</em>")
    // Horizontal rules
    .replace(/^---+$/gm, "<hr>")
    // Bullet points
    .replace(/^\s*[•*-] (.+)$/gm, "<li>$1</li>")
    // Wrap consecutive <li> in <ul>
    .replace(/(<li>[\s\S]*?<\/li>)(\n(?!<li>))/g, "<ul>$1</ul>$2")
    // Double newlines → paragraph breaks
    .replace(/\n\n+/g, "</p><p>")
    // Single newlines → line breaks (inside paragraphs)
    .replace(/\n/g, "<br>");

  el.innerHTML = "<p>" + html + "</p>";
}

// ── Plotly helpers ────────────────────────────────────────────────────────
function layout(overrides = {}) {
  return {
    paper_bgcolor: "transparent",
    plot_bgcolor:  "transparent",
    font: { family: "Inter, sans-serif", size: 12, color: "#374151" },
    margin: { l: 50, r: 20, t: 20, b: 40 },
    autosize: true,
    ...overrides
  };
}
function config() {
  return { responsive: true, displayModeBar: false };
}

// ── DOM helpers ───────────────────────────────────────────────────────────
function setText(id, val)  { const e = document.getElementById(id); if (e) e.textContent = val; }
function setWidth(id, pct, color) {
  const e = document.getElementById(id);
  if (e) { e.style.width = pct; if (color) e.style.background = color; }
}
