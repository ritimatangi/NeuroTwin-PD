/* static/js/chat_pdf.js
 * ─────────────────────────────────────────────────────────────────────────
 * NEW FILE — adds Chat Assistant + Download Report to the dashboard.
 * Does NOT modify any existing JS or HTML.
 * Injected via a <script> tag at the bottom of dashboard.html.
 * ─────────────────────────────────────────────────────────────────────────
 */

(function () {
  "use strict";

  /* ══════════════════════════════════════════════════════════════════════
     STATE
     ══════════════════════════════════════════════════════════════════════ */
  let _chatHistory    = [];   // [{role:"user"|"model", parts:"..."}]
  let _isBotTyping    = false;

  // Helper: always read live data from window.PARK_DATA (set by dashboard.js)
  function getDashboardData() { return window.PARK_DATA || null; }

  /* ══════════════════════════════════════════════════════════════════════
     WAIT FOR DOM + renderAll hook
     ══════════════════════════════════════════════════════════════════════ */
  document.addEventListener("DOMContentLoaded", function () {
    injectHTML();
    bindEvents();
  });

  /* ══════════════════════════════════════════════════════════════════════
     1. INJECT HTML ELEMENTS
        – Floating "Ask AI" FAB
        – Chat side-panel + overlay
        – Download Report button (appended to .report-header)
     ══════════════════════════════════════════════════════════════════════ */
  function injectHTML() {
    /* ── 1a. Floating Action Button ── */
    const fab = document.createElement("button");
    fab.id        = "parkChatFab";
    fab.innerHTML = `<span class="fab-icon">💬</span> Ask AI <span class="fab-dot"></span>`;
    fab.setAttribute("aria-label", "Open Chat Assistant");
    document.body.appendChild(fab);

    /* ── 1b. Dark overlay ── */
    const overlay = document.createElement("div");
    overlay.id = "parkChatOverlay";
    document.body.appendChild(overlay);

    /* ── 1c. Chat side-panel ── */
    const panel = document.createElement("div");
    panel.id        = "parkChatPanel";
    panel.setAttribute("role", "dialog");
    panel.setAttribute("aria-label", "PARK Chat Assistant");
    panel.innerHTML = `
      <div class="chat-panel-header">
        <div class="chat-avatar">🤖</div>
        <div class="chat-title">
          <strong>PARK Assistant</strong>
          <span>Powered by Gemini 2.5 Flash</span>
        </div>
        <button class="chat-close-btn" id="parkChatClose" aria-label="Close chat">✕</button>
      </div>

      <div class="chat-messages" id="parkChatMessages"></div>

      <div class="chat-suggestions" id="parkChatChips">
        <button class="chat-chip">What does my UPDRS score mean?</button>
        <button class="chat-chip">Explain my risk classification</button>
        <button class="chat-chip">What is the progression forecast?</button>
        <button class="chat-chip">How does voice analysis work?</button>
      </div>

      <div class="chat-error-toast" id="parkChatError"></div>

      <div class="chat-input-row">
        <textarea id="parkChatInput" rows="1"
          placeholder="Ask about your results, Parkinson's, or platform usage…"
          aria-label="Type your message"></textarea>
        <button class="chat-send-btn" id="parkChatSend" aria-label="Send message">➤</button>
      </div>
    `;
    document.body.appendChild(panel);

    /* ── 1d. Download Report button (into .report-header) ── */
    const reportHeader = document.querySelector(".report-header");
    if (reportHeader) {
      const dlBtn = document.createElement("button");
      dlBtn.id        = "parkDownloadPdf";
      dlBtn.className = "btn-download-report";
      dlBtn.innerHTML = `<span class="btn-icon">⬇</span> Download Report`;
      dlBtn.setAttribute("title", "Download PDF report");
      // Insert before the last child (the Gemini AI badge) so it sits left of it
      reportHeader.appendChild(dlBtn);
    }

    /* ── 1e. Show welcome message ── */
    appendBotMessage(
      "Hello! I'm the PARK Assistant. I can help you understand your assessment results, " +
      "explain what biomarker scores mean, or answer questions about Parkinson's Disease. " +
      "How can I help you today?"
    );
  }

  /* ══════════════════════════════════════════════════════════════════════
     2. BIND EVENTS
     ══════════════════════════════════════════════════════════════════════ */
  function bindEvents() {
    /* FAB open */
    document.getElementById("parkChatFab").addEventListener("click", openChat);

    /* Close button + overlay click */
    document.addEventListener("click", function (e) {
      if (e.target.closest("#parkChatClose") || e.target.id === "parkChatOverlay") {
        closeChat();
      }
    });

    /* Escape key */
    document.addEventListener("keydown", function (e) {
      if (e.key === "Escape") closeChat();
    });

    /* Send on button click */
    document.getElementById("parkChatSend").addEventListener("click", sendMessage);

    /* Send on Enter (but not Shift+Enter) */
    document.getElementById("parkChatInput").addEventListener("keydown", function (e) {
      if (e.key === "Enter" && !e.shiftKey) {
        e.preventDefault();
        sendMessage();
      }
    });

    /* Auto-grow textarea */
    document.getElementById("parkChatInput").addEventListener("input", function () {
      this.style.height = "auto";
      this.style.height = Math.min(this.scrollHeight, 100) + "px";
    });

    /* Suggestion chips */
    document.getElementById("parkChatChips").addEventListener("click", function (e) {
      const chip = e.target.closest(".chat-chip");
      if (chip) {
        const text = chip.textContent.trim();
        document.getElementById("parkChatInput").value = text;
        sendMessage();
      }
    });

    /* Download button */
    document.addEventListener("click", function (e) {
      if (e.target.closest("#parkDownloadPdf")) {
        generatePDF();
      }
    });
  }

  function openChat() {
    const panel = document.getElementById("parkChatPanel");
    const overlay = document.getElementById("parkChatOverlay");
    if (panel) panel.classList.add("open");
    if (overlay) overlay.classList.add("visible");
    const fab = document.getElementById("parkChatFab");
    if (fab) fab.classList.remove("has-notification");
    const input = document.getElementById("parkChatInput");
    if (input) input.focus();
  }

  function closeChat() {
    const panel = document.getElementById("parkChatPanel");
    const overlay = document.getElementById("parkChatOverlay");
    if (panel) panel.classList.remove("open");
    if (overlay) overlay.classList.remove("visible");
  }

  /* ══════════════════════════════════════════════════════════════════════
     5. SEND MESSAGE
     ══════════════════════════════════════════════════════════════════════ */
  function sendMessage() {
    if (_isBotTyping) return;

    const input   = document.getElementById("parkChatInput");
    const message = input.value.trim();
    if (!message) return;

    input.value = "";
    input.style.height = "auto";
    hideError();

    appendUserMessage(message);
    _chatHistory.push({ role: "user", parts: message });

    showTypingIndicator();

    // Build context from live dashboard data
    const d = getDashboardData();
    const context = d
      ? Object.assign({}, d.summary || {}, { patient: d.patient || {} })
      : {};

    fetch("/api/chatbot", {
      method:  "POST",
      headers: { "Content-Type": "application/json" },
      body:    JSON.stringify({
        message:  message,
        history:  _chatHistory.slice(0, -1), // exclude the latest user msg (already in message)
        context:  context
      })
    })
      .then(function (r) { return r.json(); })
      .then(function (data) {
        removeTypingIndicator();
        if (data.success && data.reply) {
          appendBotMessage(data.reply);
          _chatHistory.push({ role: "model", parts: data.reply });
          // Show notification dot on FAB if panel is closed
          if (!document.getElementById("parkChatPanel").classList.contains("open")) {
            document.getElementById("parkChatFab").classList.add("has-notification");
          }
        } else {
          const errMsg = data.reply || "I'm sorry, something went wrong. Please try again.";
          appendBotMessage(errMsg);
          showError("API error — response may be incomplete.");
        }
      })
      .catch(function (err) {
        removeTypingIndicator();
        appendBotMessage("I'm having trouble connecting right now. Please check your internet connection and try again.");
        showError("Network error: " + err.message);
      })
      .finally(function () {
        _isBotTyping = false;
        document.getElementById("parkChatSend").disabled = false;
      });

    _isBotTyping = true;
    document.getElementById("parkChatSend").disabled = true;
  }

  /* ══════════════════════════════════════════════════════════════════════
     6. MESSAGE RENDERING HELPERS
     ══════════════════════════════════════════════════════════════════════ */
  function appendUserMessage(text) {
    const container = document.getElementById("parkChatMessages");
    const div = document.createElement("div");
    div.className = "chat-msg user";
    div.innerHTML = `
      <div class="chat-bubble">${escapeHtml(text)}</div>
      <span class="chat-time">${getTime()}</span>
    `;
    container.appendChild(div);
    scrollToBottom();
  }

  function appendBotMessage(text) {
    const container = document.getElementById("parkChatMessages");
    const div = document.createElement("div");
    div.className = "chat-msg bot";
    div.innerHTML = `
      <div class="chat-bubble">${formatBotText(text)}</div>
      <span class="chat-time">${getTime()}</span>
    `;
    container.appendChild(div);
    scrollToBottom();
  }

  function showTypingIndicator() {
    const container = document.getElementById("parkChatMessages");
    const div = document.createElement("div");
    div.className = "chat-msg bot";
    div.id = "parkTypingIndicator";
    div.innerHTML = `
      <div class="chat-typing-indicator">
        <span></span><span></span><span></span>
      </div>
    `;
    container.appendChild(div);
    scrollToBottom();
  }

  function removeTypingIndicator() {
    const el = document.getElementById("parkTypingIndicator");
    if (el) el.remove();
  }

  function scrollToBottom() {
    const c = document.getElementById("parkChatMessages");
    if (c) c.scrollTop = c.scrollHeight;
  }

  function showError(msg) {
    const el = document.getElementById("parkChatError");
    if (el) { el.textContent = msg; el.classList.add("visible"); }
  }
  function hideError() {
    const el = document.getElementById("parkChatError");
    if (el) el.classList.remove("visible");
  }

  function getTime() {
    return new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
  }

  function escapeHtml(str) {
    return str.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;")
              .replace(/"/g, "&quot;").replace(/'/g, "&#039;");
  }

  /** Light markdown-to-HTML for bot replies */
  function formatBotText(text) {
    return escapeHtml(text)
      .replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>")
      .replace(/\*(.+?)\*/g, "<em>$1</em>")
      .replace(/\n\n+/g, "</p><p>")
      .replace(/\n/g, "<br>");
  }

  /* ══════════════════════════════════════════════════════════════════════
     7. PDF GENERATION
        Uses the browser's built-in print dialog (print-to-PDF).
        A hidden <iframe> loads a formatted print page; no extra library needed.
     ══════════════════════════════════════════════════════════════════════ */
  function generatePDF() {
    const btn = document.getElementById("parkDownloadPdf");
    if (btn) { btn.classList.add("loading"); btn.textContent = " Preparing…"; }

    try {
      const html = buildPrintHTML();
      const blob = new Blob([html], { type: "text/html" });
      const url  = URL.createObjectURL(blob);

      // Open in a new window and trigger print
      const win = window.open(url, "_blank",
        "width=850,height=1100,scrollbars=yes,resizable=yes");

      if (!win) {
        // Pop-up blocked — fallback: download the HTML
        const a = document.createElement("a");
        a.href     = url;
        a.download = getPDFFilename().replace(".pdf", ".html");
        a.click();
        alert("Pop-ups are blocked. The report has been downloaded as an HTML file. Open it and use Ctrl+P → Save as PDF.");
      } else {
        win.onload = function () {
          setTimeout(function () {
            win.print();
            URL.revokeObjectURL(url);
          }, 600);
        };
      }
    } catch (e) {
      console.error("PDF generation error:", e);
      alert("Could not generate the report. Please try again.");
    } finally {
      if (btn) {
        btn.classList.remove("loading");
        btn.innerHTML = `<span class="btn-icon">⬇</span> Download Report`;
      }
    }
  }

  function getPDFFilename() {
    const d = getDashboardData();
    const name = d && d.patient && d.patient.patient_name
      ? d.patient.patient_name.replace(/\s+/g, "_")
      : "Patient";
    const date = new Date().toISOString().slice(0, 10);
    return `PARK_Report_${name}_${date}.pdf`;
  }

  function buildPrintHTML() {
    const d = getDashboardData();
    const summary = (d && d.summary) || {};
    const patient = (d && d.patient) || {};
    const report  = (d && d.report)  || "Report not available.";
    const date    = new Date().toLocaleDateString("en-GB", {
      year: "numeric", month: "long", day: "numeric"
    });

    /* ── Summary table rows ── */
    const summaryRows = [
      ["Motor UPDRS",           (summary.motor_updrs  != null ? summary.motor_updrs.toFixed(1)  + " / 56"  : "—")],
      ["Total UPDRS",           (summary.total_updrs  != null ? summary.total_updrs.toFixed(1)  + " / 108" : "—")],
      ["Risk Classification",   summary.risk_label    || "—"],
      ["Forecast (3 months)",   (summary.forecast_3m  != null ? summary.forecast_3m.toFixed(1)             : "—")],
      ["Forecast (6 months)",   (summary.forecast_6m  != null ? summary.forecast_6m.toFixed(1)             : "—")],
      ["Forecast (12 months)",  (summary.forecast_12m != null ? summary.forecast_12m.toFixed(1)            : "—")],
    ].map(function (row) {
      return `<tr><td class="td-label">${row[0]}</td><td>${row[1]}</td></tr>`;
    }).join("");

    /* ── Patient info ── */
    const patientRows = [
      ["Patient Name",      patient.patient_name          || "—"],
      ["Age",               patient.age != null ? patient.age + " years" : "—"],
      ["Sex",               patient.sex                   || "—"],
      ["Disease Duration",  patient.disease_duration_years != null
                              ? patient.disease_duration_years + " years" : "—"],
      ["On Medication",     patient.on_medication != null
                              ? (patient.on_medication ? "Yes" : "No") : "—"],
    ].map(function (row) {
      return `<tr><td class="td-label">${row[0]}</td><td>${row[1]}</td></tr>`;
    }).join("");

    /* ── Report text (convert simple markdown) ── */
    const reportHtml = report
      .replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;")
      .replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>")
      .replace(/^#{1,3} (.+)$/gm, "<h4>$1</h4>")
      .replace(/^\s*[•*-] (.+)$/gm, "<li>$1</li>")
      .replace(/\n\n+/g, "</p><p>")
      .replace(/\n/g, "<br>");

    return `<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1.0"/>
<title>PARK Clinical Report — ${patient.patient_name || "Patient"}</title>
<style>
  @page { size: A4; margin: 22mm 18mm; }
  * { margin: 0; padding: 0; box-sizing: border-box; }
  body {
    font-family: 'Segoe UI', Arial, sans-serif;
    font-size: 11pt;
    color: #1a1a2e;
    line-height: 1.6;
  }
  /* Header */
  .pdf-header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    border-bottom: 3px solid #2E4F8A;
    padding-bottom: 12px;
    margin-bottom: 20px;
  }
  .pdf-logo { font-size: 22pt; font-weight: 800; color: #2E4F8A; letter-spacing: 3px; }
  .pdf-logo-sub { font-size: 8pt; color: #6b7280; display: block; }
  .pdf-meta { text-align: right; font-size: 9pt; color: #6b7280; }

  /* Section headings */
  .pdf-section-title {
    font-size: 10pt;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.8px;
    color: #2E4F8A;
    background: #f0f4fa;
    padding: 6px 10px;
    border-left: 4px solid #2E4F8A;
    margin: 18px 0 10px;
  }

  /* Tables */
  table { width: 100%; border-collapse: collapse; font-size: 10pt; }
  td { padding: 6px 10px; border-bottom: 1px solid #e5e7eb; vertical-align: top; }
  .td-label { font-weight: 600; color: #374151; width: 46%; }
  tr:last-child td { border-bottom: none; }

  /* Report body */
  .report-body {
    font-size: 10pt;
    line-height: 1.75;
    color: #1a1a2e;
    white-space: pre-wrap;
    word-break: break-word;
  }
  .report-body h4 { margin: 12px 0 4px; font-size: 11pt; color: #2E4F8A; }
  .report-body p  { margin-bottom: 8px; }
  .report-body li { margin-left: 18px; margin-bottom: 3px; }
  .report-body strong { color: #1a1a2e; }

  /* Risk badge */
  .risk-pill {
    display: inline-block;
    padding: 3px 12px;
    border-radius: 12px;
    font-weight: 700;
    font-size: 9pt;
    color: #fff;
    background: #f39c12;
  }

  /* Footer */
  .pdf-footer {
    margin-top: 32px;
    padding-top: 10px;
    border-top: 1px solid #e5e7eb;
    font-size: 8pt;
    color: #9ca3af;
    display: flex;
    justify-content: space-between;
  }

  @media print {
    body { -webkit-print-color-adjust: exact; print-color-adjust: exact; }
    .no-print { display: none; }
  }
</style>
</head>
<body>

<!-- Header -->
<div class="pdf-header">
  <div>
    <div class="pdf-logo">PARK <span style="font-size:12pt;font-weight:400;">🧠</span></div>
    <span class="pdf-logo-sub">Parkinson's AI Research &amp; Knowledge Platform</span>
  </div>
  <div class="pdf-meta">
    <div><strong>Report Date:</strong> ${date}</div>
    <div><strong>Report Type:</strong> Multi-Modal Assessment</div>
    <div><strong>Status:</strong> For Clinical / Research Use Only</div>
  </div>
</div>

<!-- Patient Information -->
<div class="pdf-section-title">Patient Information</div>
<table><tbody>${patientRows}</tbody></table>

<!-- Assessment Summary -->
<div class="pdf-section-title">Assessment Summary</div>
<table><tbody>${summaryRows}</tbody></table>

<!-- AI Clinical Report -->
<div class="pdf-section-title">AI-Generated Clinical Recommendations</div>
<div class="report-body"><p>${reportHtml}</p></div>

<!-- Footer -->
<div class="pdf-footer">
  <span>Generated by PARK AI Assessment System — For research/clinical support only.</span>
  <span>${date}</span>
</div>

</body>
</html>`;
  }

})(); // end IIFE
