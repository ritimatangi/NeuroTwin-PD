"""
routes/chatbot.py
─────────────────────────────────────────────────────────────────
Chatbot endpoint powered by Gemini 2.5 Flash.
Answers queries about PARK platform usage, predictions, and results.
This file is NEW — it does NOT modify any existing code.
"""

import json
from flask import Blueprint, request, jsonify
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

chatbot_bp = Blueprint("chatbot", __name__)

# ── System context for Gemini ─────────────────────────────────────────────
SYSTEM_PROMPT = """You are PARK Assistant, an AI chatbot integrated into the PARK (Parkinson's AI Research & Knowledge) platform.

PARK is a clinical decision-support system that analyses three biomarkers for Parkinson's Disease:
1. Voice/Speech — detects dysphonia (jitter, shimmer, HNR, PPE, RPDE, DFA)
2. Gait — analyses walking patterns (stride variability, cadence, freezing index)
3. Handwriting — evaluates spiral drawings (tremor amplitude, line smoothness)

The platform uses deep learning (CNN + LSTM + Fusion models) to predict:
- Motor UPDRS score (0–56): measures motor symptom severity
- Total UPDRS score (0–108): overall disease severity
- Risk classification: Slow / Moderate / Fast progression
- 3, 6, and 12-month UPDRS forecasts via a Digital Twin model

You help users understand:
- What their prediction results mean
- How each biomarker contributes to the score
- What UPDRS scores indicate clinically
- How to interpret the progression forecast
- Platform usage (uploading files, running analysis, downloading reports)
- General Parkinson's Disease information

Keep answers clear, empathetic, and concise. Always remind users that PARK is for research/clinical support only and not a replacement for professional medical advice.

If the user shares specific result data (UPDRS scores, risk class, etc.), use that context to give a personalised explanation.
"""


@chatbot_bp.route("/api/chatbot", methods=["POST"])
def chatbot():
    """
    POST body (JSON):
      {
        "message": "user message",
        "history": [{"role": "user"|"model", "parts": "text"}, ...],
        "context": { ...optional result summary... }
      }
    """
    try:
        body    = request.get_json(force=True) or {}
        message = body.get("message", "").strip()
        history = body.get("history", [])   # list of {role, parts} dicts
        ctx     = body.get("context", {})   # optional: summary dict from dashboard

        if not message:
            return jsonify({"success": False, "error": "Empty message"}), 400

        from config import GEMINI_API_KEY
        import google.generativeai as genai

        genai.configure(api_key=GEMINI_API_KEY)
        # Note: google-generativeai 0.7.x does not support system_instruction
        # as a constructor kwarg — inject the system prompt as the first turn.
        model = genai.GenerativeModel(model_name="gemini-2.5-flash")

        # Build Gemini-format history (list of Content dicts)
        # Always start history with system prompt as a user→model exchange
        gemini_history = [
            {"role": "user",  "parts": "You are PARK Assistant. " + SYSTEM_PROMPT + "\n\nPlease acknowledge your role."},
            {"role": "model", "parts": "Understood. I am PARK Assistant, an AI integrated into the PARK platform. I'll help you understand Parkinson's assessments, UPDRS scores, biomarker results, and platform usage. How can I assist you today?"}
        ]

        # Inject patient context as an additional exchange if provided
        if ctx:
            ctx_text = _format_context(ctx)
            if ctx_text:
                gemini_history.append({
                    "role":  "user",
                    "parts": f"Here is the patient's current assessment result:\n{ctx_text}\nPlease keep this in mind for our conversation."
                })
                gemini_history.append({
                    "role":  "model",
                    "parts": "Understood. I have noted the patient's assessment results and will use them to provide context-aware answers. How can I help you?"
                })

        # Append the real conversation history
        for entry in history:
            role  = entry.get("role", "user")
            parts = entry.get("parts", "")
            if role in ("user", "model") and parts:
                gemini_history.append({"role": role, "parts": parts})

        chat     = model.start_chat(history=gemini_history)
        response = chat.send_message(message)
        reply    = response.text.strip()

        return jsonify({"success": True, "reply": reply})

    except Exception as e:
        import traceback
        traceback.print_exc()
        # Return a safe fallback message
        return jsonify({
            "success": False,
            "error": str(e),
            "reply": "I'm sorry, I encountered an issue connecting to the AI service. Please try again in a moment."
        }), 500


def _format_context(ctx: dict) -> str:
    """Convert the summary dict from the dashboard into a readable string."""
    if not ctx:
        return ""
    lines = []
    if ctx.get("motor_updrs"):
        lines.append(f"- Motor UPDRS: {ctx['motor_updrs']:.1f} / 56")
    if ctx.get("total_updrs"):
        lines.append(f"- Total UPDRS: {ctx['total_updrs']:.1f} / 108")
    if ctx.get("risk_label"):
        lines.append(f"- Risk Classification: {ctx['risk_label']} progression")
    if ctx.get("forecast_3m"):
        lines.append(f"- Forecast (3 months): {ctx['forecast_3m']:.1f}")
    if ctx.get("forecast_6m"):
        lines.append(f"- Forecast (6 months): {ctx['forecast_6m']:.1f}")
    if ctx.get("forecast_12m"):
        lines.append(f"- Forecast (12 months): {ctx['forecast_12m']:.1f}")
    patient = ctx.get("patient", {})
    if patient:
        lines.append(f"- Patient Age: {patient.get('age', '?')}")
        lines.append(f"- Sex: {patient.get('sex', '?')}")
        lines.append(f"- Disease Duration: {patient.get('disease_duration_years', '?')} years")
        lines.append(f"- On Medication: {patient.get('on_medication', '?')}")
    return "\n".join(lines)
