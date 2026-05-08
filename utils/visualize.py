"""
utils/visualize.py
───────────────────
Generates Plotly chart JSON for the dashboard.
All functions return serialisable dicts for JSON API responses.
"""

import numpy as np
import json


def updrs_gauge(motor_updrs: float, total_updrs: float) -> dict:
    """Gauge chart for current UPDRS scores."""
    return {
        "type": "gauge_pair",
        "motor": {
            "value": round(motor_updrs, 1),
            "max": 56,
            "label": "Motor UPDRS",
            "color": _updrs_color(motor_updrs, 56)
        },
        "total": {
            "value": round(total_updrs, 1),
            "max": 108,
            "label": "Total UPDRS",
            "color": _updrs_color(total_updrs, 108)
        }
    }


def progression_timeline(progression: dict) -> dict:
    """Line chart with confidence bands for UPDRS trajectory."""
    t      = progression["timeline"]
    updrs  = progression["updrs_timeline"]
    conf   = [0,
              progression.get("conf_3m",  2),
              progression.get("conf_6m",  3),
              progression.get("conf_12m", 5)]
    return {
        "type":   "line_forecast",
        "x":      t,
        "y":      updrs,
        "conf":   conf,
        "risk":   progression["risk_label"],
        "color":  progression["risk_color"],
        "x_label": "Months from now",
        "y_label": "UPDRS Score",
        "title":   "Predicted Disease Progression"
    }


def modality_contribution_chart(contributions: dict) -> dict:
    """Donut / pie chart for voice vs gait vs handwriting contribution."""
    labels = ["Voice", "Gait", "Handwriting"]
    values = [
        contributions.get("voice", 33),
        contributions.get("gait",  33),
        contributions.get("handwriting", 34)
    ]
    colors = ["#3498db", "#2ecc71", "#e67e22"]
    return {
        "type":   "donut",
        "labels": labels,
        "values": values,
        "colors": colors,
        "title":  "Biomarker Contribution to UPDRS"
    }


def voice_feature_bar(feature_importance: dict, top_n: int = 10) -> dict:
    """Horizontal bar chart: top N voice features by SHAP/gradient importance."""
    items  = list(feature_importance.items())[:top_n]
    feats  = [i[0] for i in items]
    values = [i[1] for i in items]
    return {
        "type":   "hbar",
        "labels": feats,
        "values": values,
        "color":  "#3498db",
        "title":  "Top Voice Features (Importance)"
    }


def gait_feature_bar(feature_importance: dict) -> dict:
    items  = list(feature_importance.items())
    return {
        "type":   "hbar",
        "labels": [i[0] for i in items],
        "values": [i[1] for i in items],
        "color":  "#2ecc71",
        "title":  "Gait Feature Importance"
    }


def handwriting_feature_bar(feature_importance: dict) -> dict:
    items  = list(feature_importance.items())
    return {
        "type":   "hbar",
        "labels": [i[0] for i in items],
        "values": [i[1] for i in items],
        "color":  "#e67e22",
        "title":  "Handwriting Feature Importance"
    }


def risk_badge(risk_label: str, risk_color: str, risk_probs: list) -> dict:
    return {
        "type":        "risk_badge",
        "label":       risk_label,
        "color":       risk_color,
        "probs":       risk_probs,
        "risk_labels": ["Slow", "Moderate", "Fast"],
    }


def _updrs_color(val, max_val):
    pct = val / max_val
    if pct < 0.33:
        return "#27ae60"
    elif pct < 0.66:
        return "#f39c12"
    else:
        return "#e74c3c"


def build_dashboard_payload(
    updrs_result, progression, contributions,
    voice_importance, gait_importance, hw_importance,
    report_text
) -> dict:
    """Assemble the full dashboard JSON payload."""
    return {
        "charts": {
            "updrs_gauge":      updrs_gauge(updrs_result["motor_updrs"], updrs_result["total_updrs"]),
            "progression":      progression_timeline(progression),
            "contributions":    modality_contribution_chart(contributions),
            "voice_features":   voice_feature_bar(voice_importance),
            "gait_features":    gait_feature_bar(gait_importance),
            "hw_features":      handwriting_feature_bar(hw_importance),
            "risk_badge":       risk_badge(
                                    progression["risk_label"],
                                    progression["risk_color"],
                                    updrs_result.get("risk_probs", [0.33, 0.33, 0.34])
                                ),
        },
        "summary": {
            "motor_updrs":  round(updrs_result["motor_updrs"], 1),
            "total_updrs":  round(updrs_result["total_updrs"], 1),
            "risk_label":   progression["risk_label"],
            "risk_color":   progression["risk_color"],
            "forecast_3m":  progression["months_3"],
            "forecast_6m":  progression["months_6"],
            "forecast_12m": progression["months_12"],
        },
        "report": report_text,
    }
