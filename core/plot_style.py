"""Shared Plotly styling that works in both light and dark themes.

Figures are rendered with ``st.plotly_chart(..., theme="streamlit")`` (the default),
so Streamlit supplies text, grid and hover colours for the active theme. Styling
here therefore sets only layout, transparency and the categorical palette — never
fixed text colours.
"""

from __future__ import annotations

import plotly.graph_objects as go

FONT_FAMILY = "Inter, 'Segoe UI', system-ui, -apple-system, sans-serif"
PALETTE = ["#2563eb", "#10b981", "#f59e0b", "#8b5cf6", "#ef4444", "#06b6d4", "#ec4899", "#84cc16", "#f97316"]
GRID = "rgba(128,128,128,0.18)"
DEFAULT_MARGIN = dict(l=16, r=16, t=56, b=24)

# Loan type → colour (stable across every chart)
LOAN_TYPE_COLORS = {
    "Personal Loan": "#3b82f6", "Home Loan": "#10b981", "Auto Loan": "#f59e0b",
    "Business Loan": "#8b5cf6", "Education Loan": "#06b6d4",
}
LOAN_STATUS_COLORS = {"Disbursed": "#3b82f6", "Closed": "#10b981", "Approved - Pending Disbursal": "#f59e0b",
                      "Rejected": "#ef4444", "Withdrawn": "#94a3b8"}
REPAYMENT_COLORS = {"On Time": "#10b981", "1-30 Days Past Due": "#f59e0b", "31-90 Days Past Due": "#f97316",
                    "90+ Days Past Due": "#dc2626", "Not Applicable": "#94a3b8"}
DPD_BUCKET_COLORS = {"Current": "#10b981", "1-30 DPD": "#84cc16", "31-60 DPD": "#f59e0b", "61-90 DPD": "#f97316",
                     "90+ DPD": "#dc2626", "Not Booked": "#94a3b8"}
RISK_BAND_COLORS = {"Very Low": "#10b981", "Low": "#3b82f6", "Medium": "#f59e0b", "High": "#ef4444",
                    "Very High": "#991b1b", "Critical": "#991b1b"}
# Backward-compatible names used by older modules.
UNIT_COLORS = LOAN_TYPE_COLORS
STATUS_COLORS = LOAN_STATUS_COLORS
DETERMINATION_COLORS = {"Approved": "#10b981", "Rejected": "#ef4444", "Withdrawn": "#94a3b8",
                        **LOAN_STATUS_COLORS}
SEVERITY_COLORS = {"Critical": "#dc2626", "High": "#ea580c", "Medium": "#eab308", "Low": "#16a34a"}
SEQUENTIAL_BLUE = ["#93c5fd", "#3b82f6", "#1e3a8a"]


def style_figure(fig: go.Figure, height: int = 440, margin: dict | None = None) -> go.Figure:
    """Apply the shared, theme-neutral layout to a figure and return it."""
    fig.update_layout(
        height=height, margin=margin or DEFAULT_MARGIN,
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family=FONT_FAMILY, size=13), colorway=PALETTE,
        title=dict(x=0.01, xanchor="left", font=dict(size=15)),
    )
    fig.update_xaxes(showgrid=False, zeroline=False, automargin=True)
    fig.update_yaxes(showgrid=True, gridcolor=GRID, zeroline=False, automargin=True)
    return fig


PLOTLY_CONFIG = {"displaylogo": False, "responsive": True,
                 "toImageButtonOptions": {"format": "png", "scale": 2}}
