"""Deep Dive Analytics page — loan portfolio (deterministic — no LLM calls).

All KPIs, charts, tables and exports derive from one filtered dataframe.
Rates use their documented denominators: approval / rejection rate over decided
applications (approved + rejected), delinquency (30+ DPD) and NPA rates over booked
loans (Disbursed + Closed).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from core import auth
from core.data import DPD_BUCKET_ORDER, fmt_inr
from core.plot_style import (
    DPD_BUCKET_COLORS,
    LOAN_STATUS_COLORS,
    PALETTE,
    PLOTLY_CONFIG,
    REPAYMENT_COLORS,
    RISK_BAND_COLORS,
    style_figure,
)
from core.settings import DELINQUENCY_DPD, NPA_DPD

TOP_N = 12
H = 420
COLORS = PALETTE
STATUS_COLORS = LOAN_STATUS_COLORS
RISK_COLORS = RISK_BAND_COLORS
RISK_BAND_ORDER = ["Very Low", "Low", "Medium", "High", "Very High"]

DIMENSION_CONFIG = {
    "Loan_Type": "Loan Type",
    "City": "City",
    "Application_Channel": "Application Channel",
    "Employment_Type": "Employment Type",
    "Risk_Band": "Risk Band",
    "Loan_Status": "Loan Status",
    "Repayment_Status": "Repayment Status",
    "CreditScoreBand": "Credit Score Band",
    "IncomeBand": "Income Band",
    "AgeBand": "Age Band",
    "LoanSizeBand": "Loan Size Band",
    "DPDBucket": "DPD Bucket",
}
FILTERS = {
    "dd_city": ("City", "City"),
    "dd_ltype": ("Loan_Type", "Loan Type"),
    "dd_channel": ("Application_Channel", "Channel"),
    "dd_employment": ("Employment_Type", "Employment Type"),
    "dd_riskband": ("Risk_Band", "Risk Band"),
    "dd_status": ("Loan_Status", "Loan Status"),
    "dd_repay": ("Repayment_Status", "Repayment Status"),
    "dd_score": ("CreditScoreBand", "Credit Score Band"),
    "dd_income": ("IncomeBand", "Income Band"),
    "dd_size": ("LoanSizeBand", "Loan Size Band"),
}
REQUIRED = {"Loan_ID", "Application_Date", "Loan_Status", "IsApproved", "IsDecided", "IsRejected", "IsBooked",
            "IsPAR30", "IsNPA", "PortfolioRiskScore"}
PLOTLY_CFG = PLOTLY_CONFIG

@dataclass(frozen=True)
class KPIs:
    total: int
    approval: float
    disbursed: float
    outstanding: float
    par30: float
    npa: float
    interest: float
    risk: float


def _label(c): return DIMENSION_CONFIG.get(c, str(c).replace("_", " "))
def _rate(n, d): return round(n / d * 100, 1) if d else 0.0

def _fig(fig, height=H):
    return style_figure(fig, height, dict(l=20, r=20, t=65, b=55))


def _prepare(base_df):
    if base_df is None or base_df.empty: return pd.DataFrame()
    d = base_df.copy()
    missing = sorted(REQUIRED - set(d.columns))
    if missing: raise ValueError("Deep Dive missing required columns: " + ", ".join(missing))
    d["Application_Date"] = pd.to_datetime(d["Application_Date"], errors="coerce")
    if "ApplicationMonth" not in d: d["ApplicationMonth"] = d["Application_Date"].dt.to_period("M").astype(str)
    if "ApplicationYear" not in d: d["ApplicationYear"] = d["Application_Date"].dt.year
    if "Quarter" not in d: d["Quarter"] = d["Application_Date"].dt.to_period("Q").astype(str)
    for c in ["IsApproved","IsDecided","IsRejected","IsBooked","IsPAR30","IsNPA"]: d[c] = d[c].fillna(False).astype(bool)
    for c in ["Approved_Loan_Amount_INR","Outstanding_Balance_INR","Days_Past_Due","Credit_Score","Interest_Rate_Pct"]:
        if c in d: d[c] = pd.to_numeric(d[c], errors="coerce")
    d["PortfolioRiskScore"] = pd.to_numeric(d["PortfolioRiskScore"], errors="coerce")
    d["_DisbursedINR"] = np.where(d["IsBooked"], d.get("Approved_Loan_Amount_INR", 0), 0.0)
    d["_OutstandingINR"] = np.where(d["IsBooked"], d.get("Outstanding_Balance_INR", 0), 0.0)
    return d


def _init_state():
    defaults = {"dd_dimension":"Loan_Type", "dd_dimension2":"City", "dd_compare":False, "dd_drill_dim":None, "dd_drill_value":None}
    defaults.update({k:[] for k in FILTERS})
    for k,v in defaults.items():
        if k not in st.session_state: st.session_state[k] = v


def _selected(df, exclude=None):
    out = df
    for key,(col,_) in FILTERS.items():
        if key == exclude or col not in out: continue
        vals = st.session_state.get(key, [])
        if vals: out = out[out[col].isin(vals)]
    return out


def _options(df, key):
    col,_ = FILTERS[key]
    if col not in df: return []
    vals = _selected(df, exclude=key)[col].dropna().unique().tolist()
    cur = st.session_state.get(key, [])
    vals.extend(v for v in cur if v not in vals)
    return sorted(vals, key=str)


def _reset():
    for k in FILTERS: st.session_state[k] = []
    st.session_state["dd_drill_dim"] = None
    st.session_state["dd_drill_value"] = None


def _filters(df):
    valid = df["Application_Date"].dropna()
    lo, hi = valid.min().date(), valid.max().date()
    with st.container(border=True):
        h1,h2 = st.columns([6,1])
        h1.markdown("**Filters & Scope**")
        if h2.button("Reset", key="dd_reset", width="stretch"):
            _reset(); st.session_state.pop("dd_dates", None); st.rerun()
        for cols, keys in [(st.columns(5), list(FILTERS)[:5]), (st.columns(5), list(FILTERS)[5:])]:
            for ui,key in zip(cols,keys):
                col,label = FILTERS[key]
                with ui:
                    st.multiselect(label, _options(df,key) if col in df else [], key=key, disabled=col not in df)
        d1,d2 = st.columns([3,1])
        with d1: dates = st.date_input("Application Date", value=st.session_state.get("dd_dates", (lo,hi)), min_value=lo, max_value=hi, key="dd_dates")
        with d2: st.toggle("Compare periods", key="dd_compare")
    out = _selected(df)
    # Handle Streamlit date_input return types safely
    if isinstance(dates, (tuple, list)):
        if len(dates) == 2:
            a, b = dates[0], dates[1]
        elif len(dates) == 1:
            a = b = dates[0]
        else:
            a, b = lo, hi
    else:
        a = b = dates

    # Apply date filter
    out = out[
        out["Application_Date"].notna()
        & (out["Application_Date"].dt.date >= a)
        & (out["Application_Date"].dt.date <= b)
    ]
    return out.copy(), a, b


def _kpis(df):
    if df.empty: return KPIs(0,0,0,0,0,0,0,0)
    total=len(df); decided=int(df["IsDecided"].sum()); approved=int(df["IsApproved"].sum())
    booked=int(df["IsBooked"].sum())
    rate=df.loc[df["IsApproved"],"Interest_Rate_Pct"].mean() if "Interest_Rate_Pct" in df else np.nan
    risk=float(df["PortfolioRiskScore"].mean()) if df["PortfolioRiskScore"].notna().any() else 0
    return KPIs(total,_rate(approved,decided),float(df["_DisbursedINR"].sum()),float(df["_OutstandingINR"].sum()),
                _rate(int(df["IsPAR30"].sum()),booked),round(int(df["IsNPA"].sum())/booked*100,2) if booked else 0.0,
                round(float(rate),2) if pd.notna(rate) else 0.0,round(risk,3))


def _periods(df):
    if not st.session_state.get("dd_compare") or df.empty: return df,None,""
    lo,hi=df["Application_Date"].min(),df["Application_Date"].max()
    if pd.isna(lo) or pd.isna(hi) or lo>=hi: return df,None,"Comparison unavailable."
    mid=lo+(hi-lo)/2
    return df[df["Application_Date"]>=mid].copy(), df[df["Application_Date"]<mid].copy(), f"Current: {mid.date()} to {hi.date()} | Prior: {lo.date()} to {mid.date()}"


def _delta(cur, prev, lower=False, pp=False, money=False):
    if prev is None: return "Current selection", "neutral"
    d=cur-prev; good=d<=0 if lower else d>=0
    if money: return ("+" if d>=0 else "")+fmt_inr(d), ("good" if good else "bad")
    return (f"{d:+.1f} pts" if pp else f"{d:+,.1f}"), ("good" if good else "bad")


def _render_kpis(cur_df, prior_df):
    c=_kpis(cur_df); p=_kpis(prior_df) if prior_df is not None and not prior_df.empty else None
    cards=[
        ("Applications",f"{c.total:,}",c.total,p.total if p else None,False,False,False,"#3b82f6"),
        ("Approval Rate",f"{c.approval:.1f}%",c.approval,p.approval if p else None,False,True,False,"#10b981"),
        ("Disbursed",fmt_inr(c.disbursed),c.disbursed,p.disbursed if p else None,False,False,True,"#06b6d4"),
        ("Outstanding",fmt_inr(c.outstanding),c.outstanding,p.outstanding if p else None,False,False,True,"#8b5cf6"),
        (f"{DELINQUENCY_DPD}+ DPD Rate",f"{c.par30:.1f}%",c.par30,p.par30 if p else None,True,True,False,"#ef4444"),
        (f"NPA Rate (>{NPA_DPD} DPD)",f"{c.npa:.2f}%",c.npa,p.npa if p else None,True,True,False,"#dc2626"),
        ("Avg Interest",f"{c.interest:.2f}%",c.interest,p.interest if p else None,False,True,False,"#f59e0b"),
        ("Avg Risk",f"{c.risk:.3f}",c.risk,p.risk if p else None,True,False,False,"#f59e0b")]
    for ui,(label,val,raw,prev,lower,pp,money,color) in zip(st.columns(8),cards):
        dt,cls=_delta(raw,prev,lower,pp,money)
        ui.markdown(f'<div class="dd-kpi" style="--a:{color}"><div class="dd-kl">{label}</div><div class="dd-kv">{val}</div><div class="dd-kd {cls}">{dt}</div></div>',unsafe_allow_html=True)


def _score(df, dim):
    g=df.groupby(dim,dropna=False).agg(Applications=("Loan_ID","count"),Decided=("IsDecided","sum"),Approved=("IsApproved","sum"),Rejected=("IsRejected","sum"),Booked=("IsBooked","sum"),PAR30=("IsPAR30","sum"),NPA=("IsNPA","sum"),Disbursed=("_DisbursedINR","sum"),Outstanding=("_OutstandingINR","sum"),AvgRisk=("PortfolioRiskScore","mean"),AvgCredit=("Credit_Score","mean")).reset_index()
    for c in ["Decided","Approved","Rejected","Booked","PAR30","NPA"]: g[c]=g[c].astype(int)
    g["Approval %"]=np.where(g["Decided"]>0,g["Approved"]/g["Decided"]*100,np.nan)
    g["Rejection %"]=np.where(g["Decided"]>0,g["Rejected"]/g["Decided"]*100,np.nan)
    g["30+ DPD %"]=np.where(g["Booked"]>0,g["PAR30"]/g["Booked"]*100,np.nan)
    g["NPA %"]=np.where(g["Booked"]>0,g["NPA"]/g["Booked"]*100,np.nan)
    for c in ["Approval %","Rejection %","30+ DPD %","NPA %"]: g[c]=g[c].round(1)
    g["AvgRisk"]=g["AvgRisk"].round(3); g["AvgCredit"]=g["AvgCredit"].round(0)
    return g.sort_values("Applications",ascending=False)


def _performance(df,dim):
    st.markdown(f'<div class="dd-sec">{_label(dim)} Performance</div>',unsafe_allow_html=True)
    s=_score(df,dim)
    l,r=st.columns([1.35,1])
    with l:
        v=s.head(TOP_N).sort_values("Applications")
        fig=px.bar(v,x="Applications",y=dim,orientation="h",color="Applications",text="Applications",color_continuous_scale=["#93c5fd","#3b82f6","#1e3a8a"],title=f"Application Volume by {_label(dim)}",custom_data=["Approved","Booked","PAR30","Approval %"])
        fig.update_traces(hovertemplate="<b>%{y}</b><br>Applications: %{x:,}<br>Approved: %{customdata[0]:,}<br>Booked: %{customdata[1]:,}<br>30+ DPD: %{customdata[2]:,}<br>Approval rate: %{customdata[3]:.1f}%<extra></extra>")
        fig.update_layout(coloraxis_showscale=False)
        ev=st.plotly_chart(_fig(fig),width="stretch",config=PLOTLY_CFG,key="dd_vol",on_select="rerun",selection_mode="points")
        if ev and ev.get("selection",{}).get("points"):
            clicked=ev["selection"]["points"][0].get("y")
            if clicked: st.session_state["dd_drill_dim"]=dim; st.session_state["dd_drill_value"]=clicked; st.rerun()
    with r:
        v=s.head(TOP_N).sort_values("AvgRisk")
        fig=px.bar(v,x="AvgRisk",y=dim,orientation="h",color="AvgRisk",text="AvgRisk",color_continuous_scale=["#10b981","#f59e0b","#ef4444"],title="Average Portfolio Risk Score")
        fig.update_layout(coloraxis_showscale=False)
        st.plotly_chart(_fig(fig),width="stretch",config=PLOTLY_CFG)
    display=s.rename(columns={dim:_label(dim),"AvgRisk":"Avg Risk","AvgCredit":"Avg Credit Score","Disbursed":"Disbursed (₹)","Outstanding":"Outstanding (₹)"})
    st.dataframe(display[[_label(dim),"Applications","Approved","Rejected","Booked","Approval %","Rejection %","30+ DPD %","NPA %","Disbursed (₹)","Outstanding (₹)","Avg Credit Score","Avg Risk"]],width="stretch",hide_index=True,height=330,column_config={"Approval %":st.column_config.NumberColumn(format="%.1f%%"),"Rejection %":st.column_config.NumberColumn(format="%.1f%%"),"30+ DPD %":st.column_config.NumberColumn(format="%.1f%%"),"NPA %":st.column_config.NumberColumn(format="%.1f%%"),"Disbursed (₹)":st.column_config.NumberColumn(format="%.0f"),"Outstanding (₹)":st.column_config.NumberColumn(format="%.0f"),"Avg Credit Score":st.column_config.NumberColumn(format="%.0f"),"Avg Risk":st.column_config.ProgressColumn(format="%.3f",min_value=0,max_value=1)})


def _trends(df,dim):
    st.markdown('<div class="dd-sec">Temporal Trends</div>',unsafe_allow_html=True)
    l,r=st.columns(2)
    with l:
        top=df[dim].value_counts().head(6).index; src=df[df[dim].isin(top)]
        m=src.groupby(["ApplicationMonth",dim])["Loan_ID"].count().reset_index(name="Applications").sort_values("ApplicationMonth")
        fig=px.line(m,x="ApplicationMonth",y="Applications",color=dim,markers=True,color_discrete_sequence=COLORS,title=f"Monthly Applications | Top {_label(dim)}")
        fig.update_layout(hovermode="x unified",legend=dict(orientation="h",y=1.13)); st.plotly_chart(_fig(fig),width="stretch",config=PLOTLY_CFG)
    with r:
        m=df.groupby("ApplicationMonth").agg(Applications=("Loan_ID","count"),Decided=("IsDecided","sum"),Approved=("IsApproved","sum"),Booked=("IsBooked","sum"),PAR30=("IsPAR30","sum")).reset_index().sort_values("ApplicationMonth")
        m["Approval %"]=np.where(m["Decided"]>0,m["Approved"]/m["Decided"]*100,np.nan); m["30+ DPD %"]=np.where(m["Booked"]>0,m["PAR30"]/m["Booked"]*100,np.nan)
        fig=make_subplots(specs=[[{"secondary_y":True}]])
        fig.add_trace(go.Bar(x=m["ApplicationMonth"],y=m["Applications"],name="Applications",marker_color="#3b82f6",opacity=.5),secondary_y=False)
        fig.add_trace(go.Scatter(x=m["ApplicationMonth"],y=m["Approval %"],name="Approval %",mode="lines+markers",line=dict(color="#10b981",width=3)),secondary_y=True)
        fig.add_trace(go.Scatter(x=m["ApplicationMonth"],y=m["30+ DPD %"],name="30+ DPD %",mode="lines+markers",line=dict(color="#ef4444",dash="dot")),secondary_y=True)
        fig.update_yaxes(title_text="Applications",secondary_y=False); fig.update_yaxes(title_text="Rate",ticksuffix="%",secondary_y=True); fig.update_layout(title="Volume, Approval & 30+ DPD Rate",hovermode="x unified",legend=dict(orientation="h",y=1.13)); st.plotly_chart(_fig(fig),width="stretch",config=PLOTLY_CFG)


def _cross(df, p, s):
    st.markdown(
        f'<div class="dd-sec">'
        f'Cross-Dimensional Intelligence | '
        f'{_label(p)} × {_label(s)}'
        f'</div>',
        unsafe_allow_html=True,
    )

    l, r = st.columns([1.2, 1])

    # ============================================================
    # LEFT: PRIMARY × SECONDARY HEATMAP
    # ============================================================
    with l:

        # Safety check:
        # primary and secondary should normally be different,
        # but protect the dashboard anyway.
        if p == s:
            st.info(
                "Select a different 'Break Down By' dimension "
                "to display the cross-dimensional heatmap."
            )

        elif p not in df.columns or s not in df.columns:
            st.info(
                "The selected dimensions are not available "
                "for the current dataset."
            )

        else:
            top_p = (
                df[p]
                .dropna()
                .value_counts()
                .head(TOP_N)
                .index
            )

            top_s = (
                df[s]
                .dropna()
                .value_counts()
                .head(TOP_N)
                .index
            )

            w = df[
                df[p].isin(top_p)
                & df[s].isin(top_s)
            ].copy()

            if w.empty:

                st.info(
                    "No cross-dimensional records are available "
                    "for the current filters."
                )

            else:

                h = w.pivot_table(
                    index=p,
                    columns=s,
                    values="Loan_ID",
                    aggfunc="count",
                    fill_value=0,
                )

                if h.empty:

                    st.info(
                        "No cross-dimensional values are available."
                    )

                else:

                    fig = go.Figure(
                        go.Heatmap(
                            z=h.values,
                            x=h.columns.astype(str),
                            y=h.index.astype(str),
                            text=h.values,
                            texttemplate="%{text:.0f}",
                            colorscale=[
                                [0, "#dbeafe"],
                                [0.5, "#2563eb"],
                                [1, "#ef4444"],
                            ],
                            colorbar=dict(
                                title="Applications",
                                thickness=12,
                            ),
                            hovertemplate=(
                                f"{_label(p)}: %{{y}}<br>"
                                f"{_label(s)}: %{{x}}<br>"
                                "Applications: %{z:,}"
                                "<extra></extra>"
                            ),
                        )
                    )

                    fig.update_layout(
                        title="Application Concentration Heatmap"
                    )

                    st.plotly_chart(
                        _fig(fig),
                        width="stretch",
                        config=PLOTLY_CFG,
                    )

    # ============================================================
    # RIGHT: STATUS MIX
    # ============================================================
    with r:

        preferred_status = "Loan_Status"

        if preferred_status in df.columns:
            status = preferred_status
        elif "LoanStatusLabel" in df.columns:
            status = "LoanStatusLabel"
        else:
            status = None

        # --------------------------------------------------------
        # CRITICAL FIX:
        # Do NOT group by the same column twice.
        # --------------------------------------------------------
        if status is None:

            st.info(
                "No supported status field is available "
                "for Status Mix."
            )

        elif p == status:

            # The primary dimension itself is already status.
            # Instead of doing:
            #
            # groupby([p, status])
            #
            # aggregate status directly.
            status_mix = (
                df.groupby(
                    p,
                    dropna=False,
                )["Loan_ID"]
                .count()
                .reset_index(name="Applications")
                .sort_values(
                    "Applications",
                    ascending=False,
                )
            )

            if status_mix.empty:

                st.info(
                    "No status records are available "
                    "for the current selection."
                )

            else:

                status_mix = status_mix.head(TOP_N)

                fig = px.bar(
                    status_mix,
                    x=p,
                    y="Applications",
                    color=p,
                    text="Applications",
                    color_discrete_map=STATUS_COLORS,
                    color_discrete_sequence=COLORS,
                    title="Application Volume by Loan Status",
                )

                fig.update_traces(
                    textposition="outside",
                    hovertemplate=(
                        "<b>%{x}</b><br>"
                        "Applications: %{y:,}"
                        "<extra></extra>"
                    ),
                )

                fig.update_layout(
                    showlegend=False,
                    xaxis_tickangle=-20,
                )

                st.plotly_chart(
                    _fig(fig),
                    width="stretch",
                    config=PLOTLY_CFG,
                )

        # --------------------------------------------------------
        # Normal case:
        #
        # Primary dimension != status dimension
        # --------------------------------------------------------
        else:

            if p not in df.columns:

                st.info(
                    "The selected primary dimension is "
                    "not available."
                )

            else:

                top = (
                    df[p]
                    .dropna()
                    .value_counts()
                    .head(10)
                    .index
                )

                status_source = df[
                    df[p].isin(top)
                ].copy()

                if status_source.empty:

                    st.info(
                        "No status records are available "
                        "for the current filters."
                    )

                else:

                    m = (
                        status_source
                        .groupby(
                            [p, status],
                            dropna=False,
                        )["Loan_ID"]
                        .count()
                        .rename("Applications")
                        .reset_index()
                    )

                    if m.empty:

                        st.info(
                            "No status breakdown is available "
                            "for the current selection."
                        )

                    else:

                        fig = px.bar(
                            m,
                            x=p,
                            y="Applications",
                            color=status,
                            barmode="stack",
                            color_discrete_map=STATUS_COLORS,
                            color_discrete_sequence=COLORS,
                            title=(
                                f"Loan Status Mix by "
                                f"{_label(p)}"
                            ),
                            custom_data=[
                                status,
                            ],
                        )

                        fig.update_traces(
                            hovertemplate=(
                                f"<b>{_label(p)}: "
                                "%{x}</b><br>"
                                "Status: %{customdata[0]}<br>"
                                "Applications: %{y:,}"
                                "<extra></extra>"
                            )
                        )

                        fig.update_layout(
                            legend=dict(
                                orientation="h",
                                y=1.13,
                            ),
                            xaxis_tickangle=-20,
                        )

                        st.plotly_chart(
                            _fig(fig),
                            width="stretch",
                            config=PLOTLY_CFG,
                        )

def _risk(df,dim):
    st.markdown('<div class="dd-sec">Credit Risk & Repayment Intelligence</div>',unsafe_allow_html=True)
    c1,c2,c3=st.columns(3)
    with c1:
        g=df.groupby("Risk_Band")["Loan_ID"].count().reindex(RISK_BAND_ORDER).dropna().reset_index(name="Applications")
        fig=px.bar(g,x="Risk_Band",y="Applications",color="Risk_Band",text="Applications",color_discrete_map=RISK_COLORS,title="Risk Band Distribution",category_orders={"Risk_Band":RISK_BAND_ORDER},labels={"Risk_Band":"Risk Band"}); fig.update_layout(showlegend=False); st.plotly_chart(_fig(fig),width="stretch",config=PLOTLY_CFG)
    with c2:
        x=df[df["IsBooked"]].groupby("Repayment_Status")["Loan_ID"].count().reset_index(name="Loans")
        if not x.empty:
            fig=px.pie(x,names="Repayment_Status",values="Loans",hole=.55,color="Repayment_Status",color_discrete_map=REPAYMENT_COLORS,title="Repayment Status (Booked Loans)"); fig.update_traces(textinfo="percent+label"); st.plotly_chart(_fig(fig),width="stretch",config=PLOTLY_CFG)
        else: st.info("No booked loans in the current selection.")
    with c3:
        x=df[df["IsBooked"]].copy()
        if not x.empty and "DPDBucket" in x:
            g=x.groupby("DPDBucket")["Loan_ID"].count().reindex([b for b in DPD_BUCKET_ORDER if b!="Not Booked"]).fillna(0).reset_index(name="Loans")
            fig=px.bar(g,x="DPDBucket",y="Loans",color="DPDBucket",text="Loans",color_discrete_map=DPD_BUCKET_COLORS,title="Days-Past-Due Buckets (Booked Loans)",labels={"DPDBucket":"DPD Bucket"}); fig.update_layout(showlegend=False); st.plotly_chart(_fig(fig),width="stretch",config=PLOTLY_CFG)
    s=_score(df,dim); l,r=st.columns(2)
    with l:
        v=s[s["Booked"]>=5].nlargest(10,"30+ DPD %").sort_values("30+ DPD %"); fig=px.bar(v,x="30+ DPD %",y=dim,orientation="h",color="30+ DPD %",text="30+ DPD %",color_continuous_scale=["#f59e0b","#ef4444"],title=f"Highest 30+ DPD Rate | {_label(dim)}"); fig.update_traces(texttemplate="%{x:.1f}%"); fig.update_layout(coloraxis_showscale=False); st.plotly_chart(_fig(fig),width="stretch",config=PLOTLY_CFG)
    with r:
        v=s[s["Decided"]>=5].nlargest(10,"Rejection %").sort_values("Rejection %"); fig=px.bar(v,x="Rejection %",y=dim,orientation="h",color="Rejection %",text="Rejection %",color_continuous_scale=["#8b5cf6","#ef4444"],title=f"Highest Rejection Rate | {_label(dim)}"); fig.update_traces(texttemplate="%{x:.1f}%"); fig.update_layout(coloraxis_showscale=False); st.plotly_chart(_fig(fig),width="stretch",config=PLOTLY_CFG)


def _leaderboard(df,dim):
    st.markdown(f'<div class="dd-sec">Performance Leaderboard | {_label(dim)}</div>',unsafe_allow_html=True)
    s=_score(df,dim); s=s[s["Applications"]>=5]
    if s.empty: st.info("No categories meet the 5-application minimum for rate leaderboards."); return
    for ui,title,col,fields in zip(st.columns(3),["Highest Approval Rate","Highest 30+ DPD Rate","Highest Rejection Rate"],["Approval %","30+ DPD %","Rejection %"],[[dim,"Decided","Approval %"],[dim,"Booked","PAR30","30+ DPD %"],[dim,"Decided","Rejected","Rejection %"]]):
        with ui:
            st.markdown(f"##### {title}"); st.dataframe(s.dropna(subset=[col]).nlargest(5,col)[fields],hide_index=True,width="stretch",column_config={col:st.column_config.NumberColumn(format="%.1f%%")})


def _detail(df):
    st.markdown('<div class="dd-sec">Loan Detail & Export</div>',unsafe_allow_html=True)
    q=st.text_input("Search current view",placeholder="Loan ID, customer ID, city or loan type",key="dd_search")
    d=df.copy()
    if q.strip():
        search=[c for c in ["Loan_ID","Customer_ID","City","Loan_Type"] if c in d]
        mask=pd.Series(False,index=d.index)
        for c in search: mask |= d[c].astype(str).str.contains(q.strip(),case=False,na=False,regex=False)
        d=d[mask]
    cols=[c for c in ["Loan_ID","Customer_ID","Application_Date","Loan_Status","Loan_Type","City","Application_Channel","Employment_Type","Credit_Score","Requested_Loan_Amount_INR","Approved_Loan_Amount_INR","Interest_Rate_Pct","Outstanding_Balance_INR","Days_Past_Due","Repayment_Status","Risk_Band","PortfolioRiskScore"] if c in d]
    st.caption(f"{len(d):,} rows in current detail view")
    st.dataframe(d[cols].head(500),width="stretch",hide_index=True,height=420,column_config={"PortfolioRiskScore":st.column_config.ProgressColumn("Risk",format="%.3f",min_value=0,max_value=1),"Days_Past_Due":st.column_config.NumberColumn("DPD",format="%d"),"Application_Date":st.column_config.DateColumn("Application Date")})
    if len(d)>500: st.caption(f"Preview is limited to 500 rows; export contains all {len(d):,} matching rows.")
    export=d.drop(columns=[c for c in ("_DisbursedINR","_OutstandingINR") if c in d])
    if auth.can_export():
        st.download_button("Download Current View (CSV)",data=export.to_csv(index=False).encode("utf-8-sig"),file_name="Loan_Deep_Dive_Current_View.csv",mime="text/csv",type="primary",on_click=lambda: auth.audit("export",target="deep_dive",rows=len(export)))
    else:
        auth.export_blocked_notice()


def _css():
    st.markdown('''<style>
.dd-hero{background:linear-gradient(135deg,rgba(37,99,235,.09),rgba(124,58,237,.05));border:1px solid var(--dt-border);
  border-radius:14px;padding:16px 20px;margin:6px 0 14px}
.dd-title{font-size:1.3rem;font-weight:800}.dd-sub{font-size:.82rem;opacity:.72;margin-top:4px}
.dd-sec{font-size:.7rem;letter-spacing:.11em;text-transform:uppercase;color:var(--dt-accent);font-weight:800;
  border-left:3px solid var(--dt-accent);padding-left:9px;margin:20px 0 10px}
.dd-kpi{background:var(--dt-surface);border:1px solid var(--dt-border);border-top:3px solid var(--a);border-radius:12px;
  padding:12px 10px;min-height:105px}
.dd-kl{font-size:.64rem;opacity:.72;text-transform:uppercase;font-weight:700}
.dd-kv{font-size:1.3rem;font-weight:800;margin-top:5px}
.dd-kd{font-size:.66rem;margin-top:6px;font-weight:700}.dd-kd.good{color:#16a34a}.dd-kd.bad{color:#dc2626}
.dd-kd.neutral{opacity:.6}
</style>''', unsafe_allow_html=True)


def render_deep_dive_tab(base_df: pd.DataFrame):
    _css(); _init_state()
    try: source=_prepare(base_df)
    except ValueError as e: st.error(str(e)); return
    if source.empty or source["Application_Date"].dropna().empty: st.warning("No data is available for Deep Dive Analytics."); return
    dims=[d for d in DIMENSION_CONFIG if d in source and source[d].notna().any()]
    if not dims: st.warning("No supported analytical dimensions are available."); return
    if st.session_state["dd_dimension"] not in dims: st.session_state["dd_dimension"]=dims[0]
    sec=[d for d in dims if d!=st.session_state["dd_dimension"]] or [dims[0]]
    if st.session_state["dd_dimension2"] not in sec: st.session_state["dd_dimension2"]=sec[0]
    a,b=st.columns(2)
    with a: st.selectbox("Analyze By",dims,format_func=_label,key="dd_dimension")
    sec=[d for d in dims if d!=st.session_state["dd_dimension"]] or [dims[0]]
    with b: st.selectbox("Break Down By",sec,format_func=_label,key="dd_dimension2")
    filtered,d0,d1=_filters(source)
    drill_dim=st.session_state.get("dd_drill_dim"); drill=st.session_state.get("dd_drill_value")
    if drill is not None and drill_dim in filtered:
        x,y=st.columns([5,1]); x.info(f"Cross-filter: {_label(drill_dim)} = {drill}")
        if y.button("Clear selection",key="dd_clear_drill",width="stretch"): st.session_state["dd_drill_dim"]=None; st.session_state["dd_drill_value"]=None; st.rerun()
        filtered=filtered[filtered[drill_dim]==drill]
    share=_rate(len(filtered),len(source))
    st.markdown(f'<div class="dd-hero"><div class="dd-title">Deep Dive Analytics</div><div class="dd-sub">Interactive loan-portfolio intelligence | {len(filtered):,} of {len(source):,} applications ({share:.1f}%) | {d0} to {d1}</div></div>',unsafe_allow_html=True)
    if filtered.empty: st.warning("No records match the current filters."); return
    current,prior,caption=_periods(filtered)
    if current.empty: st.warning("Current comparison period contains no records."); return
    if caption: st.caption(caption)
    p=st.session_state["dd_dimension"]; s=st.session_state["dd_dimension2"]
    _render_kpis(current,prior); _performance(current,p); _trends(current,p); _cross(current,p,s); _risk(current,p); _leaderboard(current,p); _detail(current)
