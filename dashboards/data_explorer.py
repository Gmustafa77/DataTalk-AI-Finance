"""Data Explorer page (loan portfolio): column picker, quick filters, 200-row preview and CSV export."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from components.ui import page_title, section
from core import auth

PREVIEW_ROWS = 200


def render_data_explorer(current_df: pd.DataFrame) -> None:
    page_title("🗄️", "Loan Portfolio Explorer",
               f"{len(current_df):,} rows · {len(current_df.columns)} columns · filter, preview and export CSV")
    if current_df.empty:
        st.info("No rows are available in the current dashboard population.")
        return

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Rows", f"{len(current_df):,}", border=True)
    c2.metric("Columns", f"{len(current_df.columns)}", border=True)
    c3.metric("Cities", f"{current_df['City'].nunique()}", border=True)
    c4.metric("Loan Types", f"{current_df['Loan_Type'].nunique()}", border=True)
    dates = current_df["Application_Date"].dropna()
    c5.metric("Date Range", f"{dates.min():%b %Y} → {dates.max():%b %Y}" if not dates.empty else "—", border=True)

    # Locked by default: the CSV is only built and offered once the download PIN has been entered.
    with st.expander("📥 Export configuration", expanded=not auth.can_export()):
        st.caption("Select the columns to include in the download.")
        all_cols = current_df.columns.tolist()
        selected = st.multiselect("Columns", options=all_cols, default=all_cols, label_visibility="collapsed")
        if not auth.can_export():
            auth.export_blocked_notice(key="data_explorer")  # shows the PIN form here
        elif selected:
            st.download_button("📥 Download CSV", data=current_df[selected].to_csv(index=False).encode("utf-8"),
                               file_name="Spark_Loan_Portfolio_Analytics.csv", mime="text/csv",
                               width="stretch", type="primary",
                               on_click=lambda: auth.audit("export", target="data_explorer",
                                                           rows=len(current_df), columns=len(selected)))
        else:
            st.warning("Select at least one column.")

    section("🔍 Quick row filters")
    f1, f2, f3, f4 = st.columns(4)
    filters = {
        "Loan_Type": f1.multiselect("Loan Type", sorted(current_df["Loan_Type"].dropna().unique()), key="de_dom"),
        "City": f2.multiselect("City", sorted(current_df["City"].dropna().unique()), key="de_rgn"),
        "Loan_Status": f3.multiselect(
            "Loan Status", sorted(current_df["Loan_Status"].dropna().unique()), key="de_ms"),
        "Repayment_Status": f4.multiselect("Repayment Status", sorted(current_df["Repayment_Status"].dropna().unique()),
                                           key="de_app"),
    }
    view = current_df
    for column, values in filters.items():
        if values:
            view = view[view[column].isin(values)]

    st.caption(f"Showing {min(len(view), PREVIEW_ROWS):,} of {len(view):,} matching rows · use the export above "
               "for the full dataset.")
    st.dataframe(
        view.head(PREVIEW_ROWS), width="stretch", height=640, hide_index=True,
        column_config={
            "Days_Past_Due": st.column_config.NumberColumn("Days Past Due", format="%d d"),
            "Application_Date": st.column_config.DateColumn("Application Date"),
            "PortfolioRiskScore": st.column_config.ProgressColumn("Risk Score", format="%.3f", min_value=0, max_value=1),
            "IsNPA": st.column_config.CheckboxColumn("NPA"),
            "IsPAR30": st.column_config.CheckboxColumn("30+ DPD"),
            "IsBooked": st.column_config.CheckboxColumn("Booked"),
        },
    )