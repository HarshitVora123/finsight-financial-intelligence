"""Transaction CSV upload and descriptive insights view."""

from __future__ import annotations

import hashlib
import io
import json

import pandas as pd
import streamlit as st

from app.common import upload_csv_for_analysis
from finsight.data.transaction_upload import suggest_column


def _headers(content: bytes) -> list[str]:
    try:
        frame = pd.read_csv(io.BytesIO(content), nrows=0, encoding="utf-8-sig", sep=None, engine="python")
    except UnicodeDecodeError:
        frame = pd.read_csv(io.BytesIO(content), nrows=0, encoding="cp1252", sep=None, engine="python")
    return [str(column).strip() for column in frame.columns]


def _column_select(label: str, columns: list[str], purpose: str, *, required: bool = False) -> str:
    suggestion = suggest_column(columns, purpose)
    options = columns if required else ["(not provided)", *columns]
    index = options.index(suggestion) if suggestion in options else 0
    selection = st.selectbox(label, options, index=index, key=f"upload_{purpose}")
    return str(selection) if required or selection != "(not provided)" else ""


def _render_report(report: dict) -> None:
    overview = report["overview"]
    st.subheader("What the uploaded transactions show")
    st.caption(f"{overview['rows_analyzed']:,} rows with usable amounts · dates {overview['date_start']} to {overview['date_end']} · values remain in the file's currency units")
    inflow, outflow, net, customers = st.columns(4)
    inflow.metric("Measured inflows", "Not classified" if overview["total_inflow"] is None else f"{overview['total_inflow']:,.2f}")
    outflow.metric("Measured outflows", "Not classified" if overview["total_outflow"] is None else f"{overview['total_outflow']:,.2f}")
    net.metric("Net cash flow", "Not classified" if overview["net_cashflow"] is None else f"{overview['net_cashflow']:,.2f}")
    customers.metric("Customers represented", "Not mapped" if overview["unique_customers"] is None else f"{overview['unique_customers']:,}")

    st.markdown("#### Observations")
    for observation in report["insights"]:
        st.write(f"• {observation}")

    monthly = pd.DataFrame(report["monthly_cashflow"])
    categories = pd.DataFrame(report["category_spending"])
    left, right = st.columns(2)
    with left:
        st.markdown("#### Monthly cash flow")
        if monthly.empty:
            st.info("Monthly flow is unavailable until transaction directions can be classified.")
        else:
            chart = monthly.set_index("month")[["inflow", "outflow", "net_cashflow"]]
            st.line_chart(chart)
    with right:
        st.markdown("#### Highest outflow categories")
        if categories.empty:
            st.info("Map a category column and classify outflows to see category totals.")
        else:
            st.bar_chart(categories.set_index("category")["amount"])

    with st.expander("Data quality and column mapping"):
        st.write("Mapped columns:")
        st.json(report["columns_used"])
        st.write("Quality checks:")
        quality = {key: value for key, value in report["data_quality"].items() if key != "missing_by_column"}
        st.json(quality)
        missing = report["data_quality"]["missing_by_column"]
        if missing:
            st.dataframe(pd.DataFrame([{"column": col, "missing_rows": count}
                                       for col, count in missing.items()]), hide_index=True, use_container_width=True)

    with st.expander("Scope and limitations"):
        for limitation in report["limitations"]:
            st.write(f"• {limitation}")
        st.download_button("Download aggregate report (JSON)",
                           data=json.dumps(report, indent=2, ensure_ascii=False),
                           file_name="finsight_upload_insights.json", mime="application/json")


def render(_frame: pd.DataFrame | None = None) -> None:
    st.title("Upload & Insights")
    st.caption("Explore a transaction CSV while keeping its records separate from the sample portfolio.")
    st.info("This version supports transaction CSVs up to 10 MB and 100,000 rows. It calculates cash-flow, category and data-quality summaries. It does not train a model or score uploaded customers. The API does not retain the raw file.")

    uploaded = st.file_uploader("Choose transaction history (.csv)", type=["csv"], key="transaction_csv")
    if uploaded is None:
        st.markdown("**Required columns:** transaction date and amount. Category, direction/type and customer ID are optional. You choose how direction values should be interpreted before analysis.")
        st.session_state.pop("uploaded_transaction_result", None)
        st.session_state.pop("uploaded_transaction_fingerprint", None)
        return

    content = uploaded.getvalue()
    fingerprint = hashlib.sha256(content).hexdigest()
    if st.session_state.get("uploaded_transaction_fingerprint") != fingerprint:
        st.session_state.pop("uploaded_transaction_result", None)
        st.session_state["uploaded_transaction_fingerprint"] = fingerprint
    try:
        columns = _headers(content)
    except (pd.errors.ParserError, UnicodeDecodeError, ValueError) as exc:
        st.error(f"Could not read the CSV header: {exc}")
        return
    if len(columns) < 2:
        st.error("The CSV needs a header row with at least two columns.")
        return

    st.caption(f"{len(columns)} columns detected. Confirm the suggested mapping before analysis.")
    with st.form("transaction_upload_mapping"):
        col1, col2 = st.columns(2)
        with col1:
            date_column = _column_select("Transaction date (required)", columns, "date", required=True)
            amount_column = _column_select("Transaction amount (required)", columns, "amount", required=True)
            category_column = _column_select("Category (optional)", columns, "category")
        with col2:
            type_column = _column_select("Transaction direction/type (optional)", columns, "type")
            customer_id_column = _column_select("Customer identifier (optional; values are not returned)", columns, "customer")
            semantics_labels = {
                "Income / expense values": "income_expense",
                "Bank credit / debit values": "bank_credit_debit",
                "Signed amount (+ inflow, − outflow)": "signed_amount",
                "Do not classify direction": "unclassified",
            }
            semantics_label = st.selectbox("How should transaction direction be read?", list(semantics_labels),
                                           help="Only choose a direction convention that matches the source file.")
            date_order_labels = {
                "Auto / ISO dates": "auto",
                "Day first (DD/MM/YYYY)": "day_first",
                "Month first (MM/DD/YYYY)": "month_first",
            }
            date_order_label = st.selectbox("How should ambiguous dates be read?", list(date_order_labels),
                                            help="ISO dates such as 2026-12-02 are unambiguous. Choose day-first or month-first for slash-formatted dates.")
            exclude_duplicates = st.checkbox("Exclude exact duplicate rows from totals", value=True)
        st.caption("Income/expense mode recognizes common labels such as income, expense, deposit, withdrawal, purchase and payment. Bank mode additionally treats credit as inflow and debit as outflow.")
        submitted = st.form_submit_button("Analyze transactions", type="primary")

    if submitted:
        semantics = semantics_labels[semantics_label]
        if semantics in {"income_expense", "bank_credit_debit"} and not type_column:
            st.error("Select a direction/type column or choose signed amounts / do not classify direction.")
        else:
            form = {
                "date_column": date_column,
                "amount_column": amount_column,
                "category_column": category_column,
                "type_column": type_column,
                "customer_id_column": customer_id_column,
                "direction_semantics": semantics,
                "date_order": date_order_labels[date_order_label],
                "exclude_exact_duplicates": str(exclude_duplicates).lower(),
            }
            with st.spinner("Validating and summarizing the uploaded transactions..."):
                report, error = upload_csv_for_analysis(uploaded.name, content, form)
            if error:
                st.error(error)
            else:
                st.session_state["uploaded_transaction_result"] = report

    report = st.session_state.get("uploaded_transaction_result")
    if report:
        _render_report(report)

