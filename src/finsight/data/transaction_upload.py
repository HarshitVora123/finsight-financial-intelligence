"""In-memory validation and descriptive analysis for uploaded transaction CSVs.

Raw file contents and row-level identifiers are never written to disk or logs.
Only aggregate values are returned to the caller.
"""

from __future__ import annotations

import csv
import io
import math
import re
from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd

MAX_UPLOAD_BYTES = 10 * 1024 * 1024
MAX_UPLOAD_ROWS = 100_000
MAX_UPLOAD_COLUMNS = 100
MAX_MONTHS_IN_RESPONSE = 120


class TransactionUploadError(ValueError):
    """Raised when an uploaded file cannot safely produce transaction insights."""


def suggest_column(columns: list[str], purpose: str) -> str | None:
    """Suggest a likely column name; callers must let users confirm the mapping."""
    aliases = {
        "date": ("transaction_date", "txn_date", "posted_date", "date", "timestamp", "value_date"),
        "amount": ("transaction_amount", "txn_amount", "amount", "value", "transaction_value"),
        "category": ("transaction_category", "txn_category", "category", "spend_category"),
        "type": ("transaction_type", "txn_type", "type", "direction", "debit_credit"),
        "customer": ("customer_id", "client_id", "user_id", "member_id"),
    }
    choices = aliases.get(purpose, ())
    by_normalized = {re.sub(r"[^a-z0-9]+", "_", str(col).strip().lower()).strip("_"): str(col)
                     for col in columns}
    for alias in choices:
        if alias in by_normalized:
            return by_normalized[alias]
    return None


def _decode_csv(content: bytes) -> tuple[str, str, list[str]]:
    if not content:
        raise TransactionUploadError("The uploaded file is empty.")
    if len(content) > MAX_UPLOAD_BYTES:
        raise TransactionUploadError("The CSV exceeds the 10 MB upload limit.")
    try:
        text = content.decode("utf-8-sig")
    except UnicodeDecodeError:
        try:
            text = content.decode("cp1252")
        except UnicodeDecodeError as exc:
            raise TransactionUploadError("Use a UTF-8 or Windows-1252 encoded CSV file.") from exc
    if "\x00" in text:
        raise TransactionUploadError("The file does not look like a text CSV.")

    try:
        delimiter = csv.Sniffer().sniff(text[:65_536], delimiters=",;\t|").delimiter
    except csv.Error:
        delimiter = ","
    try:
        header = next(csv.reader(io.StringIO(text, newline=""), delimiter=delimiter, strict=True))
    except (StopIteration, csv.Error) as exc:
        raise TransactionUploadError("The CSV header could not be read.") from exc
    headers = [str(item).strip() for item in header]
    if not headers or any(not item for item in headers):
        raise TransactionUploadError("Every CSV column needs a non-empty header.")
    if len(headers) > MAX_UPLOAD_COLUMNS:
        raise TransactionUploadError(f"The CSV has {len(headers)} columns; the limit is {MAX_UPLOAD_COLUMNS}.")
    normalized = [item.casefold() for item in headers]
    if len(set(normalized)) != len(normalized):
        raise TransactionUploadError("Column names must be unique, ignoring capitalization and spaces.")
    return text, delimiter, headers


def _parse_amount(value: Any) -> float:
    if value is None or pd.isna(value):
        return math.nan
    raw = str(value).strip().replace("−", "-")
    if not raw:
        return math.nan
    negative_parentheses = raw.startswith("(") and raw.endswith(")")
    if negative_parentheses:
        raw = raw[1:-1]
    raw = re.sub(r"(?i)\b(?:INR|USD|EUR|GBP|CAD|AUD)\b", "", raw)
    raw = re.sub(r"[\s,₹$€£]", "", raw)
    try:
        amount = float(raw)
    except (TypeError, ValueError):
        return math.nan
    if negative_parentheses:
        amount = -abs(amount)
    return amount if math.isfinite(amount) else math.nan


def _direction(value: Any, semantics: str) -> str | None:
    if value is None or pd.isna(value):
        return None
    normalized = re.sub(r"[^a-z0-9]+", " ", str(value).strip().casefold()).strip()
    if not normalized:
        return None
    inflows = {"income", "inflow", "deposit", "salary", "refund", "money in", "incoming"}
    outflows = {"expense", "outflow", "purchase", "withdrawal", "payment", "bill", "money out", "outgoing"}
    if semantics == "bank_credit_debit":
        inflows |= {"credit", "bank credit"}
        outflows |= {"debit", "bank debit"}
    if normalized in inflows:
        return "income"
    if normalized in outflows:
        return "expense"
    return None


def _round(value: float | None) -> float | None:
    return None if value is None or not math.isfinite(float(value)) else round(float(value), 2)


def _validate_mapping(frame: pd.DataFrame, mapping: Mapping[str, str | None], semantics: str) -> dict[str, str | None]:
    if semantics not in {"income_expense", "bank_credit_debit", "signed_amount", "unclassified"}:
        raise TransactionUploadError("Choose a supported transaction direction interpretation.")
    columns = {str(column).strip(): str(column).strip() for column in frame.columns}
    selected: dict[str, str | None] = {}
    for purpose in ("date", "amount", "category", "type", "customer_id"):
        value = mapping.get(purpose) or None
        if value is not None and value not in columns:
            raise TransactionUploadError(f"Mapped {purpose} column '{value}' was not found in the CSV.")
        selected[purpose] = value
    if not selected["date"] or not selected["amount"]:
        raise TransactionUploadError("Select both a transaction date column and an amount column.")
    active_columns = [value for value in selected.values() if value]
    if len(active_columns) != len(set(active_columns)):
        raise TransactionUploadError("Each mapped field must use a different CSV column.")
    if semantics in {"income_expense", "bank_credit_debit"} and not selected["type"]:
        raise TransactionUploadError("Select a transaction type column or choose signed amounts / unclassified.")
    return selected


def analyze_transaction_csv(
    content: bytes,
    mapping: Mapping[str, str | None],
    *,
    direction_semantics: str,
    date_order: str = "auto",
    exclude_exact_duplicates: bool = True,
) -> dict[str, Any]:
    """Validate a mapped CSV and return only aggregate transaction insights."""
    text, delimiter, headers = _decode_csv(content)
    try:
        frame = pd.read_csv(
            io.StringIO(text), sep=delimiter, dtype=str, keep_default_na=True,
            na_values=["", "NA", "N/A", "na", "n/a", "null", "NULL", "None"],
            nrows=MAX_UPLOAD_ROWS + 1, on_bad_lines="error",
        )
    except (pd.errors.ParserError, UnicodeError, ValueError) as exc:
        raise TransactionUploadError("The CSV rows are malformed or inconsistent.") from exc
    if len(frame) > MAX_UPLOAD_ROWS:
        raise TransactionUploadError(f"The CSV exceeds the {MAX_UPLOAD_ROWS:,}-row upload limit.")
    frame.columns = headers
    if frame.empty:
        raise TransactionUploadError("The CSV contains a header but no transaction rows.")
    if int(frame.isna().all(axis=1).sum()) == len(frame):
        raise TransactionUploadError("The CSV has no non-empty transaction rows.")

    selected = _validate_mapping(frame, mapping, direction_semantics)
    if date_order not in {"auto", "day_first", "month_first"}:
        raise TransactionUploadError("Choose auto, day-first, or month-first date interpretation.")
    duplicate_mask = frame.duplicated(keep="first")
    duplicate_rows = int(duplicate_mask.sum())
    if exclude_exact_duplicates:
        frame = frame.loc[~duplicate_mask].copy()
    else:
        frame = frame.copy()

    amount_raw = frame[selected["amount"]]
    amounts = amount_raw.map(_parse_amount).astype(float)
    amount_missing = amount_raw.isna() | amount_raw.astype("string").str.strip().eq("").fillna(True)
    invalid_amount_rows = int((~amount_missing & amounts.isna()).sum())
    valid_amount = amounts.notna()
    if int(valid_amount.sum()) < 2:
        raise TransactionUploadError("At least two rows with numeric transaction amounts are required.")

    date_raw = frame[selected["date"]]
    dates = pd.to_datetime(date_raw, errors="coerce", utc=True, format="mixed",
                           dayfirst=(date_order == "day_first"))
    date_missing = date_raw.isna() | date_raw.astype("string").str.strip().eq("").fillna(True)
    invalid_date_rows = int((valid_amount & ~date_missing & dates.isna()).sum())
    missing_date_rows = int((valid_amount & date_missing).sum())
    date_amount_valid = valid_amount & dates.notna()
    if not bool(date_amount_valid.any()):
        raise TransactionUploadError("No transaction dates could be parsed. Check the selected date column.")

    if direction_semantics == "signed_amount":
        directions = pd.Series(np.where(amounts > 0, "income", np.where(amounts < 0, "expense", None)),
                               index=frame.index, dtype="object")
    elif direction_semantics in {"income_expense", "bank_credit_debit"}:
        directions = frame[selected["type"]].map(lambda value: _direction(value, direction_semantics))
    else:
        directions = pd.Series(None, index=frame.index, dtype="object")

    magnitude = amounts.abs()
    classified = valid_amount & directions.isin(["income", "expense"])
    classified_count = int(classified.sum())
    valid_amount_count = int(valid_amount.sum())
    direction_coverage = classified_count / valid_amount_count if valid_amount_count else 0.0
    inflow_mask = valid_amount & directions.eq("income")
    outflow_mask = valid_amount & directions.eq("expense")
    if classified_count:
        total_inflow = float(magnitude.loc[inflow_mask].sum())
        total_outflow = float(magnitude.loc[outflow_mask].sum())
        net_cashflow: float | None = total_inflow - total_outflow
    else:
        total_inflow = total_outflow = 0.0
        net_cashflow = None

    monthly_valid = date_amount_valid & directions.isin(["income", "expense"])
    if bool(monthly_valid.any()):
        monthly_frame = pd.DataFrame({
            "month": dates.loc[monthly_valid].dt.strftime("%Y-%m"),
            "inflow": magnitude.loc[monthly_valid].where(directions.loc[monthly_valid].eq("income"), 0.0),
            "outflow": magnitude.loc[monthly_valid].where(directions.loc[monthly_valid].eq("expense"), 0.0),
        })
        monthly = monthly_frame.groupby("month", as_index=False, sort=True).sum(numeric_only=True)
        monthly["net_cashflow"] = monthly["inflow"] - monthly["outflow"]
    else:
        monthly = pd.DataFrame(columns=["month", "inflow", "outflow", "net_cashflow"])
    months_omitted = max(0, len(monthly) - MAX_MONTHS_IN_RESPONSE)
    if months_omitted:
        monthly = monthly.tail(MAX_MONTHS_IN_RESPONSE).reset_index(drop=True)
    monthly_rows = [{"month": row.month, "inflow": _round(row.inflow), "outflow": _round(row.outflow),
                     "net_cashflow": _round(row.net_cashflow)} for row in monthly.itertuples(index=False)]

    category_spending: list[dict[str, Any]] = []
    if selected["category"]:
        categories = frame[selected["category"]].astype("string").str.strip().fillna("")
        categories = categories.mask(categories.eq(""), "Uncategorized").str.slice(0, 120)
        expense_frame = pd.DataFrame({"category": categories.loc[outflow_mask],
                                      "amount": magnitude.loc[outflow_mask]})
        totals = expense_frame.groupby("category", dropna=False)["amount"].agg(["sum", "count"]).sort_values(
            "sum", ascending=False).head(15)
        category_spending = [{"category": str(category), "amount": _round(row["sum"]),
                              "transaction_count": int(row["count"])}
                             for category, row in totals.iterrows()]

    customer_count: int | None = None
    if selected["customer_id"]:
        customer_values = frame[selected["customer_id"]].dropna().astype("string").str.strip()
        customer_count = int(customer_values[customer_values.ne("")].nunique())

    missing_by_column = {str(column): int(frame[column].isna().sum()) for column in frame.columns}
    valid_dates_count = int(date_amount_valid.sum())
    date_values = dates.loc[date_amount_valid]
    overview = {
        "rows_received": int(len(frame) + (duplicate_rows if exclude_exact_duplicates else 0)),
        "rows_analyzed": int(valid_amount.sum()),
        "valid_amount_rows": valid_amount_count,
        "rows_with_valid_dates": valid_dates_count,
        "unique_customers": customer_count,
        "date_start": date_values.min().strftime("%Y-%m-%d") if valid_dates_count else None,
        "date_end": date_values.max().strftime("%Y-%m-%d") if valid_dates_count else None,
        "total_inflow": _round(total_inflow) if classified_count else None,
        "total_outflow": _round(total_outflow) if classified_count else None,
        "net_cashflow": _round(net_cashflow),
        "average_transaction_amount": _round(float(magnitude.loc[valid_amount].mean())),
        "median_transaction_amount": _round(float(magnitude.loc[valid_amount].median())),
        "category_count": int(frame[selected["category"]].nunique(dropna=True)) if selected["category"] else None,
        "direction_coverage": round(direction_coverage, 4),
        "classified_rows": classified_count,
    }

    insights: list[str] = []
    if classified_count:
        insights.append(f"Transaction direction was identified for {direction_coverage:.0%} of rows with valid amounts.")
        if direction_coverage < 0.9:
            insights.append("Cash-flow totals are partial because some transaction types could not be classified.")
        insights.append(f"Measured inflows were {total_inflow:,.2f} and measured outflows were {total_outflow:,.2f} in uploaded currency units.")
        if total_inflow > 0:
            insights.append(f"Measured outflows were {total_outflow / total_inflow:.1%} of measured inflows.")
        if net_cashflow < 0:
            insights.append("Measured outflows exceeded measured inflows over the uploaded period.")
        elif net_cashflow > 0:
            insights.append("Measured inflows exceeded measured outflows over the uploaded period.")
        if len(monthly) >= 2:
            previous, latest = float(monthly.iloc[-2].outflow), float(monthly.iloc[-1].outflow)
            if previous > 0:
                change = latest / previous - 1
                direction = "increased" if change > 0 else "decreased"
                insights.append(f"Measured outflows {direction} {abs(change):.1%} from {monthly.iloc[-2].month} to {monthly.iloc[-1].month}.")
            elif latest > 0:
                insights.append(f"Measured outflows were zero in {monthly.iloc[-2].month} and {latest:,.2f} in {monthly.iloc[-1].month}.")
        if category_spending:
            top = category_spending[0]
            insights.append(f"The largest classified outflow category was {top['category']} ({top['amount']:,.2f}).")
        if direction_semantics == "signed_amount" and not (bool((amounts > 0).any()) and bool((amounts < 0).any())):
            insights.append("Only one amount sign was present; confirm that the selected positive/inflow and negative/outflow convention matches this source.")
    else:
        insights.append("Income and expense totals were not calculated because transaction direction was not established.")
    if duplicate_rows:
        suffix = "were excluded" if exclude_exact_duplicates else "remain included"
        insights.append(f"{duplicate_rows:,} exact duplicate rows {suffix}; check whether repeated transactions are genuine.")
    if invalid_amount_rows:
        insights.append(f"{invalid_amount_rows:,} non-empty amount values could not be parsed and were excluded from amount totals.")
    if invalid_date_rows or missing_date_rows:
        insights.append(f"{invalid_date_rows + missing_date_rows:,} amount-valid rows lack a usable date and are excluded from monthly trends.")

    limitations = [
        "Descriptive analysis only. Uploads do not train or invoke the risk model, segment customers, or recommend credit products.",
        "Raw CSV rows and customer identifiers are processed in memory and are not retained by this endpoint.",
        "Amounts remain in the uploaded units; no currency detection or conversion is performed.",
    ]
    if direction_coverage < 1.0:
        limitations.append("Cash-flow totals use only rows whose direction could be classified from the selected mapping.")
    if months_omitted:
        limitations.append(f"Only the latest {MAX_MONTHS_IN_RESPONSE} months are returned; {months_omitted} earlier months are omitted from the chart data.")

    return {
        "data_origin": "user_uploaded_transactions",
        "raw_file_retained": False,
        "direction_semantics": direction_semantics,
        "date_order": date_order,
        "columns_used": selected,
        "overview": overview,
        "data_quality": {
            "exact_duplicate_rows": duplicate_rows,
            "duplicates_excluded": bool(exclude_exact_duplicates),
            "invalid_amount_rows": invalid_amount_rows,
            "missing_amount_rows": int(amount_missing.sum()),
            "invalid_date_rows": invalid_date_rows,
            "missing_date_rows": missing_date_rows,
            "missing_by_column": missing_by_column,
            "months_omitted_from_response": months_omitted,
        },
        "monthly_cashflow": monthly_rows,
        "category_spending": category_spending,
        "insights": insights,
        "limitations": limitations,
    }

