"""API for safe, descriptive analysis of user-uploaded transaction CSVs."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from pydantic import BaseModel

from finsight.data.transaction_upload import (
    MAX_UPLOAD_BYTES,
    TransactionUploadError,
    analyze_transaction_csv,
)

logger = logging.getLogger("finsight.api.uploads")
router = APIRouter(prefix="/uploads", tags=["data upload"])


class UploadColumns(BaseModel):
    date: str
    amount: str
    category: str | None = None
    type: str | None = None
    customer_id: str | None = None


class UploadOverview(BaseModel):
    rows_received: int
    rows_analyzed: int
    valid_amount_rows: int
    rows_with_valid_dates: int
    unique_customers: int | None
    date_start: str | None
    date_end: str | None
    total_inflow: float | None
    total_outflow: float | None
    net_cashflow: float | None
    average_transaction_amount: float | None
    median_transaction_amount: float | None
    category_count: int | None
    direction_coverage: float
    classified_rows: int


class UploadQuality(BaseModel):
    exact_duplicate_rows: int
    duplicates_excluded: bool
    invalid_amount_rows: int
    missing_amount_rows: int
    invalid_date_rows: int
    missing_date_rows: int
    missing_by_column: dict[str, int]
    months_omitted_from_response: int


class MonthlyCashflow(BaseModel):
    month: str
    inflow: float
    outflow: float
    net_cashflow: float


class CategorySpending(BaseModel):
    category: str
    amount: float
    transaction_count: int


class TransactionUploadResponse(BaseModel):
    data_origin: Literal["user_uploaded_transactions"]
    raw_file_retained: Literal[False]
    direction_semantics: Literal["income_expense", "bank_credit_debit", "signed_amount", "unclassified"]
    date_order: Literal["auto", "day_first", "month_first"]
    columns_used: UploadColumns
    overview: UploadOverview
    data_quality: UploadQuality
    monthly_cashflow: list[MonthlyCashflow]
    category_spending: list[CategorySpending]
    insights: list[str]
    limitations: list[str]


@router.post("/transactions/analyze", response_model=TransactionUploadResponse)
def analyze_uploaded_transactions(
    file: UploadFile = File(..., description="Transaction history as a CSV, maximum 10 MB."),
    date_column: str = Form(..., min_length=1),
    amount_column: str = Form(..., min_length=1),
    category_column: str = Form(default=""),
    type_column: str = Form(default=""),
    customer_id_column: str = Form(default=""),
    direction_semantics: Literal["income_expense", "bank_credit_debit", "signed_amount", "unclassified"] = Form(...),
    date_order: Literal["auto", "day_first", "month_first"] = Form(default="auto"),
    exclude_exact_duplicates: bool = Form(default=True),
):
    filename = file.filename or ""
    if Path(filename).suffix.casefold() != ".csv":
        raise HTTPException(status_code=415, detail="Upload a .csv file. Excel and other formats are not supported.")
    try:
        content = file.file.read(MAX_UPLOAD_BYTES + 1)
        if len(content) > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail="The CSV exceeds the 10 MB upload limit.")
        mapping = {
            "date": date_column.strip(),
            "amount": amount_column.strip(),
            "category": category_column.strip() or None,
            "type": type_column.strip() or None,
            "customer_id": customer_id_column.strip() or None,
        }
        return analyze_transaction_csv(content, mapping, direction_semantics=direction_semantics, date_order=date_order,
                                       exclude_exact_duplicates=exclude_exact_duplicates)
    except TransactionUploadError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except HTTPException:
        raise
    except Exception as exc:
        # Do not include user file contents, identifiers, or arbitrary parser text in logs.
        logger.error("Transaction upload analysis failed; payload details omitted.")
        raise HTTPException(status_code=500, detail="The uploaded CSV could not be analyzed.") from exc
    finally:
        file.file.close()

