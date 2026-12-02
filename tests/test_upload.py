"""Validation and API coverage for transaction CSV uploads."""

from __future__ import annotations

import sys
import unittest
from tempfile import SpooledTemporaryFile
from pathlib import Path
from unittest.mock import patch

from fastapi import HTTPException
from pydantic import TypeAdapter
from starlette.datastructures import UploadFile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from finsight.data import transaction_upload
from finsight.data.transaction_upload import TransactionUploadError, analyze_transaction_csv
from backend.main import app
from backend.routes.uploads import TransactionUploadResponse, analyze_uploaded_transactions


class TestUploadedTransactionAnalysis(unittest.TestCase):
    def setUp(self):
        self.mapping = {"date": "posted_date", "amount": "amount", "category": "category",
                        "type": "direction", "customer_id": "member_id"}
        self.content = (
            b"posted_date,amount,category,direction,member_id\n"
            b"2026-01-05,1000.00,salary,income,CUST-001\n"
            b"2026-01-10,120.00,groceries,expense,CUST-001\n"
            b"2026-02-05,1000.00,salary,income,CUST-001\n"
            b"2026-02-11,200.00,transport,expense,CUST-002\n"
        )

    def test_income_expense_summary_is_aggregate_and_periodized(self):
        report = analyze_transaction_csv(self.content, self.mapping, direction_semantics="income_expense")
        self.assertEqual(report["overview"]["total_inflow"], 2000.0)
        self.assertEqual(report["overview"]["total_outflow"], 320.0)
        self.assertEqual(report["overview"]["net_cashflow"], 1680.0)
        self.assertEqual(report["overview"]["unique_customers"], 2)
        self.assertEqual(len(report["monthly_cashflow"]), 2)
        self.assertEqual(report["category_spending"][0]["category"], "transport")
        self.assertNotIn("CUST-001", str(report))
        self.assertFalse(report["raw_file_retained"])

    def test_signed_amounts_and_duplicate_exclusion_are_explicit(self):
        content = (
            b"date,amount,category\n"
            b"2026-01-01,100,deposit\n"
            b"2026-01-02,-25,food\n"
            b"2026-01-02,-25,food\n"
        )
        mapping = {"date": "date", "amount": "amount", "category": "category"}
        report = analyze_transaction_csv(content, mapping, direction_semantics="signed_amount")
        self.assertEqual(report["data_quality"]["exact_duplicate_rows"], 1)
        self.assertTrue(report["data_quality"]["duplicates_excluded"])
        self.assertEqual(report["overview"]["rows_received"], 3)
        self.assertEqual(report["overview"]["rows_analyzed"], 2)
        self.assertEqual(report["overview"]["total_outflow"], 25.0)

    def test_bank_credit_debit_requires_explicit_semantics(self):
        content = b"date,amount,type\n2026-01-01,500,credit\n2026-01-02,40,debit\n"
        report = analyze_transaction_csv(content, {"date": "date", "amount": "amount", "type": "type"},
                                         direction_semantics="bank_credit_debit")
        self.assertEqual(report["overview"]["total_inflow"], 500.0)
        self.assertEqual(report["overview"]["total_outflow"], 40.0)

    def test_unclassified_direction_does_not_claim_cashflow(self):
        content = b"date,amount\n2026-01-01,500\n2026-01-02,40\n"
        report = analyze_transaction_csv(content, {"date": "date", "amount": "amount"},
                                         direction_semantics="unclassified")
        self.assertIsNone(report["overview"]["total_inflow"])
        self.assertIsNone(report["overview"]["total_outflow"])
        self.assertIsNone(report["overview"]["net_cashflow"])
        self.assertFalse(report["monthly_cashflow"])

    def test_ambiguous_date_order_can_be_selected_explicitly(self):
        content = b"date,amount\n03/04/2026,10\n04/05/2026,20\n"
        mapping = {"date": "date", "amount": "amount"}
        day_first = analyze_transaction_csv(content, mapping, direction_semantics="unclassified", date_order="day_first")
        month_first = analyze_transaction_csv(content, mapping, direction_semantics="unclassified", date_order="month_first")
        self.assertEqual(day_first["overview"]["date_start"], "2026-04-03")
        self.assertEqual(month_first["overview"]["date_start"], "2026-03-04")

    def test_invalid_mapping_and_unparseable_dates_are_rejected(self):
        with self.assertRaisesRegex(TransactionUploadError, "was not found"):
            analyze_transaction_csv(self.content, {"date": "missing", "amount": "amount"},
                                    direction_semantics="unclassified")
        content = b"date,amount\nnot-a-date,10\nalso-not-a-date,20\n"
        with self.assertRaisesRegex(TransactionUploadError, "No transaction dates"):
            analyze_transaction_csv(content, {"date": "date", "amount": "amount"},
                                    direction_semantics="unclassified")

    def test_upload_size_and_duplicate_headers_are_rejected(self):
        with patch.object(transaction_upload, "MAX_UPLOAD_BYTES", 8):
            with self.assertRaisesRegex(TransactionUploadError, "10 MB upload limit"):
                analyze_transaction_csv(b"date,amount\n2026-01-01,100\n", {"date": "date", "amount": "amount"},
                                        direction_semantics="unclassified")
        with self.assertRaisesRegex(TransactionUploadError, "unique"):
            analyze_transaction_csv(b"date,DATE\n2026-01-01,10\n2026-01-02,20\n",
                                    {"date": "date", "amount": "DATE"}, direction_semantics="unclassified")


class TestTransactionUploadApi(unittest.TestCase):
    @staticmethod
    def _upload(filename: str, content: bytes) -> UploadFile:
        spool = SpooledTemporaryFile()
        spool.write(content)
        spool.seek(0)
        return UploadFile(filename=filename, file=spool)

    def test_upload_route_returns_typed_insights_without_identifiers(self):
        uploaded = self._upload("bank.csv", b"date,amount,category,type,customer_id\n"
                                           b"2026-01-01,100,income,salary,C-123\n"
                                           b"2026-01-02,25,food,expense,C-123\n")
        report = analyze_uploaded_transactions(
            file=uploaded, date_column="date", amount_column="amount", category_column="category",
            type_column="type", customer_id_column="customer_id", direction_semantics="income_expense",
            date_order="auto", exclude_exact_duplicates=True,
        )
        TypeAdapter(TransactionUploadResponse).validate_python(report)
        self.assertEqual(report["data_origin"], "user_uploaded_transactions")
        self.assertEqual(report["overview"]["total_outflow"], 25.0)
        self.assertNotIn("C-123", str(report))
        self.assertFalse(report["raw_file_retained"])
        self.assertIn("/uploads/transactions/analyze", app.openapi()["paths"])

    def test_non_csv_upload_is_rejected(self):
        uploaded = self._upload("statement.xlsx", b"not really a workbook")
        try:
            with self.assertRaises(HTTPException) as error:
                analyze_uploaded_transactions(file=uploaded, date_column="date", amount_column="amount",
                                              direction_semantics="unclassified", date_order="auto")
            self.assertEqual(error.exception.status_code, 415)
        finally:
            uploaded.file.close()


if __name__ == "__main__":
    unittest.main()

