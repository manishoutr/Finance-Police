from pathlib import Path

from src.finance_tools import get_cash_position

BASE = Path(__file__).resolve().parents[1]


def test_cash_position_has_required_labels_and_real_values():
    result = get_cash_position(BASE)
    assert result["confirmed_cash"]["label"] == "CONFIRMED"
    assert result["pending_review_payments"]["label"] == "PENDING"
    assert result["unmatched_incoming_payments"]["label"] == "UNRESOLVED"
    assert result["partial_outstanding"]["label"] == "OUTSTANDING"
    assert result["partial_outstanding"]["amount"] == 4882.66
    assert result["unresolved_receivables"]["label"] == "UNRESOLVED"
    assert result["expected_incoming_cash"]["label"] == "EXPECTED"
    assert result["confirmed_cash"]["amount"] == 361071.32
    assert result["pending_review_payments"]["amount"] == 56157.27
    assert result["unmatched_incoming_payments"]["amount"] == 67779.45
    assert result["confirmed_receivables"]["amount"] == 346814.1
    assert result["unresolved_receivables"]["amount"] == 103834.24
    assert result["expected_incoming_cash"]["amount"] == 450648.34


def test_cash_position_returns_largest_pending_receivables():
    result = get_cash_position(BASE)
    rows = result["largest_pending_receivables"]
    assert rows
    amounts = [r["amount"] for r in rows]
    assert amounts == sorted(amounts, reverse=True)
    assert len(rows) <= 10


def test_cash_position_is_not_settled_bank_balance():
    result = get_cash_position(BASE)
    assert result["demo_model"] is True
    assert "not a bank balance" in result["methodology"].lower()


def test_partial_balance_is_reported_separately():
    result = get_cash_position(BASE)
    partial = result["partial_outstanding"]
    assert partial["invoice_count"] > 0
    # Outstanding is the unpaid balance on identified invoices, not their full value.
    assert partial["amount"] < result["confirmed_receivables"]["amount"]
    assert result["expected_incoming_cash"]["amount"] == round(
        result["confirmed_receivables"]["amount"] + result["unresolved_receivables"]["amount"], 2
    )
