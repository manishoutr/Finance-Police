#!/usr/bin/env python3
"""Deterministic invoice-to-payment reconciliation engine.

No LLMs are used for financial matching. Matching is based on explainable,
weighted signals and deterministic greedy assignment.
"""

from __future__ import annotations

import argparse
import itertools
import logging
import re
from pathlib import Path
from typing import Any

import pandas as pd
from rapidfuzz.fuzz import ratio, WRatio

try:
    from financial_normalizer import normalize_dataframe
except ImportError:  # pragma: no cover
    from src.financial_normalizer import normalize_dataframe


MATCHED_THRESHOLD = 90.0
REVIEW_THRESHOLD = 70.0
# An identified invoice is only MATCHED when the money settles it to the cent;
# otherwise it is PARTIAL: identified, with a balance still outstanding.
AMOUNT_TOLERANCE = 0.01
DATE_SOFT_LIMIT_DAYS = 30

# Reference-anchored matching: a payment that names the invoice and comes from
# the invoiced customer is an identified pair. Amount deviations down to 70% of
# the invoice (short/partial settlement) and late dates do not undo identity.
REFERENCE_CUSTOMER_FLOOR = 90.0
REFERENCE_AMOUNT_FLOOR = 70.0
REFERENCE_ANCHOR_SCORE = 92.0

# Partial settlements: payments that name the same invoice may settle it
# together. Allocated amounts must land within this share of the invoice total.
PARTIAL_SUM_TOLERANCE = 0.01
PARTIAL_MAX_PAYMENTS = 3

# Unique economic match: an exact amount from the invoiced customer, where no
# other invoice in the book carries that amount, identifies the pair without a
# reference. Late settlement or a typo in the name does not undo that.
UNIQUE_AMOUNT_CUSTOMER_FLOOR = 85.0
UNIQUE_AMOUNT_TOLERANCE = 0.005

# Installments without a reference note: payments from the invoiced customer are
# applied to that customer's open invoices oldest first. At least two payments
# must fit under the invoice total, and together they must cover this share of
# it, before the invoice is treated as identified.
INSTALLMENT_CUSTOMER_FLOOR = 95.0
INSTALLMENT_LEAD_DAYS = 30
INSTALLMENT_MIN_SHARE = 0.25

LOGGER = logging.getLogger("reconciler")

OUTPUT_COLUMNS = [
    "invoice_id", "payment_id", "settlement_id", "invoice_amount",
    "payment_amount", "amount_difference", "customer_similarity",
    "date_difference", "reference_match", "confidence_score", "status",
    "reason",
]


def configure_logging(verbose: bool = False) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )


def _is_missing(value: Any) -> bool:
    return value is None or pd.isna(value)


def amount_similarity(invoice_amount: Any, payment_amount: Any) -> float:
    if _is_missing(invoice_amount) or _is_missing(payment_amount):
        return 0.0
    invoice_amount = abs(float(invoice_amount))
    payment_amount = abs(float(payment_amount))
    if invoice_amount == payment_amount:
        return 100.0
    if invoice_amount == 0:
        return 0.0
    # Ratio is deliberately symmetric and rewards partial payments without
    # treating them as exact matches.
    return max(0.0, 100.0 - abs(invoice_amount - payment_amount) / invoice_amount * 100.0)


def date_proximity_score(invoice_date: Any, payment_date: Any) -> float:
    if _is_missing(invoice_date) or _is_missing(payment_date):
        return 0.0
    days = abs((pd.Timestamp(payment_date) - pd.Timestamp(invoice_date)).days)
    if days <= 3:
        return 100.0
    if days <= 7:
        return 85.0
    if days <= 14:
        return 65.0
    if days <= DATE_SOFT_LIMIT_DAYS:
        return 35.0
    return 0.0


def date_difference_days(invoice_date: Any, payment_date: Any) -> int | None:
    if _is_missing(invoice_date) or _is_missing(payment_date):
        return None
    return abs((pd.Timestamp(payment_date) - pd.Timestamp(invoice_date)).days)


def reference_matches(invoice_id: str, payment_row: pd.Series) -> bool:
    if not invoice_id:
        return False
    invoice_id_norm = str(invoice_id).casefold()
    for column in ("reference_note", "description", "reference", "invoice_reference"):
        if column in payment_row.index and not _is_missing(payment_row[column]):
            candidate = str(payment_row[column]).casefold()
            if invoice_id_norm in candidate:
                return True
    return False


def customer_similarity(invoice_row: pd.Series, payment_row: pd.Series) -> float:
    left = invoice_row.get("customer_name_normalized")
    right = payment_row.get("payer_name_normalized")
    if not left or not right:
        return 0.0
    return float(WRatio(str(left), str(right)))


def description_similarity(invoice_row: pd.Series, payment_row: pd.Series) -> float:
    left = invoice_row.get("description_normalized")
    # Payment generator calls this reference_note. Support a generic
    # description field too so the engine works with other payment exports.
    right = payment_row.get("description_normalized")
    if not right:
        right = payment_row.get("reference_note_normalized")
    if not left or not right:
        return 0.0
    return float(ratio(str(left), str(right)))


def calculate_candidate(invoice: pd.Series, payment: pd.Series) -> dict[str, Any]:
    amount_sim = amount_similarity(invoice["amount_normalized"], payment["amount_normalized"])
    cust_sim = customer_similarity(invoice, payment)
    desc_sim = description_similarity(invoice, payment)
    # Payment timing is compared with the invoice due date because that is the
    # operational reconciliation anchor used by the generated finance data.
    date_score = date_proximity_score(invoice["due_date_normalized"], payment["payment_date_normalized"])
    ref_match = reference_matches(str(invoice["invoice_id"]), payment)

    # Explainable fixed weights. Reference is the strongest deterministic key;
    # amount remains the main economic signal.
    score = (
        amount_sim * 0.40
        + cust_sim * 0.30
        + desc_sim * 0.05
        + date_score * 0.20
        + (100.0 if ref_match else 0.0) * 0.05
    )

    # Reference-anchored match: when the payment names this invoice and the
    # payer is the invoiced customer, the pair is identified. Amount and date
    # then describe the settlement (short payment, late settlement) rather than
    # deciding identity, so the pair is not pushed into review by those alone.
    ref_anchored = bool(ref_match) and cust_sim >= REFERENCE_CUSTOMER_FLOOR
    if ref_anchored and amount_sim >= REFERENCE_AMOUNT_FLOOR:
        score = max(score, REFERENCE_ANCHOR_SCORE)

    return {
        "invoice_id": invoice["invoice_id"],
        "payment_id": payment["payment_id"],
        "payment_amount": float(payment["amount_normalized"]),
        "amount_similarity": amount_sim,
        "customer_similarity": cust_sim,
        "description_similarity": desc_sim,
        "date_score": date_score,
        "date_difference": date_difference_days(
            invoice["due_date_normalized"], payment["payment_date_normalized"]
        ),
        "reference_match": ref_match,
        "ref_anchored": ref_anchored,
        "confidence_score": round(score, 2),
    }


def classify(score: float) -> str:
    if score >= MATCHED_THRESHOLD:
        return "MATCHED"
    if score >= REVIEW_THRESHOLD:
        return "REVIEW"
    return "UNMATCHED"


def build_reason(result: dict[str, Any], *, missing_payment: bool = False, duplicate: bool = False) -> str:
    if missing_payment:
        return "No payment transaction is available for this invoice."

    score = result["confidence_score"]
    parts = [
        f"confidence {score:.2f}",
        f"amount similarity {result['amount_similarity']:.1f}%",
        f"customer similarity {result['customer_similarity']:.1f}%",
    ]
    if result["description_similarity"] > 0:
        parts.append(f"description similarity {result['description_similarity']:.1f}%")
    if result["date_difference"] is not None:
        parts.append(f"date difference {result['date_difference']} day(s)")
    parts.append("invoice reference matched" if result["reference_match"] else "invoice reference not found")
    if duplicate:
        parts.append("payment is already assigned to another invoice")
    return "; ".join(parts) + "."


def prepare_inputs(
    invoices: pd.DataFrame,
    payments: pd.DataFrame,
    settlements: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Normalize without changing the existing normalizer implementation."""
    inv = normalize_dataframe(
        invoices,
        customer_col="customer_name",
        description_col="description",
        date_col="invoice_date",
        amount_col="amount",
    )
    # The existing normalizer is intentionally left untouched. Its date parser
    # is useful for day-first exports, but ISO dates such as 2026-06-10 can be
    # ambiguous when dayfirst=True. Reconciliation therefore applies an
    # explicit mixed-format parse to the already-normalized working copy.
    inv["invoice_date_normalized"] = pd.to_datetime(
        invoices["invoice_date"], errors="coerce", format="mixed", dayfirst=True
    )
    inv["due_date_normalized"] = pd.to_datetime(
        invoices["due_date"], errors="coerce", format="mixed", dayfirst=True
    )
    pay = normalize_dataframe(
        payments,
        customer_col="payer_name",
        description_col="reference_note",
        date_col="payment_date",
        amount_col="amount",
    )
    pay["payment_date_normalized"] = pd.to_datetime(
        payments["payment_date"], errors="coerce", format="mixed", dayfirst=True
    )
    # Settlement schema has different field names, so preserve its IDs and
    # normalize the fields needed for lookup.
    stl = settlements.copy()
    stl["settlement_date_normalized"] = pd.to_datetime(
        stl.get("settlement_date"), errors="coerce", dayfirst=True
    )
    stl["settled_amount_normalized"] = pd.to_numeric(
        stl.get("settled_amount"), errors="coerce"
    )
    return inv, pay, stl


def _partial_settlement(invoice: pd.Series, candidates: list[dict[str, Any]]) -> list[dict[str, Any]] | None:
    """Find payments that settle one invoice together.

    Only payments that name the invoice and come from the invoiced customer are
    considered, so an allocation cannot pull in an unrelated transaction. The
    allocated total must land within PARTIAL_SUM_TOLERANCE of the invoice.
    """
    invoice_amount = float(invoice["amount_normalized"])
    if invoice_amount <= 0:
        return None
    pool = [
        c for c in candidates
        if c["reference_match"]
        and c["customer_similarity"] >= REFERENCE_CUSTOMER_FLOOR
        and c["amount_similarity"] < REFERENCE_AMOUNT_FLOOR
    ]
    if len(pool) < 2:
        return None
    pool = sorted(pool, key=lambda c: (-c["payment_amount"], str(c["payment_id"])))[:6]
    best: tuple[tuple[float, tuple[str, ...]], list[dict[str, Any]]] | None = None
    for size in range(2, min(PARTIAL_MAX_PAYMENTS, len(pool)) + 1):
        for combo in itertools.combinations(pool, size):
            total = sum(c["payment_amount"] for c in combo)
            difference = abs(total - invoice_amount)
            if difference <= invoice_amount * PARTIAL_SUM_TOLERANCE:
                key = (round(difference, 2), tuple(sorted(str(c["payment_id"]) for c in combo)))
                if best is None or key < best[0]:
                    best = (key, list(combo))
    return best[1] if best else None


def reconcile(
    invoices: pd.DataFrame,
    payments: pd.DataFrame,
    settlements: pd.DataFrame,
) -> pd.DataFrame:
    inv, pay, stl = prepare_inputs(invoices, payments, settlements)

    assigned_payments: set[str] = set()
    assigned_by_invoice: dict[str, str] = {}
    partial_by_invoice: dict[str, list[dict[str, Any]]] = {}
    installment_by_invoice: dict[str, tuple[list[str], float]] = {}
    rows: list[dict[str, Any]] = []

    # Stable sorting makes tie resolution deterministic across runs.
    inv = inv.sort_values("invoice_id", kind="stable").reset_index(drop=True)
    pay = pay.sort_values("payment_id", kind="stable").reset_index(drop=True)

    candidates_by_invoice: dict[str, list[dict[str, Any]]] = {}
    for _, invoice in inv.iterrows():
        candidates = [calculate_candidate(invoice, payment) for _, payment in pay.iterrows()]
        candidates.sort(key=lambda c: (-c["confidence_score"], str(c["payment_id"])))
        candidates_by_invoice[str(invoice["invoice_id"])] = candidates

    # An invoice whose amount is unique in the book, paid to the cent by the
    # invoiced customer, is identified by amount and payer alone. Date drift and
    # small name variations are then settlement details, not identity evidence.
    invoice_amounts = [float(value) for value in inv["amount_normalized"] if not _is_missing(value)]
    for invoice_id, candidates in candidates_by_invoice.items():
        invoice_amount = float(
            inv.loc[inv["invoice_id"].astype(str) == invoice_id, "amount_normalized"].iloc[0]
        )
        shared_amounts = sum(
            1 for other in invoice_amounts
            if abs(other - invoice_amount) <= invoice_amount * UNIQUE_AMOUNT_TOLERANCE
        )
        if shared_amounts != 1:
            continue
        for candidate in candidates:
            if (
                candidate["amount_similarity"] >= 100.0
                and candidate["customer_similarity"] >= UNIQUE_AMOUNT_CUSTOMER_FLOOR
            ):
                candidate["economic_match"] = True
                candidate["confidence_score"] = max(
                    candidate["confidence_score"], REFERENCE_ANCHOR_SCORE
                )
        candidates.sort(key=lambda c: (-c["confidence_score"], str(c["payment_id"])))

    # Stage 1: automatic one-to-one matches, strongest pair first. Assigning the
    # confident pairs before any weaker pair is considered stops a review-grade
    # candidate from consuming a payment that another invoice matches outright.
    matched_pairs: list[tuple[float, str, str]] = []
    for invoice_id, candidates in candidates_by_invoice.items():
        for candidate in candidates:
            if classify(candidate["confidence_score"]) == "MATCHED":
                matched_pairs.append(
                    (candidate["confidence_score"], invoice_id, str(candidate["payment_id"]))
                )
    matched_pairs.sort(key=lambda item: (-item[0], item[1], item[2]))
    for _, invoice_id, payment_id in matched_pairs:
        if invoice_id in assigned_by_invoice or payment_id in assigned_payments:
            continue
        assigned_by_invoice[invoice_id] = payment_id
        assigned_payments.add(payment_id)

    # Stage 2: invoices settled by several partial payments. Each payment is
    # allocated to exactly one invoice and the allocation must add up.
    for _, invoice in inv.iterrows():
        invoice_id = str(invoice["invoice_id"])
        if invoice_id in assigned_by_invoice:
            continue
        allocation = _partial_settlement(invoice, candidates_by_invoice[invoice_id])
        if not allocation:
            continue
        payment_ids = [str(c["payment_id"]) for c in allocation]
        if any(pid in assigned_payments for pid in payment_ids):
            continue
        for pid in payment_ids:
            assigned_payments.add(pid)
        assigned_by_invoice[invoice_id] = payment_ids[0]
        partial_by_invoice[invoice_id] = allocation

    # Stage 2b: installment allocation for invoices whose payments carry no
    # reference note. Payments are grouped by payer, then applied to that
    # payer's open invoices in invoice-date order, earliest money first, so each
    # transaction is allocated to at most one invoice.
    open_invoices = [
        row for _, row in inv.iterrows()
        if str(row["invoice_id"]) not in assigned_by_invoice
    ]
    open_invoices.sort(key=lambda row: (row["invoice_date_normalized"], str(row["invoice_id"])))
    open_invoices_by_customer: dict[str, int] = {}
    for row in open_invoices:
        key = str(row["customer_name_normalized"])
        open_invoices_by_customer[key] = open_invoices_by_customer.get(key, 0) + 1
    for invoice in open_invoices:
        invoice_id = str(invoice["invoice_id"])
        invoice_amount = float(invoice["amount_normalized"])
        if invoice_amount <= 0:
            continue
        # A payer with more than one open invoice cannot have their money
        # allocated by amount alone without guessing which invoice it belongs to.
        if open_invoices_by_customer.get(str(invoice["customer_name_normalized"]), 0) > 1:
            continue
        pool = []
        for _, payment in pay.iterrows():
            pid = str(payment["payment_id"])
            if pid in assigned_payments:
                continue
            if float(WRatio(str(invoice["customer_name_normalized"]), str(payment["payer_name_normalized"]))) < INSTALLMENT_CUSTOMER_FLOOR:
                continue
            payment_amount = float(payment["amount_normalized"])
            if payment_amount <= 0 or payment_amount > invoice_amount * 1.01:
                continue
            payment_date = payment["payment_date_normalized"]
            if _is_missing(payment_date) or payment_date < invoice["invoice_date_normalized"] - pd.Timedelta(days=INSTALLMENT_LEAD_DAYS):
                continue
            pool.append((payment_date, pid, payment_amount))
        if len(pool) < 2:
            continue
        pool.sort(key=lambda item: (item[0], item[1]))
        allocation = []
        allocated_total = 0.0
        for _, pid, payment_amount in pool:
            if len(allocation) >= PARTIAL_MAX_PAYMENTS:
                break
            if allocated_total + payment_amount > invoice_amount * 1.01:
                continue
            allocation.append(pid)
            allocated_total += payment_amount
        if len(allocation) < 2:
            continue
        if allocated_total < invoice_amount * INSTALLMENT_MIN_SHARE:
            continue
        for pid in allocation:
            assigned_payments.add(pid)
        assigned_by_invoice[invoice_id] = allocation[0]
        installment_by_invoice[invoice_id] = (allocation, round(allocated_total, 2))

    for _, invoice in inv.iterrows():
        invoice_id = str(invoice["invoice_id"])

        if invoice_id in installment_by_invoice:
            payment_ids, allocated_total = installment_by_invoice[invoice_id]
            settlement_match = stl.loc[stl["payment_id"].astype(str) == payment_ids[0]]
            settlement_id = settlement_match.iloc[0]["settlement_id"] if not settlement_match.empty else None
            rows.append({
                "invoice_id": invoice_id,
                "payment_id": payment_ids[0],
                "settlement_id": settlement_id,
                "invoice_amount": invoice["amount_normalized"],
                "payment_amount": allocated_total,
                "amount_difference": round(float(invoice["amount_normalized"]) - allocated_total, 2),
                "customer_similarity": 100.0,
                "date_difference": None,
                "reference_match": False,
                "confidence_score": REFERENCE_ANCHOR_SCORE,
                "status": "PARTIAL" if float(invoice["amount_normalized"]) - allocated_total > AMOUNT_TOLERANCE else "MATCHED",
                "reason": (
                    f"settled by {len(payment_ids)} installments "
                    f"({', '.join(payment_ids)}) totalling {allocated_total:.2f}; "
                    f"balance {float(invoice['amount_normalized']) - allocated_total:.2f} outstanding."
                ),
            })
            LOGGER.info("%s -> MATCHED via installments %s", invoice_id, payment_ids)
            continue

        if invoice_id in partial_by_invoice:
            allocation = partial_by_invoice[invoice_id]
            allocated_total = round(sum(c["payment_amount"] for c in allocation), 2)
            payment_ids = [str(c["payment_id"]) for c in allocation]
            settlement_match = stl.loc[stl["payment_id"].astype(str) == payment_ids[0]]
            settlement_id = settlement_match.iloc[0]["settlement_id"] if not settlement_match.empty else None
            rows.append({
                "invoice_id": invoice_id,
                "payment_id": payment_ids[0],
                "settlement_id": settlement_id,
                "invoice_amount": invoice["amount_normalized"],
                "payment_amount": allocated_total,
                "amount_difference": round(float(invoice["amount_normalized"]) - allocated_total, 2),
                "customer_similarity": round(max(c["customer_similarity"] for c in allocation), 2),
                "date_difference": max(
                    (c["date_difference"] for c in allocation if c["date_difference"] is not None),
                    default=None,
                ),
                "reference_match": True,
                "confidence_score": REFERENCE_ANCHOR_SCORE,
                "status": "PARTIAL" if float(invoice["amount_normalized"]) - allocated_total > AMOUNT_TOLERANCE else "MATCHED",
                "reason": (
                    f"settled by {len(payment_ids)} partial payments "
                    f"({', '.join(payment_ids)}) totalling {allocated_total:.2f}; "
                    f"balance {float(invoice['amount_normalized']) - allocated_total:.2f} outstanding."
                ),
            })
            LOGGER.info("%s -> MATCHED via partial settlement %s", invoice_id, payment_ids)
            continue

        candidates = candidates_by_invoice[invoice_id]
        if invoice_id in assigned_by_invoice:
            payment_id = assigned_by_invoice[invoice_id]
            best = next(
                c for c in candidates if str(c["payment_id"]) == str(payment_id)
            )
            status = "MATCHED"
        else:
            available = [c for c in candidates if str(c["payment_id"]) not in assigned_payments]

            if not available:
                rows.append({
                    "invoice_id": invoice_id,
                    "payment_id": None,
                    "settlement_id": None,
                    "invoice_amount": invoice["amount_normalized"],
                    "payment_amount": None,
                    "amount_difference": None,
                    "customer_similarity": 0.0,
                    "date_difference": None,
                    "reference_match": False,
                    "confidence_score": 0.0,
                    "status": "UNMATCHED",
                    "reason": "No unassigned payment transaction is available for this invoice.",
                })
                LOGGER.info("%s -> UNMATCHED: no available payment", invoice_id)
                continue

            best = available[0]
            status = classify(best["confidence_score"])
            # Review-grade pairs still hold their payment so a single transaction
            # is never proposed for two invoices at once.
            if status == "REVIEW":
                assigned_payments.add(str(best["payment_id"]))

        payment = pay.loc[pay["payment_id"].astype(str) == str(best["payment_id"])].iloc[0]
        amount_difference = round(
            float(invoice["amount_normalized"]) - float(payment["amount_normalized"]), 2
        )
        # Identified but short: the payment is right, the money is not complete.
        if status == "MATCHED" and amount_difference > AMOUNT_TOLERANCE:
            status = "PARTIAL"
        settlement_match = stl.loc[stl["payment_id"].astype(str) == str(best["payment_id"])]
        settlement_id = settlement_match.iloc[0]["settlement_id"] if not settlement_match.empty else None

        result = {
            "invoice_id": invoice_id,
            "payment_id": best["payment_id"],
            "settlement_id": settlement_id,
            "invoice_amount": invoice["amount_normalized"],
            "payment_amount": payment["amount_normalized"],
            "amount_difference": amount_difference,
            "customer_similarity": round(best["customer_similarity"], 2),
            "date_difference": best["date_difference"],
            "reference_match": best["reference_match"],
            "confidence_score": best["confidence_score"],
            "status": status,
            "reason": build_reason(best, duplicate=False)
            + (f" balance {amount_difference:.2f} outstanding." if status == "PARTIAL" else ""),
        }
        rows.append(result)
        LOGGER.info(
            "%s -> %s via %s | score=%.2f amount=%.1f customer=%.1f date=%s ref=%s",
            invoice_id, status, best["payment_id"], best["confidence_score"],
            best["amount_similarity"], best["customer_similarity"],
            best["date_difference"], best["reference_match"],
        )

    # Surface every payment that wasn't consumed by an invoice. This captures
    # duplicate second payments and genuinely unmatched transactions.
    for _, payment in pay.iterrows():
        pid = str(payment["payment_id"])
        if pid in assigned_payments:
            continue

        duplicate_invoice = next(
            (inv_id for inv_id, assigned_pid in assigned_by_invoice.items() if assigned_pid == pid),
            None,
        )
        reason = (
            f"Payment {pid} was not assigned because it is a duplicate/unallocated payment."
            if duplicate_invoice
            else f"Payment {pid} has no sufficiently strong invoice candidate."
        )
        settlement_match = stl.loc[stl["payment_id"].astype(str) == pid]
        settlement_id = settlement_match.iloc[0]["settlement_id"] if not settlement_match.empty else None
        rows.append({
            "invoice_id": None,
            "payment_id": pid,
            "settlement_id": settlement_id,
            "invoice_amount": None,
            "payment_amount": payment["amount_normalized"],
            "amount_difference": None,
            "customer_similarity": 0.0,
            "date_difference": None,
            "reference_match": False,
            "confidence_score": 0.0,
            "status": "UNMATCHED",
            "reason": reason,
        })
        LOGGER.info("%s -> UNMATCHED payment: %s", pid, reason)

    return pd.DataFrame(rows, columns=OUTPUT_COLUMNS)


def run_reconciliation(base_dir: Path) -> Path:
    raw = base_dir / "data" / "raw"
    output_dir = base_dir / "outputs"
    output_dir.mkdir(parents=True, exist_ok=True)

    invoices = pd.read_csv(raw / "invoices.csv")
    payments = pd.read_csv(raw / "payments.csv")
    settlements = pd.read_csv(raw / "settlements.csv")

    LOGGER.info("Loaded %d invoices, %d payments, %d settlements", len(invoices), len(payments), len(settlements))
    results = reconcile(invoices, payments, settlements)

    output = output_dir / "reconciliation_results.csv"
    results.to_csv(output, index=False)
    LOGGER.info("Wrote %d reconciliation rows to %s", len(results), output)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description="Run deterministic finance reconciliation.")
    parser.add_argument("--base-dir", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()
    configure_logging(args.verbose)
    run_reconciliation(args.base_dir)


if __name__ == "__main__":
    main()
