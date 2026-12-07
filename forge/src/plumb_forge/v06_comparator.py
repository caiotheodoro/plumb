"""template_ocr_decimal: mandatory deterministic v0.6 comparator.

This arm is intentionally cheap and adversarial to the benchmark claim: it
uses image-only template OCR over the public frozen font/grid, parses the
visible packet with regular expressions, converts values to exact Decimal,
and then applies the same frozen v0.6 Decimal verifier. It receives no gold
object, task metadata, normalized payload, or renderer layout metadata.
"""

from __future__ import annotations

import re
from decimal import Decimal

from .schema import ChangeOrder, ContractContext, PayApplication, SOVLine, Verdict
from .v06_oracle import verify_v06
from .v06_render import decode_packet

NUM = r"(-?\d[\d,]*\.\d{2}|-?\d[\d,]*)"


def fnum(x: str) -> float:
    return float(Decimal(x.replace(",", "")))


def _find(pat: str, lines: list[str]) -> re.Match | None:
    for line in lines:
        m = re.search(pat, line)
        if m:
            return m
    return None


def parse_packet_text(pages: list[list[str]]) -> tuple[PayApplication, ContractContext, list[str]]:
    """Parse the OCR lines into the v0.6 evidence object.

    Returns partial objects plus parse errors. Missing required structure is
    not repaired or guessed; it is reported and the caller scores a parse miss.
    """
    errors: list[str] = []
    if len(pages) != 5:
        return PayApplication(completed_stored=0, less_retainage=0, prior_payments=0, current_due=0), ContractContext(contract_sum=0, retainage_pct=0, prior_cumulative={}), ["page_count"]
    g702, g703, cop, priorp, waiver = pages

    def money_line(lines, prefix, required=True):
        m = _find(rf"^{re.escape(prefix)}\s+{NUM}$", lines)
        if not m and required:
            errors.append(prefix)
            return 0.0
        return fnum(m.group(1)) if m else 0.0

    contract_sum = money_line(g702, "1 CONTRACT SUM")
    completed = money_line(g702, "2 COMPLETED+STORED")
    less_ret = money_line(g702, "4 LESS RETAINAGE")
    prior_payments = money_line(g702, "6 PRIOR PAYMENTS")
    current_due = money_line(g702, "8 CURRENT DUE")
    m = _find(r"^5 RETAINAGE RATE\s+(\d+\.\d{3})$", g702)
    if not m:
        errors.append("retainage_rate")
        retainage = 0.0
    else:
        retainage = float(Decimal(m.group(1)))

    lines: list[SOVLine] = []
    prior_cumulative: dict[str, float] = {}
    i = 0
    while i < len(g703):
        m = re.match(r"^L(\d\d)\s+(.+)$", g703[i])
        if not m:
            i += 1
            continue
        desc = m.group(2).strip()
        try:
            mc = re.match(rf"^C\s+{NUM}\s+PCT\s+(\d+\.\d{{3}})\s+PREV\s+{NUM}$", g703[i + 1])
            mt = re.match(rf"^THIS\s+{NUM}\s+CUM\s+{NUM}\s+BAL\s+{NUM}$", g703[i + 2])
            mp = True
        except IndexError:
            mc = mt = mp = None
        if not (mc and mt and mp):
            errors.append(f"line:{desc}")
            i += 1
            continue
        contract = fnum(mc.group(1))
        pct = float(Decimal(mc.group(2)))
        prev = fnum(mc.group(3))
        this = fnum(mt.group(1))
        cum = fnum(mt.group(2))
        bal = fnum(mt.group(3))
        lines.append(SOVLine(description=desc, contract_amount=contract,
                             percent_complete=pct, this_period=this,
                             cumulative=cum, balance=bal))
        prior_cumulative[desc] = prev
        i += 3
    if not lines:
        errors.append("no_sov_lines")

    orders: list[ChangeOrder] = []
    approved: dict[str, float] = {}
    applied: dict[str, float] = {}
    for line in cop:
        ma = re.match(rf"^(CO-\d+)\s+APPROVED\s+{NUM}$", line)
        mb = re.match(rf"^(CO-\d+)\s+APPLIED\s+{NUM}$", line)
        if ma:
            approved[ma.group(1)] = fnum(ma.group(2))
        if mb:
            applied[mb.group(1)] = fnum(mb.group(2))
    # Prefer the evidence page, but the current application also prints the
    # applied amounts; fill missing applied values from page 1.
    for line in g702:
        mb = re.match(rf"^(CO-\d+)\s+APPLIED\s+{NUM}$", line)
        if mb and mb.group(1) not in applied:
            applied[mb.group(1)] = fnum(mb.group(2))
    for number in sorted(set(approved) | set(applied)):
        orders.append(ChangeOrder(number=number,
                                  approved_amount=approved.get(number, 0.0),
                                  applied_amount=applied.get(number, 0.0)))

    certified = money_line(priorp, "CERTIFIED TOTAL", required=False)
    # Per-line certificate values override the G703 PREV column when present.
    j = 0
    while j < len(priorp):
        m = re.match(r"^LINE\s+(.+)$", priorp[j])
        if m and j + 1 < len(priorp):
            mv = re.match(rf"^CERTIFIED PRIOR\s+{NUM}$", priorp[j + 1])
            if mv:
                desc = m.group(1).strip()
                # Prior page descriptions can wrap only at the frozen clip;
                # match the SOV description exactly when possible, otherwise
                # keep the printed key. The generator prints full short names.
                prior_cumulative[desc] = fnum(mv.group(1))
                j += 2
                continue
        j += 1
    waiver_amount = money_line(waiver, "WAIVER AMOUNT", required=False)

    payapp = PayApplication(lines=lines, completed_stored=completed,
                            less_retainage=less_ret, prior_payments=prior_payments,
                            current_due=current_due)
    ctx = ContractContext(contract_sum=contract_sum, retainage_pct=retainage,
                          prior_cumulative=prior_cumulative, change_orders=orders,
                          waiver_amount=waiver_amount,
                          prior_payment_certified=certified)
    return payapp, ctx, errors


def template_ocr_decimal_predict(pngs: list[bytes]) -> tuple[Verdict | None, dict]:
    """Image-only deterministic comparator prediction for one packet."""
    decoded = decode_packet(pngs)
    page_lines = [p["lines"] for p in decoded["pages"]]
    payapp, ctx, errors = parse_packet_text(page_lines)
    if errors:
        return None, {"parse_errors": errors, "ocr": decoded}
    result = verify_v06(payapp, ctx)
    if not result.valid:
        return None, {"parse_errors": result.invalid_reasons, "ocr": decoded}
    return result.verdict, {"parse_errors": [], "ocr": decoded}


def single_page_g702_decimal_predict(png: bytes) -> tuple[Verdict | None, dict]:
    """Reconciliation-manipulation ablation: only the G702 page is visible.

    It can check only summary arithmetic/retainage and has no access to the
    cross-document evidence needed for the rest of the taxonomy. This control
    separates single-page perception/arithmetic from packet reconciliation.
    """
    from .schema import ContractContext, PayApplication
    from .v06_oracle import dec_retention, cents
    from .v06_render import decode_page
    from decimal import Decimal
    dec = decode_page(png)
    lines = dec["lines"]
    def val(prefix):
        m = _find(rf"^{re.escape(prefix)}\s+{NUM}$", lines)
        return fnum(m.group(1)) if m else None
    completed = val("2 COMPLETED+STORED")
    less_ret = val("4 LESS RETAINAGE")
    prior = val("6 PRIOR PAYMENTS")
    due = val("8 CURRENT DUE")
    m = _find(r"^5 RETAINAGE RATE\s+(\d+\.\d{3})$", lines)
    rate = float(Decimal(m.group(1))) if m else None
    if any(x is None for x in (completed, less_ret, prior, due, rate)):
        return None, {"parse_errors": ["g702_required_field"], "ocr": dec}
    exceptions = []
    from .schema import Exception_, ExceptionType, Severity
    if abs(less_ret - float(dec_retention(completed, rate))) > 0.005:
        exceptions.append(Exception_(type=ExceptionType.RETAINAGE_ERROR, severity=Severity.MEDIUM,
                                     line="G702 (4)", observed=str(less_ret), corrected=str(dec_retention(completed, rate)),
                                     citation="G702", correction="restate retainage"))
    exp_due = round(completed - less_ret - prior, 2)
    if abs(due - exp_due) > 0.005:
        exceptions.append(Exception_(type=ExceptionType.PRIOR_PAYMENT_ERROR, severity=Severity.MEDIUM,
                                     line="G702 (8)", observed=str(due), corrected=str(exp_due),
                                     citation="G702", correction="restate current due"))
    return Verdict(verdict="FLAG" if exceptions else "PASS", exceptions=exceptions), {"parse_errors": [], "ocr": dec}
