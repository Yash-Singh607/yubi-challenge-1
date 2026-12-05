"""Deterministic cash-flow schedule generation, amortization, and accrued interest."""

from __future__ import annotations

from datetime import date
from typing import TYPE_CHECKING, Optional

from bond_engine.calendar import add_months, adjust_date, is_end_of_month, shift_business_days
from bond_engine.daycount import year_fraction
from bond_engine.models import BondType, CashFlow, StubType, TermSheet

if TYPE_CHECKING:
    from bond_engine.curves import YieldCurve


def generate_unadjusted_schedule(term: TermSheet) -> list[tuple[date, date]]:
    """Build contiguous unadjusted `(accrual_start, accrual_end)` periods."""
    start = term.dated_date or term.issue_date
    maturity = term.maturity_date

    if term.frequency == 0 or term.bond_type == BondType.ZERO_COUPON:
        return [(start, maturity)]

    months_step = 12 // term.frequency
    if 12 % term.frequency != 0:
        raise ValueError(f"Unsupported coupon frequency {term.frequency}; must divide 12")

    # Explicit stub overrides when provided in the term sheet
    if term.first_coupon_date or term.penultimate_coupon_date:
        dates: list[date] = [start]
        anchor = term.first_coupon_date or start
        if anchor > start and anchor < maturity:
            dates.append(anchor)
        end_regular = term.penultimate_coupon_date or maturity
        k = 1
        preserve_eom = term.end_of_month and is_end_of_month(maturity)
        while True:
            nxt = add_months(anchor, k * months_step, preserve_eom=preserve_eom)
            if nxt >= end_regular:
                break
            if nxt > dates[-1]:
                dates.append(nxt)
            k += 1
        if end_regular > dates[-1] and end_regular < maturity:
            dates.append(end_regular)
        if maturity > dates[-1]:
            dates.append(maturity)
        return [(dates[i], dates[i + 1]) for i in range(len(dates) - 1)]

    if term.stub_type in (StubType.SHORT_FRONT, StubType.LONG_FRONT):
        preserve_eom = term.end_of_month and is_end_of_month(maturity)
        rev_dates = [maturity]
        k = 1
        while True:
            prev = add_months(maturity, -k * months_step, preserve_eom=preserve_eom)
            if prev <= start:
                break
            rev_dates.append(prev)
            k += 1
        rev_dates.append(start)
        dates = list(reversed(rev_dates))
        if (
            term.stub_type == StubType.LONG_FRONT
            and len(dates) >= 3
            and dates[1] < add_months(dates[0], months_step, preserve_eom=preserve_eom)
        ):
            dates.pop(1)
        return [(dates[i], dates[i + 1]) for i in range(len(dates) - 1)]

    # SHORT_BACK or LONG_BACK: roll forward from start
    preserve_eom = term.end_of_month and is_end_of_month(start)
    dates = [start]
    k = 1
    while True:
        nxt = add_months(start, k * months_step, preserve_eom=preserve_eom)
        if nxt >= maturity:
            break
        dates.append(nxt)
        k += 1
    dates.append(maturity)
    if (
        term.stub_type == StubType.LONG_BACK
        and len(dates) >= 3
        and dates[-1] < add_months(dates[-2], months_step, preserve_eom=preserve_eom)
    ):
        dates.pop(-2)
    return [(dates[i], dates[i + 1]) for i in range(len(dates) - 1)]


def _coupon_rate_for_period(
    term: TermSheet,
    accrual_start: date,
    accrual_end: date,
    settlement_date: date,
    curve: Optional["YieldCurve"],
) -> float:
    if term.bond_type == BondType.ZERO_COUPON or term.frequency == 0:
        return 0.0

    if term.bond_type == BondType.STEP_UP and term.step_schedule:
        ordered = sorted(term.step_schedule, key=lambda s: s.effective_date)
        rate = term.coupon_rate
        for step in ordered:
            if step.effective_date <= accrual_start:
                rate = step.coupon_rate
            else:
                break
        return rate

    if term.bond_type == BondType.FLOATING:
        spread = term.floating_spread_bps / 10_000.0
        if (
            term.index_fixing_rate is not None
            and accrual_start <= settlement_date < accrual_end
        ):
            raw_rate = term.index_fixing_rate + spread
        elif curve is not None:
            raw_rate = curve.forward_rate(accrual_start, accrual_end, term.day_count) + spread
        else:
            raw_rate = term.coupon_rate + spread
        if term.floating_floor is not None:
            raw_rate = max(raw_rate, term.floating_floor)
        if term.floating_cap is not None:
            raw_rate = min(raw_rate, term.floating_cap)
        return raw_rate

    return term.coupon_rate


def _build_principal_schedule(
    term: TermSheet,
    periods: list[tuple[date, date, date]],
) -> list[float]:
    n = len(periods)
    if n == 0:
        return []
    face = term.face_value

    if term.amortization_schedule:
        repayments = [0.0] * n
        for entry in term.amortization_schedule:
            amt = face * entry.principal_fraction
            if entry.period_index is not None:
                idx = min(max(entry.period_index - 1, 0), n - 1)
                repayments[idx] += amt
            elif entry.payment_date is not None:
                idx = min(
                    range(n),
                    key=lambda i: abs((periods[i][2] - entry.payment_date).days),
                )
                repayments[idx] += amt
            else:
                repayments[-1] += amt
        # Exact principal conservation adjustment on final non-zero payment
        diff = face - sum(repayments)
        repayments[-1] += diff
        return repayments

    if term.equal_amortization or term.bond_type == BondType.AMORTIZING:
        each = round(face / n, 10)
        repayments = [each] * n
        repayments[-1] = face - sum(repayments[:-1])
        return repayments

    repayments = [0.0] * n
    repayments[-1] = face
    return repayments


def quasi_ref_period(
    term: TermSheet,
    period_index: int,
    n_periods: int,
    a_start: date,
    a_end: date,
) -> tuple[date, date]:
    """Return the ICMA quasi-coupon `(ref_start, ref_end)` for period `period_index` (1-based)."""
    if term.frequency <= 0 or term.bond_type == BondType.ZERO_COUPON:
        return a_start, a_end
    months_step = 12 // term.frequency
    if period_index == 1:
        preserve = term.end_of_month and is_end_of_month(a_end)
        q_start = add_months(a_end, -months_step, preserve_eom=preserve)
        if q_start != a_start:
            return q_start, a_end
    if period_index == n_periods and n_periods > 1:
        preserve = term.end_of_month and is_end_of_month(a_start)
        q_end = add_months(a_start, months_step, preserve_eom=preserve)
        if q_end != a_end:
            return a_start, q_end
    return a_start, a_end


def _compute_cash_flow_tuples(
    term: TermSheet,
    settlement_date: date,
    curve: Optional["YieldCurve"] = None,
) -> tuple[list[tuple[int, date, date, date, float, float, float, float, float, float, bool]], float]:
    """Core schedule computation returning raw tuples to avoid Pydantic overhead in batch mode."""
    unadj_periods = generate_unadjusted_schedule(term)
    periods_with_pay: list[tuple[date, date, date]] = [
        (
            a_start,
            a_end,
            adjust_date(a_end, term.business_day_convention, term.calendar),
        )
        for a_start, a_end in unadj_periods
    ]
    principal_repayments = _build_principal_schedule(term, periods_with_pay)

    notional_running = term.face_value
    raw_flows: list[tuple[int, date, date, date, float, float, float, float, float, float, bool]] = []
    accrued_interest = 0.0
    n_periods = len(periods_with_pay)
    freq_for_dc = term.frequency if term.frequency > 0 else 1

    for idx, ((a_start, a_end, pay_date), principal_amt) in enumerate(
        zip(periods_with_pay, principal_repayments), start=1
    ):
        is_mat = idx == n_periods
        ref_start, ref_end = quasi_ref_period(term, idx, n_periods, a_start, a_end)
        alpha = year_fraction(
            a_start,
            a_end,
            term.day_count,
            ref_start=ref_start,
            ref_end=ref_end,
            frequency=freq_for_dc,
            is_maturity_end=is_mat,
        )
        c_rate = _coupon_rate_for_period(term, a_start, a_end, settlement_date, curve)
        coupon_amt = notional_running * c_rate * alpha

        is_ex_div = False
        if a_start < settlement_date < pay_date and term.bond_type != BondType.ZERO_COUPON:
            if term.ex_dividend_days > 0:
                ex_cutoff = shift_business_days(pay_date, -term.ex_dividend_days, term.calendar)
                if settlement_date >= ex_cutoff:
                    is_ex_div = True
            if is_ex_div:
                rem_alpha = year_fraction(
                    settlement_date,
                    a_end,
                    term.day_count,
                    ref_start=ref_start,
                    ref_end=ref_end,
                    frequency=freq_for_dc,
                    is_maturity_end=is_mat,
                )
                accrued_interest = -notional_running * c_rate * rem_alpha
            else:
                acc_end = min(settlement_date, a_end)
                acc_alpha = year_fraction(
                    a_start,
                    acc_end,
                    term.day_count,
                    ref_start=ref_start,
                    ref_end=ref_end,
                    frequency=freq_for_dc,
                    is_maturity_end=is_mat,
                )
                accrued_interest = notional_running * c_rate * acc_alpha

        effective_coupon = 0.0 if is_ex_div else coupon_amt
        total_amt = effective_coupon + principal_amt

        if pay_date > settlement_date:
            raw_flows.append(
                (
                    idx,
                    a_start,
                    a_end,
                    pay_date,
                    alpha,
                    c_rate,
                    notional_running,
                    effective_coupon,
                    principal_amt,
                    total_amt,
                    is_ex_div,
                )
            )
        notional_running = max(0.0, notional_running - principal_amt)

    return raw_flows, accrued_interest


def build_cash_flows(
    term: TermSheet,
    settlement_date: date,
    curve: Optional["YieldCurve"] = None,
) -> tuple[list[CashFlow], float]:
    """Generate full cash-flow schedule from `settlement_date` and compute accrued interest.

    Returns `(future_cash_flows, accrued_interest)`.
    """
    raw_flows, accrued_interest = _compute_cash_flow_tuples(term, settlement_date, curve)
    all_flows = [
        CashFlow(
            period_index=idx,
            accrual_start=a_start,
            accrual_end=a_end,
            payment_date=pay_date,
            accrual_fraction=alpha,
            coupon_rate=c_rate,
            notional_start=notional_running,
            coupon_amount=effective_coupon,
            principal_amount=principal_amt,
            total_amount=total_amt,
            is_ex_dividend=is_ex_div,
        )
        for (
            idx,
            a_start,
            a_end,
            pay_date,
            alpha,
            c_rate,
            notional_running,
            effective_coupon,
            principal_amt,
            total_amt,
            is_ex_div,
        ) in raw_flows
    ]
    return all_flows, accrued_interest


def build_cash_flows_arrays(
    term: TermSheet,
    settlement_date: date,
    as_of_date: date,
    curve: Optional["YieldCurve"] = None,
) -> tuple[list[float], list[float], list[float], float]:
    """Fast schedule extraction returning `(amounts, ytm_times, curve_times, accrued)` without Pydantic models."""
    raw_flows, accrued = _compute_cash_flow_tuples(term, settlement_date, curve)
    if not raw_flows:
        return [], [], [], accrued

    m = term.frequency if term.frequency > 0 else 2
    first = raw_flows[0]
    first_ref_start, first_ref_end = quasi_ref_period(
        term, first[0], first[0] + len(raw_flows) - 1, first[1], first[2]
    )
    t0 = year_fraction(
        settlement_date,
        first[2],
        term.day_count,
        ref_start=first_ref_start,
        ref_end=first_ref_end,
        frequency=m,
    )
    ytm_times = [max(1e-7, t0)]
    for row in raw_flows[1:]:
        dt_i = row[4] if row[4] > 0 else (1.0 / m)
        ytm_times.append(ytm_times[-1] + dt_i)

    amounts = [row[9] for row in raw_flows]
    curve_times = [max(1e-7, (row[3] - as_of_date).days / 365.0) for row in raw_flows]
    return amounts, ytm_times, curve_times, accrued
