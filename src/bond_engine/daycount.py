"""Deterministic financial day-count fraction implementations."""

from __future__ import annotations

from datetime import date
from typing import Optional

from bond_engine.calendar import add_months, days_in_month, is_leap_year
from bond_engine.models import DayCountConvention


def year_fraction(
    start: date,
    end: date,
    convention: DayCountConvention,
    ref_start: Optional[date] = None,
    ref_end: Optional[date] = None,
    frequency: int = 2,
    is_maturity_end: bool = False,
) -> float:
    """Compute exact year fraction between `start` and `end` under `convention`."""
    if end == start:
        return 0.0
    if end < start:
        return -year_fraction(
            end,
            start,
            convention,
            ref_start=ref_start,
            ref_end=ref_end,
            frequency=frequency,
            is_maturity_end=is_maturity_end,
        )

    if convention == DayCountConvention.ACT_360:
        return (end - start).days / 360.0

    if convention == DayCountConvention.ACT_365F:
        return (end - start).days / 365.0

    if convention == DayCountConvention.ACT_ACT_ISDA:
        return _act_act_isda(start, end)

    if convention == DayCountConvention.ACT_ACT_ICMA:
        return _act_act_icma(start, end, ref_start=ref_start, ref_end=ref_end, frequency=frequency)

    if convention == DayCountConvention.THIRTY_360_US:
        return _thirty_360_us(start, end)

    if convention == DayCountConvention.THIRTY_E_360:
        return _thirty_e_360(start, end)

    if convention == DayCountConvention.THIRTY_E_360_ISDA:
        return _thirty_e_360_isda(start, end, is_maturity_end=is_maturity_end)

    raise ValueError(f"Unsupported day-count convention: {convention}")


def _act_act_isda(start: date, end: date) -> float:
    if start.year == end.year:
        denom = 366.0 if is_leap_year(start.year) else 365.0
        return (end - start).days / denom

    total = 0.0
    first_year_end = date(start.year + 1, 1, 1)
    total += (first_year_end - start).days / (366.0 if is_leap_year(start.year) else 365.0)

    for yr in range(start.year + 1, end.year):
        total += 1.0  # Full calendar year divides by its exact day count

    last_year_start = date(end.year, 1, 1)
    total += (end - last_year_start).days / (366.0 if is_leap_year(end.year) else 365.0)
    return total


def _act_act_icma(
    start: date,
    end: date,
    ref_start: Optional[date],
    ref_end: Optional[date],
    frequency: int,
) -> float:
    if frequency <= 0:
        return _act_act_isda(start, end)

    r_start = ref_start or start
    r_end = ref_end or end
    if r_end <= r_start:
        return _act_act_isda(start, end)

    months_step = max(1, 12 // frequency)

    # Regular or sub-period fully contained inside [r_start, r_end]
    if start >= r_start and end <= r_end:
        denom_days = (r_end - r_start).days
        if denom_days <= int(366.0 / frequency * 1.2):
            return (end - start).days / (frequency * denom_days)

    # Irregular / long / multi-period calculation via quasi-coupon periods
    total = 0.0
    curr_start = r_start
    # Rewind if start precedes r_start
    while curr_start > start:
        curr_start = add_months(curr_start, -months_step, preserve_eom=True)

    while curr_start < end:
        curr_end = add_months(curr_start, months_step, preserve_eom=True)
        ov_start = max(start, curr_start)
        ov_end = min(end, curr_end)
        if ov_end > ov_start:
            period_days = (curr_end - curr_start).days
            total += (ov_end - ov_start).days / (frequency * period_days)
        curr_start = curr_end
    return total


def _thirty_360_us(start: date, end: date) -> float:
    d1, m1, y1 = start.day, start.month, start.year
    d2, m2, y2 = end.day, end.month, end.year

    if d1 == days_in_month(y1, m1) and m1 == 2:
        if d2 == days_in_month(y2, m2) and m2 == 2:
            d2 = 30
        d1 = 30

    if d1 == 31:
        d1 = 30
    if d2 == 31 and d1 == 30:
        d2 = 30

    return (360 * (y2 - y1) + 30 * (m2 - m1) + (d2 - d1)) / 360.0


def _thirty_e_360(start: date, end: date) -> float:
    d1 = 30 if start.day == 31 else start.day
    d2 = 30 if end.day == 31 else end.day
    return (360 * (end.year - start.year) + 30 * (end.month - start.month) + (d2 - d1)) / 360.0


def _thirty_e_360_isda(start: date, end: date, is_maturity_end: bool = False) -> float:
    d1 = 30 if start.day == days_in_month(start.year, start.month) else start.day
    d2 = end.day
    if d2 == days_in_month(end.year, end.month) and not (is_maturity_end and end.month == 2):
        d2 = 30
    return (360 * (end.year - start.year) + 30 * (end.month - start.month) + (d2 - d1)) / 360.0
