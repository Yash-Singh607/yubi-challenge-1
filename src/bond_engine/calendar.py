"""Deterministic calendar, holiday, end-of-month, and business-day rolling logic."""

from __future__ import annotations

from datetime import date, timedelta
from functools import lru_cache
from typing import Iterable, Optional

from bond_engine.models import BusinessDayConvention, CalendarName


def is_leap_year(year: int) -> bool:
    return year % 4 == 0 and (year % 100 != 0 or year % 400 == 0)


def days_in_month(year: int, month: int) -> int:
    if month in (1, 3, 5, 7, 8, 10, 12):
        return 31
    if month in (4, 6, 9, 11):
        return 30
    return 29 if is_leap_year(year) else 28


def is_end_of_month(d: date) -> bool:
    return d.day == days_in_month(d.year, d.month)


def add_months(d: date, months: int, preserve_eom: bool = True) -> date:
    """Add signed integer months to a date with deterministic EOM preservation."""
    total_months = (d.year * 12 + (d.month - 1)) + months
    year, month_zero = divmod(total_months, 12)
    month = month_zero + 1
    max_day = days_in_month(year, month)
    if preserve_eom and is_end_of_month(d):
        day = max_day
    else:
        day = min(d.day, max_day)
    return date(year, month, day)


@lru_cache(maxsize=256)
def _easter_sunday(year: int) -> date:
    """Meeus/Jones/Butcher Gregorian Easter algorithm."""
    a = year % 19
    b = year // 100
    c = year % 100
    d = b // 4
    e = b % 4
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i = c // 4
    k = c % 4
    l_val = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l_val) // 451
    month = (h + l_val - 7 * m + 114) // 31
    day = ((h + l_val - 7 * m + 114) % 31) + 1
    return date(year, month, day)


def _observed_us(d: date) -> date:
    if d.weekday() == 5:  # Saturday -> Friday
        return d - timedelta(days=1)
    if d.weekday() == 6:  # Sunday -> Monday
        return d + timedelta(days=1)
    return d


def _nth_weekday(year: int, month: int, weekday: int, n: int) -> date:
    first = date(year, month, 1)
    offset = (weekday - first.weekday()) % 7
    return first + timedelta(days=offset + 7 * (n - 1))


def _last_weekday(year: int, month: int, weekday: int) -> date:
    last = date(year, month, days_in_month(year, month))
    offset = (last.weekday() - weekday) % 7
    return last - timedelta(days=offset)


@lru_cache(maxsize=512)
def _year_holidays(calendar: CalendarName, year: int) -> frozenset[date]:
    if calendar == CalendarName.WEEKENDS_ONLY:
        return frozenset()

    easter = _easter_sunday(year)
    holidays: set[date] = set()

    if calendar == CalendarName.US_NYSE:
        holidays.update(
            {
                _observed_us(date(year, 1, 1)),   # New Year's Day
                _nth_weekday(year, 1, 0, 3),      # MLK Day
                _nth_weekday(year, 2, 0, 3),      # Presidents' Day
                easter - timedelta(days=2),       # Good Friday
                _last_weekday(year, 5, 0),        # Memorial Day
                _observed_us(date(year, 7, 4)),   # Independence Day
                _nth_weekday(year, 9, 0, 1),      # Labor Day
                _nth_weekday(year, 11, 3, 4),     # Thanksgiving
                _observed_us(date(year, 12, 25)), # Christmas
            }
        )
        if year >= 2021:
            holidays.add(_observed_us(date(year, 6, 19)))  # Juneteenth
    elif calendar == CalendarName.TARGET:
        holidays.update(
            {
                date(year, 1, 1),
                easter - timedelta(days=2),
                easter + timedelta(days=1),
                date(year, 5, 1),
                date(year, 12, 25),
                date(year, 12, 26),
            }
        )
    elif calendar == CalendarName.INDIA_FIMMDA:
        holidays.update(
            {
                date(year, 1, 26),                # Republic Day
                easter - timedelta(days=2),       # Good Friday
                date(year, 4, 14),                # Ambedkar Jayanti
                date(year, 5, 1),                 # Maharashtra Day
                date(year, 8, 15),                # Independence Day
                date(year, 10, 2),                # Gandhi Jayanti
                date(year, 12, 25),               # Christmas
            }
        )
    return frozenset(holidays)


def is_business_day(
    d: date,
    calendar: CalendarName = CalendarName.US_NYSE,
    extra_holidays: Optional[frozenset[date]] = None,
) -> bool:
    if d.weekday() >= 5:
        return False
    if d in _year_holidays(calendar, d.year):
        return False
    if extra_holidays and d in extra_holidays:
        return False
    return True


def adjust_date(
    d: date,
    convention: BusinessDayConvention,
    calendar: CalendarName = CalendarName.US_NYSE,
    extra_holidays: Optional[Iterable[date]] = None,
) -> date:
    if convention == BusinessDayConvention.UNADJUSTED:
        return d

    extra = frozenset(extra_holidays) if extra_holidays else None
    if is_business_day(d, calendar, extra):
        return d

    if convention in (BusinessDayConvention.FOLLOWING, BusinessDayConvention.MODIFIED_FOLLOWING):
        curr = d + timedelta(days=1)
        while not is_business_day(curr, calendar, extra):
            curr += timedelta(days=1)
        if convention == BusinessDayConvention.MODIFIED_FOLLOWING and curr.month != d.month:
            curr = d - timedelta(days=1)
            while not is_business_day(curr, calendar, extra):
                curr -= timedelta(days=1)
        return curr

    if convention in (BusinessDayConvention.PRECEDING, BusinessDayConvention.MODIFIED_PRECEDING):
        curr = d - timedelta(days=1)
        while not is_business_day(curr, calendar, extra):
            curr -= timedelta(days=1)
        if convention == BusinessDayConvention.MODIFIED_PRECEDING and curr.month != d.month:
            curr = d + timedelta(days=1)
            while not is_business_day(curr, calendar, extra):
                curr += timedelta(days=1)
        return curr

    raise ValueError(f"Unsupported business day convention: {convention}")


def shift_business_days(
    d: date,
    days: int,
    calendar: CalendarName = CalendarName.US_NYSE,
    extra_holidays: Optional[Iterable[date]] = None,
) -> date:
    """Advance or rewind by N business days."""
    extra = frozenset(extra_holidays) if extra_holidays else None
    if days == 0:
        return adjust_date(d, BusinessDayConvention.FOLLOWING, calendar, extra)
    step = 1 if days > 0 else -1
    remaining = abs(days)
    curr = d
    while remaining > 0:
        curr += timedelta(days=step)
        if is_business_day(curr, calendar, extra):
            remaining -= 1
    return curr
