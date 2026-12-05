"""Unit and edge-case tests for calendars, business-day rolling, and day-count conventions."""

from datetime import date
import pytest

from bond_engine.calendar import add_months, adjust_date, is_business_day, shift_business_days
from bond_engine.daycount import year_fraction
from bond_engine.models import BusinessDayConvention, CalendarName, DayCountConvention


def test_leap_year_and_eom_preservation():
    d = date(2024, 2, 29)
    assert add_months(d, 12, preserve_eom=True) == date(2025, 2, 28)
    assert add_months(date(2025, 2, 28), 12, preserve_eom=True) == date(2026, 2, 28)
    assert add_months(date(2024, 2, 29), 48, preserve_eom=True) == date(2028, 2, 29)
    assert add_months(date(2026, 1, 31), 1, preserve_eom=True) == date(2026, 2, 28)


def test_modified_following_month_boundary_rollback():
    # 2026-10-31 is Saturday; Following would roll into Nov (2026-11-02), so Modified Following rolls back to Fri Oct 30
    d = date(2026, 10, 31)
    assert adjust_date(d, BusinessDayConvention.FOLLOWING, CalendarName.WEEKENDS_ONLY) == date(2026, 11, 2)
    assert adjust_date(d, BusinessDayConvention.MODIFIED_FOLLOWING, CalendarName.WEEKENDS_ONLY) == date(2026, 10, 30)


def test_calendar_holidays_us_target_india():
    assert not is_business_day(date(2026, 7, 3), CalendarName.US_NYSE)  # Jul 4 Sat observed Fri Jul 3
    assert not is_business_day(date(2026, 4, 3), CalendarName.US_NYSE)  # Good Friday 2026
    assert not is_business_day(date(2026, 4, 6), CalendarName.TARGET)   # Easter Monday 2026
    assert not is_business_day(date(2026, 1, 26), CalendarName.INDIA_FIMMDA)
    assert not is_business_day(date(2026, 10, 2), CalendarName.INDIA_FIMMDA)
    assert shift_business_days(date(2026, 12, 3), 2, CalendarName.US_NYSE) == date(2026, 12, 7)


@pytest.mark.parametrize(
    "dc",
    [
        DayCountConvention.ACT_360,
        DayCountConvention.ACT_365F,
        DayCountConvention.ACT_ACT_ISDA,
    ],
)
def test_day_count_additivity_across_leap_boundary(dc: DayCountConvention):
    d1 = date(2023, 11, 15)
    mid = date(2024, 2, 29)
    d2 = date(2024, 6, 15)
    assert year_fraction(d1, d2, dc) == pytest.approx(
        year_fraction(d1, mid, dc) + year_fraction(mid, d2, dc), abs=1e-12
    )


def test_act_act_icma_regular_and_stub():
    ref_s, ref_e = date(2026, 5, 15), date(2026, 11, 15)
    assert year_fraction(ref_s, ref_e, DayCountConvention.ACT_ACT_ICMA, ref_s, ref_e, frequency=2) == pytest.approx(0.5, abs=1e-12)
    mid = date(2026, 8, 15)
    f1 = year_fraction(ref_s, mid, DayCountConvention.ACT_ACT_ICMA, ref_s, ref_e, frequency=2)
    f2 = year_fraction(mid, ref_e, DayCountConvention.ACT_ACT_ICMA, ref_s, ref_e, frequency=2)
    assert f1 + f2 == pytest.approx(0.5, abs=1e-12)


def test_thirty_360_variants():
    assert year_fraction(date(2026, 1, 31), date(2026, 3, 31), DayCountConvention.THIRTY_360_US) == pytest.approx(60 / 360.0)
    assert year_fraction(date(2024, 2, 29), date(2024, 3, 31), DayCountConvention.THIRTY_360_US) == pytest.approx(30 / 360.0)
    assert year_fraction(date(2024, 2, 29), date(2024, 3, 31), DayCountConvention.THIRTY_E_360) == pytest.approx(31 / 360.0)
    assert year_fraction(date(2024, 2, 29), date(2024, 3, 31), DayCountConvention.THIRTY_E_360_ISDA) == pytest.approx(30 / 360.0)
