"""Tests for cash-flow schedules, bootstrapping, par-bond parity, and complex bond structures."""

from datetime import date
import pytest

from bond_engine.cashflows import build_cash_flows
from bond_engine.curves import YieldCurve
from bond_engine.models import (
    BondType,
    BusinessDayConvention,
    CalendarName,
    CurvePoint,
    DayCountConvention,
    InterpolationMethod,
    MarketSnapshot,
    StepCouponEntry,
    StubType,
    TermSheet,
)
from bond_engine.pricer import price_bond


def _flat_market(rate: float = 0.05, as_of: date = date(2026, 5, 15)) -> MarketSnapshot:
    return MarketSnapshot(
        as_of_date=as_of,
        curve_type="ZERO",
        compounding_frequency=0,
        interpolation=InterpolationMethod.LINEAR_ZERO,
        points=[
            CurvePoint(tenor_years=0.25, rate=rate),
            CurvePoint(tenor_years=1.0, rate=rate),
            CurvePoint(tenor_years=5.0, rate=rate),
            CurvePoint(tenor_years=10.0, rate=rate),
            CurvePoint(tenor_years=30.0, rate=rate),
        ],
    )


def test_par_bond_exact_identity():
    # Continuous zero rate r corresponding to semi-annual par yield y=0.06: r = 2*ln(1+0.03)
    import math
    y = 0.06
    r_cont = 2.0 * math.log(1.0 + y / 2.0)
    market = _flat_market(rate=r_cont, as_of=date(2026, 5, 15))
    bond = TermSheet(
        bond_id="PAR-TEST",
        issue_date=date(2026, 5, 15),
        maturity_date=date(2031, 5, 15),
        coupon_rate=y,
        frequency=2,
        day_count=DayCountConvention.ACT_ACT_ICMA,
        business_day_convention=BusinessDayConvention.UNADJUSTED,
        calendar=CalendarName.WEEKENDS_ONLY,
        settlement_days=0,
    )
    res = price_bond(bond, market)
    assert res.accrued_interest == pytest.approx(0.0, abs=1e-12)
    assert res.ytm == pytest.approx(y, abs=1e-4)
    assert abs(res.clean_price - 100.0) < 0.03
    assert res.dirty_price == pytest.approx(res.clean_price + res.accrued_interest, abs=1e-12)

    # Exact Street-convention par-bond identity under YTM discounting: coupon == y => P == 100.0 to 1e-12
    from bond_engine.pricer import _cash_flow_times, pv_from_yield
    flows, _ = build_cash_flows(bond, res.settlement_date)
    times = _cash_flow_times(flows, res.settlement_date, bond.day_count, bond.frequency)
    assert pv_from_yield([f.total_amount for f in flows], times, y, 2) == pytest.approx(100.0, abs=1e-12)


def test_par_bootstrap_recovers_input_par_yields():
    par_pts = [
        CurvePoint(tenor_years=0.5, rate=0.045),
        CurvePoint(tenor_years=1.0, rate=0.047),
        CurvePoint(tenor_years=2.0, rate=0.049),
        CurvePoint(tenor_years=5.0, rate=0.051),
        CurvePoint(tenor_years=10.0, rate=0.053),
        CurvePoint(tenor_years=30.0, rate=0.055),
    ]
    market = MarketSnapshot(
        as_of_date=date(2026, 12, 3),
        curve_type="PAR",
        compounding_frequency=2,
        interpolation=InterpolationMethod.MONOTONE_CUBIC,
        points=par_pts,
    )
    yc = YieldCurve.from_market_snapshot(market)
    for pt in par_pts:
        assert yc.par_yield(pt.tenor_years, frequency=2) == pytest.approx(pt.rate, abs=1e-5)


def test_step_up_frn_amortizing_and_ex_dividend():
    market = _flat_market(0.05, as_of=date(2026, 6, 1))
    yc = YieldCurve.from_market_snapshot(market)

    # Step-up
    step_bond = TermSheet(
        bond_id="STEP",
        bond_type=BondType.STEP_UP,
        issue_date=date(2026, 1, 15),
        maturity_date=date(2030, 1, 15),
        coupon_rate=0.04,
        frequency=2,
        step_schedule=[
            StepCouponEntry(effective_date=date(2026, 1, 15), coupon_rate=0.04),
            StepCouponEntry(effective_date=date(2028, 1, 15), coupon_rate=0.07),
        ],
    )
    flows, _ = build_cash_flows(step_bond, date(2026, 6, 3), yc)
    rates = [f.coupon_rate for f in flows]
    assert min(rates) == pytest.approx(0.04) and max(rates) == pytest.approx(0.07)

    # FRN floor/cap enforcement
    frn = TermSheet(
        bond_id="FRN",
        bond_type=BondType.FLOATING,
        issue_date=date(2026, 1, 15),
        maturity_date=date(2029, 1, 15),
        frequency=4,
        floating_spread_bps=250.0,
        floating_floor=0.04,
        floating_cap=0.07,
    )
    frn_flows, _ = build_cash_flows(frn, date(2026, 6, 3), yc)
    assert all(0.04 - 1e-12 <= f.coupon_rate <= 0.07 + 1e-12 for f in frn_flows)

    # Ex-dividend produces negative accrued interest and zero next coupon
    ex_bond = TermSheet(
        bond_id="EXDIV",
        issue_date=date(2026, 1, 15),
        maturity_date=date(2029, 1, 15),
        coupon_rate=0.06,
        frequency=2,
        ex_dividend_days=10,
        calendar=CalendarName.WEEKENDS_ONLY,
    )
    ex_flows, ex_accrued = build_cash_flows(ex_bond, date(2026, 7, 10), yc)
    assert ex_accrued < 0.0
    assert ex_flows[0].is_ex_dividend is True
    assert ex_flows[0].coupon_amount == 0.0


def test_nss_curve_fitting():
    market = MarketSnapshot(
        as_of_date=date(2026, 12, 3),
        curve_type="PAR",
        compounding_frequency=2,
        interpolation=InterpolationMethod.NELSON_SIEGEL_SVENSSON,
        points=[
            CurvePoint(tenor_years=0.25, rate=0.043),
            CurvePoint(tenor_years=0.5, rate=0.045),
            CurvePoint(tenor_years=1.0, rate=0.047),
            CurvePoint(tenor_years=2.0, rate=0.0485),
            CurvePoint(tenor_years=5.0, rate=0.049),
            CurvePoint(tenor_years=10.0, rate=0.051),
            CurvePoint(tenor_years=30.0, rate=0.054),
        ],
    )
    yc = YieldCurve.from_market_snapshot(market)
    assert yc.nss_params is not None
    assert 0.03 <= yc.zero_rate(5.0) <= 0.07


def test_icma_short_and_long_front_stubs():
    """Verify ICMA Rule 251 scales short and long front stub coupons relative to quasi-coupon periods."""
    base_kwargs = dict(
        issue_date=date(2026, 3, 15),
        maturity_date=date(2029, 1, 15),
        coupon_rate=0.06,
        frequency=2,
        day_count=DayCountConvention.ACT_ACT_ICMA,
        business_day_convention=BusinessDayConvention.UNADJUSTED,
        calendar=CalendarName.WEEKENDS_ONLY,
    )
    short_bond = TermSheet(bond_id="STUB-SHORT", stub_type=StubType.SHORT_FRONT, **base_kwargs)
    long_bond = TermSheet(bond_id="STUB-LONG", stub_type=StubType.LONG_FRONT, **base_kwargs)

    short_flows, _ = build_cash_flows(short_bond, date(2026, 3, 15))
    long_flows, _ = build_cash_flows(long_bond, date(2026, 3, 15))

    # Regular semi-annual coupon on 100 face at 6% is 3.00; 4-month short stub ~2.0, 10-month long stub ~5.0
    assert 1.8 < short_flows[0].coupon_amount < 2.2
    assert 4.8 < long_flows[0].coupon_amount < 5.2
    assert short_flows[0].coupon_amount < 3.0 < long_flows[0].coupon_amount
