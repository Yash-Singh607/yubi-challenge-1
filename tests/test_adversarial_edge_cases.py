"""Adversarial and extreme boundary condition tests."""

from datetime import date
import pytest

from bond_engine.models import (
    BondType,
    CurvePoint,
    DayCountConvention,
    MarketSnapshot,
    StubType,
    TermSheet,
)
from bond_engine.pricer import price_bond


def test_negative_rates_and_distressed_spreads():
    neg_market = MarketSnapshot(
        as_of_date=date(2026, 12, 3),
        curve_type="ZERO",
        compounding_frequency=0,
        points=[
            CurvePoint(tenor_years=0.5, rate=-0.015),
            CurvePoint(tenor_years=2.0, rate=-0.010),
            CurvePoint(tenor_years=10.0, rate=-0.002),
        ],
    )
    bond = TermSheet(
        bond_id="NEG-BOND",
        issue_date=date(2025, 12, 1),
        maturity_date=date(2031, 12, 1),
        coupon_rate=0.01,
        frequency=2,
    )
    res = price_bond(bond, neg_market)
    assert res.dirty_price > 105.0
    assert res.ytm is not None and res.ytm < 0.0

    # Distressed market-quoted price (30 cents on the dollar)
    distressed = bond.model_copy(update={"market_clean_price": 30.0})
    d_res = price_bond(distressed, neg_market)
    assert d_res.ytm is not None and d_res.ytm > 0.25


def test_one_day_to_maturity_and_long_50y_bond():
    market = MarketSnapshot(
        as_of_date=date(2026, 12, 3),
        curve_type="ZERO",
        compounding_frequency=0,
        points=[
            CurvePoint(tenor_years=0.25, rate=0.045),
            CurvePoint(tenor_years=10.0, rate=0.05),
            CurvePoint(tenor_years=50.0, rate=0.055),
        ],
    )
    # 1-day to maturity with 0 settlement lag
    short_b = TermSheet(
        bond_id="1D-BOND",
        issue_date=date(2025, 12, 4),
        maturity_date=date(2026, 12, 4),
        coupon_rate=0.05,
        frequency=2,
        settlement_days=0,
    )
    s_res = price_bond(short_b, market)
    assert s_res.dirty_price > 100.0
    assert s_res.cash_flows_count == 1

    # 50-year ultra-long bond with LONG_FRONT stub
    long_b = TermSheet(
        bond_id="50Y-LONG",
        issue_date=date(2026, 9, 10),
        maturity_date=date(2076, 12, 15),
        coupon_rate=0.055,
        frequency=2,
        stub_type=StubType.LONG_FRONT,
        day_count=DayCountConvention.ACT_ACT_ICMA,
    )
    l_res = price_bond(long_b, market)
    assert l_res.cash_flows_count == 100
    assert l_res.modified_duration > 12.0
    assert l_res.convexity > 150.0


def test_invalid_term_sheet_rejected():
    with pytest.raises(ValueError):
        TermSheet(
            bond_id="BAD-MAT",
            issue_date=date(2026, 5, 1),
            maturity_date=date(2026, 5, 1),
        )
    with pytest.raises(ValueError):
        TermSheet(
            bond_id="BAD-AMORT",
            bond_type=BondType.AMORTIZING,
            issue_date=date(2026, 1, 1),
            maturity_date=date(2029, 1, 1),
            amortization_schedule=[{"period_index": 1, "principal_fraction": 0.4}],
        )
