"""Tests for price elasticity of demand, order-book clearing, and proceeds optimization."""

from datetime import date
import pytest

from bond_engine.curves import YieldCurve
from bond_engine.elasticity import analyze_demand_clearing
from bond_engine.models import (
    CurvePoint,
    DemandBook,
    DemandPoint,
    MarketSnapshot,
    TermSheet,
)


def _market_and_bond() -> tuple[MarketSnapshot, TermSheet]:
    market = MarketSnapshot(
        as_of_date=date(2026, 12, 3),
        curve_type="ZERO",
        compounding_frequency=0,
        points=[
            CurvePoint(tenor_years=0.5, rate=0.045),
            CurvePoint(tenor_years=5.0, rate=0.050),
            CurvePoint(tenor_years=10.0, rate=0.052),
        ],
    )
    bond = TermSheet(
        bond_id="ELAST-BOND",
        issue_date=date(2026, 6, 15),
        maturity_date=date(2031, 6, 15),
        coupon_rate=0.055,
        frequency=2,
    )
    return market, bond


def test_constant_elasticity_exact_analytical_recovery():
    market, bond = _market_and_bond()
    eps = 4.5
    book = DemandBook(
        issue_id="CE-TEST",
        bond=bond,
        target_issue_amount=1_000_000.0,
        min_price=80.0,
        max_price=120.0,
        model_type="CONSTANT_ELASTICITY",
        base_quantity=1_500_000.0,
        reference_price=100.0,
        elasticity_epsilon=eps,
    )
    res = analyze_demand_clearing(book, market)
    expected_p = 100.0 * ((1_000_000.0 / 1_500_000.0) ** (-1.0 / eps))
    assert res.clearing_price == pytest.approx(expected_p, abs=1e-8)
    assert res.point_price_elasticity == pytest.approx(-eps, abs=1e-10)
    assert res.yield_elasticity > 0.0
    assert res.allocated_quantity == pytest.approx(1_000_000.0, abs=1e-6)
    assert res.max_proceeds >= res.gross_proceeds - 1e-6


def test_logistic_demand_clearing_and_monotone_elasticity():
    market, bond = _market_and_bond()
    yc = YieldCurve.from_market_snapshot(market)
    book_low_target = DemandBook(
        issue_id="LOG-LOW",
        bond=bond,
        target_issue_amount=800_000.0,
        model_type="LOGISTIC",
        base_quantity=1_200_000.0,
        reference_price=100.0,
        logistic_steepness=0.5,
    )
    book_high_target = book_low_target.model_copy(update={"target_issue_amount": 1_800_000.0})
    r_low = analyze_demand_clearing(book_low_target, market, yc)
    r_high = analyze_demand_clearing(book_high_target, market, yc)

    # Higher issuance supply requires lower clearing price (law of demand)
    assert r_low.clearing_price > r_high.clearing_price
    assert r_low.point_price_elasticity < 0.0
    assert r_high.point_price_elasticity < 0.0


def test_order_book_mixed_price_and_yield_bids():
    market, bond = _market_and_bond()
    book = DemandBook(
        issue_id="OB-MIX",
        bond=bond,
        target_issue_amount=2_000_000.0,
        min_price=85.0,
        max_price=115.0,
        model_type="ORDER_BOOK",
        orders=[
            DemandPoint(price=102.0, quantity=800_000.0),
            DemandPoint(price=100.5, quantity=900_000.0),
            DemandPoint(yield_rate=0.056, quantity=1_200_000.0),
            DemandPoint(price=96.0, quantity=1_500_000.0),
        ],
    )
    res = analyze_demand_clearing(book, market)
    assert res.allocated_quantity == pytest.approx(2_000_000.0)
    assert res.bid_to_cover_ratio >= 1.0
    assert res.clearing_yield is not None
    assert res.point_price_elasticity <= 0.0
