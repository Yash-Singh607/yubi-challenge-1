"""Core financial & systems invariant verification tests."""

from datetime import date
import json
from pathlib import Path
import pytest

from bond_engine.cashflows import build_cash_flows
from bond_engine.curves import YieldCurve
from bond_engine.models import (
    BondType,
    DayCountConvention,
    MarketSnapshot,
    OptionScheduleEntry,
    TermSheet,
)
from bond_engine.pricer import _cash_flow_times, price_bond, pv_from_yield

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def _sample_market() -> MarketSnapshot:
    return MarketSnapshot.model_validate(
        json.loads((DATA_DIR / "sample_market.json").read_text(encoding="utf-8"))
    )


def test_invariant_clean_plus_accrued_equals_dirty():
    market = _sample_market()
    yc = YieldCurve.from_market_snapshot(market)
    bonds = [
        TermSheet.model_validate(b)
        for b in json.loads((DATA_DIR / "sample_bonds.json").read_text(encoding="utf-8"))[:50]
    ]
    for b in bonds:
        res = price_bond(b, market, yc)
        assert res.dirty_price == pytest.approx(res.clean_price + res.accrued_interest, abs=1e-10)
        assert res.dirty_price > 0.0


def test_invariant_price_yield_monotonicity_and_convexity():
    market = _sample_market()
    yc = YieldCurve.from_market_snapshot(market)
    bond = TermSheet(
        bond_id="MONO-BULLET",
        issue_date=date(2025, 11, 15),
        maturity_date=date(2035, 11, 15),
        coupon_rate=0.06,
        frequency=2,
        day_count=DayCountConvention.ACT_ACT_ICMA,
    )
    res = price_bond(bond, market, yc)
    flows, _ = build_cash_flows(bond, res.settlement_date, yc)
    amts = [f.total_amount for f in flows]
    times = _cash_flow_times(flows, res.settlement_date, bond.day_count, bond.frequency)

    # Round-trip parity: PV(ytm) == dirty_price
    assert res.ytm is not None
    assert pv_from_yield(amts, times, res.ytm, 2) == pytest.approx(res.dirty_price, abs=1e-8)

    # Monotonicity across yield grid and positive convexity
    grid_y = [-0.01, 0.0, 0.02, 0.05, 0.08, 0.15]
    prices = [pv_from_yield(amts, times, y, 2) for y in grid_y]
    assert all(prices[i] > prices[i + 1] for i in range(len(prices) - 1))
    assert res.convexity > 0.0
    assert res.modified_duration > 0.0
    assert res.dv01 > 0.0


def test_invariant_callable_putable_option_bounds():
    market = _sample_market()
    yc = YieldCurve.from_market_snapshot(market)
    base = dict(
        issue_date=date(2025, 6, 30),
        maturity_date=date(2032, 6, 30),
        coupon_rate=0.065,
        frequency=2,
        rating="AA",
    )
    bullet = TermSheet(bond_id="BULLET", bond_type=BondType.FIXED, **base)
    callable_b = TermSheet(
        bond_id="CALL",
        bond_type=BondType.CALLABLE,
        call_schedule=[
            OptionScheduleEntry(exercise_date=date(2028, 6, 30), strike_price=100.5),
            OptionScheduleEntry(exercise_date=date(2030, 6, 30), strike_price=100.0),
        ],
        **base,
    )
    putable_b = TermSheet(
        bond_id="PUT",
        bond_type=BondType.PUTABLE,
        put_schedule=[
            OptionScheduleEntry(exercise_date=date(2028, 6, 30), strike_price=99.5),
            OptionScheduleEntry(exercise_date=date(2030, 6, 30), strike_price=100.0),
        ],
        **base,
    )
    p_bullet = price_bond(bullet, market, yc).dirty_price
    p_call = price_bond(callable_b, market, yc).dirty_price
    p_put = price_bond(putable_b, market, yc).dirty_price

    assert p_call <= p_bullet + 1e-8
    assert p_put >= p_bullet - 1e-8


def test_invariant_amortizing_principal_conservation():
    market = _sample_market()
    yc = YieldCurve.from_market_snapshot(market)
    bond = TermSheet(
        bond_id="AMORT-CONSERVE",
        bond_type=BondType.AMORTIZING,
        face_value=250.0,
        issue_date=date(2026, 12, 1),
        maturity_date=date(2030, 12, 1),
        coupon_rate=0.065,
        frequency=4,
        equal_amortization=True,
    )
    flows, _ = build_cash_flows(bond, date(2026, 12, 7), yc)
    assert sum(f.principal_amount for f in flows) == pytest.approx(250.0, abs=1e-10)


def test_invariant_determinism_across_repeated_evaluations():
    market = _sample_market()
    yc = YieldCurve.from_market_snapshot(market)
    bonds = [
        TermSheet.model_validate(b)
        for b in json.loads((DATA_DIR / "sample_bonds.json").read_text(encoding="utf-8"))[:20]
    ]
    run1 = [price_bond(b, market, yc).model_dump() for b in bonds]
    run2 = [price_bond(b, market, yc).model_dump() for b in bonds]
    assert run1 == run2
