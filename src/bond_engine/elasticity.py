"""Price elasticity of demand modeling, order-book aggregation, and auction clearing optimization."""

from __future__ import annotations

import math
from datetime import date
from typing import Callable, Optional

import numpy as np
from scipy.optimize import brentq

from bond_engine.calendar import shift_business_days
from bond_engine.cashflows import build_cash_flows
from bond_engine.curves import YieldCurve
from bond_engine.models import ClearingResult, DemandBook, MarketSnapshot
from bond_engine.pricer import _cash_flow_times, pv_from_yield, solve_ytm


def _build_demand_fn(
    book: DemandBook,
    amounts: list[float],
    ytm_times: list[float],
    comp_freq: int,
    accrued: float,
) -> tuple[Callable[[float], float], Callable[[float], float]]:
    """Return `(discrete_or_exact_Q(P), smooth_Q(P))` demand functions."""
    if book.model_type == "CONSTANT_ELASTICITY":
        q0 = book.base_quantity
        p0 = book.reference_price
        eps = book.elasticity_epsilon

        def q_const(p: float) -> float:
            return q0 * ((max(1e-6, p) / p0) ** (-eps))

        return q_const, q_const

    if book.model_type == "LOGISTIC":
        q_max = 2.0 * book.base_quantity
        p0 = book.reference_price
        k = book.logistic_steepness

        def q_log(p: float) -> float:
            arg = max(-50.0, min(50.0, k * (p - p0)))
            return q_max / (1.0 + math.exp(arg))

        return q_log, q_log

    # ORDER_BOOK: convert yield-quoted bids into clean prices deterministically
    bid_pairs: list[tuple[float, float]] = []
    for pt in book.orders:
        if pt.price is not None:
            bid_pairs.append((pt.price, pt.quantity))
        elif pt.yield_rate is not None:
            dirty = pv_from_yield(amounts, ytm_times, pt.yield_rate, comp_freq)
            bid_pairs.append((max(1e-4, dirty - accrued), pt.quantity))

    if not bid_pairs:
        return (lambda _p: 0.0), (lambda _p: 0.0)

    # Sort bids descending by limit price and compute cumulative demand step function
    bid_pairs.sort(key=lambda x: x[0], reverse=True)
    agg_prices: list[float] = []
    agg_cum_q: list[float] = []
    running = 0.0
    for p, q in bid_pairs:
        running += q
        if agg_prices and abs(agg_prices[-1] - p) < 1e-9:
            agg_cum_q[-1] = running
        else:
            agg_prices.append(p)
            agg_cum_q.append(running)

    # For numpy interpolation, sort ascending by price (cumulative demand is decreasing in price)
    asc_prices = np.array(list(reversed(agg_prices)), dtype=np.float64)
    asc_cum_q = np.array(list(reversed(agg_cum_q)), dtype=np.float64)

    def q_step(p: float) -> float:
        total = 0.0
        for bp, bq in zip(agg_prices, agg_cum_q):
            if bp >= p - 1e-12:
                total = bq
            else:
                break
        return total

    def q_smooth(p: float) -> float:
        if len(asc_prices) == 1:
            return float(asc_cum_q[0]) if p <= asc_prices[0] else 0.0
        if p <= asc_prices[0]:
            return float(asc_cum_q[0])
        if p >= asc_prices[-1]:
            return 0.0
        return float(np.interp(p, asc_prices, asc_cum_q))

    return q_step, q_smooth


def analyze_demand_clearing(
    book: DemandBook,
    market: MarketSnapshot,
    curve: Optional[YieldCurve] = None,
) -> ClearingResult:
    """Compute clearing price/yield, point/arc elasticity, yield elasticity, and optimal proceeds."""
    yc = curve or YieldCurve.from_market_snapshot(market)
    settlement_date: date = shift_business_days(market.as_of_date, book.bond.settlement_days, book.bond.calendar)
    flows, accrued = build_cash_flows(book.bond, settlement_date, yc)
    amounts = [cf.total_amount for cf in flows]
    ytm_times = _cash_flow_times(flows, settlement_date, book.bond.day_count, book.bond.frequency)
    comp_freq = book.bond.frequency if book.bond.frequency > 0 else 2

    q_exact, q_smooth = _build_demand_fn(book, amounts, ytm_times, comp_freq, accrued)

    lo_p = book.min_price
    hi_p = book.max_price
    target = book.target_issue_amount

    # Find highest clearing price P* where Q(P*) >= target
    if book.model_type == "CONSTANT_ELASTICITY":
        raw_p = book.reference_price * ((target / book.base_quantity) ** (-1.0 / book.elasticity_epsilon))
        clearing_price = min(hi_p, max(lo_p, raw_p))
    elif book.model_type == "LOGISTIC":
        q_lo = q_exact(lo_p)
        q_hi = q_exact(hi_p)
        if q_hi >= target:
            clearing_price = hi_p
        elif q_lo <= target:
            clearing_price = lo_p
        else:
            clearing_price = float(brentq(lambda p: q_exact(p) - target, lo_p, hi_p, xtol=1e-9))
    else:
        # ORDER_BOOK: highest price where cumulative bid volume >= target
        grid = sorted(
            {pt.price if pt.price is not None else max(1e-4, pv_from_yield(amounts, ytm_times, pt.yield_rate or 0.05, comp_freq) - accrued) for pt in book.orders},
            reverse=True,
        )
        clearing_price = lo_p
        matched = False
        for gp in grid:
            if lo_p <= gp <= hi_p and q_exact(gp) >= target - 1e-9:
                clearing_price = gp
                matched = True
                break
        if not matched and grid:
            # Undersubscribed: clear at lowest eligible bid within [lo_p, hi_p]
            eligible = [gp for gp in grid if lo_p <= gp <= hi_p]
            clearing_price = min(eligible) if eligible else lo_p

    q_at_clear = q_exact(clearing_price)
    allocated = min(target, q_at_clear)
    bid_to_cover = q_at_clear / target
    gross_proceeds = allocated * (clearing_price / 100.0)

    clearing_yield = solve_ytm(
        clearing_price + accrued,
        amounts,
        ytm_times,
        comp_freq,
        initial_guess=max(0.01, book.bond.coupon_rate),
    )

    # Point elasticity: E_d = (P / Q) * (dQ / dP)
    if book.model_type == "CONSTANT_ELASTICITY":
        point_elast = -book.elasticity_epsilon
    elif book.model_type == "LOGISTIC":
        arg = max(-50.0, min(50.0, book.logistic_steepness * (clearing_price - book.reference_price)))
        exp_arg = math.exp(arg)
        point_elast = -book.logistic_steepness * clearing_price * (exp_arg / (1.0 + exp_arg))
    else:
        dp = max(0.05, clearing_price * 0.005)
        q_up = q_smooth(min(hi_p, clearing_price + dp))
        q_dn = q_smooth(max(lo_p, clearing_price - dp))
        q_mid = max(1e-9, q_smooth(clearing_price))
        span = min(hi_p, clearing_price + dp) - max(lo_p, clearing_price - dp)
        dq_dp = (q_up - q_dn) / max(1e-9, span)
        point_elast = (clearing_price / q_mid) * dq_dp

    # Arc elasticity over +/- 1% price perturbation
    p_lo_arc = max(lo_p, clearing_price * 0.99)
    p_hi_arc = min(hi_p, clearing_price * 1.01)
    q1 = q_smooth(p_lo_arc)
    q2 = q_smooth(p_hi_arc)
    if q1 + q2 > 1e-9 and p_hi_arc > p_lo_arc:
        pct_dq = (q2 - q1) / (0.5 * (q1 + q2))
        pct_dp = (p_hi_arc - p_lo_arc) / (0.5 * (p_lo_arc + p_hi_arc))
        arc_elast = pct_dq / pct_dp
    else:
        arc_elast = 0.0

    # Yield elasticity of demand: E_y = (y / Q) * (dQ / dy) = -E_d * (y / P) * (dP / dy)
    # Using local modified duration D_mod: (1/P)(dP/dy) = -D_mod => E_y = -E_d * D_mod * y
    if clearing_yield is not None:
        p_y_up = pv_from_yield(amounts, ytm_times, clearing_yield + 0.0001, comp_freq) - accrued
        p_y_dn = pv_from_yield(amounts, ytm_times, clearing_yield - 0.0001, comp_freq) - accrued
        dp_dy = (p_y_up - p_y_dn) / 0.0002
        yield_elast = point_elast * (clearing_yield / max(1e-9, clearing_price)) * dp_dy
    else:
        yield_elast = 0.0

    # Proceeds-maximizing price search over [lo_p, hi_p]
    p_grid = np.linspace(lo_p, hi_p, 401)
    best_p = clearing_price
    best_proc = gross_proceeds
    for pg in p_grid:
        pf = float(pg)
        alloc_g = min(target, q_exact(pf))
        proc_g = alloc_g * (pf / 100.0)
        if proc_g > best_proc:
            best_proc = proc_g
            best_p = pf

    return ClearingResult(
        issue_id=book.issue_id,
        model_type=book.model_type,
        target_issue_amount=target,
        clearing_price=clearing_price,
        clearing_yield=clearing_yield,
        allocated_quantity=allocated,
        bid_to_cover_ratio=bid_to_cover,
        gross_proceeds=gross_proceeds,
        point_price_elasticity=point_elast,
        arc_price_elasticity=arc_elast,
        yield_elasticity=yield_elast,
        proceeds_maximizing_price=best_p,
        max_proceeds=best_proc,
    )
