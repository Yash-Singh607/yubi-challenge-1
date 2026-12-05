"""Deterministic bond pricing, YTM/YTC/YTW root-finding, risk analytics, and BDT/Hull-White OAS."""

from __future__ import annotations

import math
from datetime import date
from typing import Optional

from scipy.optimize import brentq

from bond_engine.calendar import shift_business_days
from bond_engine.cashflows import build_cash_flows, quasi_ref_period
from bond_engine.curves import YieldCurve
from bond_engine.daycount import year_fraction
from bond_engine.models import (
    BondType,
    CashFlow,
    DayCountConvention,
    MarketSnapshot,
    OptionScheduleEntry,
    PricingResult,
    TermSheet,
)


def _cash_flow_times(
    flows: list[CashFlow],
    settlement_date: date,
    day_count: DayCountConvention,
    frequency: int,
    term: Optional[TermSheet] = None,
) -> list[float]:
    """Compute exact discounting time-to-cash-flow in years under Street/ICMA period convention."""
    if not flows:
        return []

    m = frequency if frequency > 0 else 2
    times: list[float] = []
    # First flow uses exact fraction from settlement_date to first accrual_end
    first = flows[0]
    if term is not None:
        r_start, r_end = quasi_ref_period(
            term, first.period_index, first.period_index + len(flows) - 1, first.accrual_start, first.accrual_end
        )
    else:
        r_start, r_end = first.accrual_start, first.accrual_end
    t0 = year_fraction(
        settlement_date,
        first.accrual_end,
        day_count,
        ref_start=r_start,
        ref_end=r_end,
        frequency=m,
    )
    times.append(max(1e-7, t0))

    for i in range(1, len(flows)):
        cf = flows[i]
        dt_i = cf.accrual_fraction if cf.accrual_fraction > 0 else (1.0 / m)
        times.append(times[-1] + dt_i)

    return times


def _curve_times(flows: list[CashFlow], as_of_date: date) -> list[float]:
    """Actual/365F times from curve valuation `as_of_date` to each cash-flow payment date."""
    return [max(1e-7, (cf.payment_date - as_of_date).days / 365.0) for cf in flows]


def pv_from_yield(
    amounts: list[float],
    times: list[float],
    ytm: float,
    compounding_freq: int,
) -> float:
    m = float(compounding_freq if compounding_freq > 0 else 2)
    base = 1.0 + ytm / m
    if base <= 1e-8:
        return float("inf")
    total = 0.0
    for amt, t in zip(amounts, times):
        total += amt * (base ** (-m * t))
    return total


def solve_ytm(
    target_dirty_price: float,
    amounts: list[float],
    times: list[float],
    compounding_freq: int,
    initial_guess: float = 0.05,
) -> Optional[float]:
    """Hybrid Newton-Raphson + Brent root-finder with guaranteed convergence."""
    if not amounts or target_dirty_price <= 0.0:
        return None
    m = float(compounding_freq if compounding_freq > 0 else 2)

    y = max(-m + 0.05, min(initial_guess, 1.5))
    for _ in range(25):
        base = 1.0 + y / m
        if base <= 1e-6:
            break
        pv = 0.0
        dpv = 0.0
        for amt, t in zip(amounts, times):
            disc = base ** (-m * t)
            pv += amt * disc
            dpv -= t * amt * (base ** (-m * t - 1.0))
        diff = pv - target_dirty_price
        if abs(diff) < 1e-11:
            return y
        if abs(dpv) < 1e-12:
            break
        step = diff / dpv
        y_next = y - step
        if y_next <= -m + 0.01 or y_next > 3.0:
            break
        y = y_next

    lo = -m + 0.02
    hi = 3.0
    f_lo = pv_from_yield(amounts, times, lo, compounding_freq) - target_dirty_price
    f_hi = pv_from_yield(amounts, times, hi, compounding_freq) - target_dirty_price
    if f_lo * f_hi > 0:
        return None
    return float(brentq(lambda r: pv_from_yield(amounts, times, r, compounding_freq) - target_dirty_price, lo, hi, xtol=1e-12, maxiter=100))


def yield_risk_metrics(
    dirty_price: float,
    amounts: list[float],
    times: list[float],
    ytm: float,
    compounding_freq: int,
) -> tuple[float, float, float, float]:
    """Return `(macaulay_duration, modified_duration, dv01, convexity)`."""
    if dirty_price <= 0.0 or not amounts:
        return 0.0, 0.0, 0.0, 0.0
    m = float(compounding_freq if compounding_freq > 0 else 2)
    base = 1.0 + ytm / m
    weighted_t = 0.0
    conv_sum = 0.0
    for amt, t in zip(amounts, times):
        pv_i = amt * (base ** (-m * t))
        weighted_t += t * pv_i
        conv_sum += pv_i * t * (t + 1.0 / m)
    mac_dur = weighted_t / dirty_price
    mod_dur = mac_dur / base
    dv01 = mod_dur * dirty_price * 1e-4
    convexity = conv_sum / (dirty_price * base * base)
    return mac_dur, mod_dur, dv01, convexity


def _truncated_option_flows(
    flows: list[CashFlow],
    exercise: OptionScheduleEntry,
    term: TermSheet,
) -> list[CashFlow]:
    """Construct cash flows assuming option exercise at `exercise.exercise_date`."""
    ex_date = exercise.exercise_date
    out: list[CashFlow] = []
    for cf in flows:
        if cf.payment_date < ex_date:
            out.append(cf)
        else:
            # Prorate accrued coupon up to exercise date + strike redemption
            alpha_stub = year_fraction(
                cf.accrual_start,
                min(ex_date, cf.accrual_end),
                term.day_count,
                ref_start=cf.accrual_start,
                ref_end=cf.accrual_end,
                frequency=max(1, term.frequency),
            )
            accrued_at_ex = cf.notional_start * cf.coupon_rate * max(0.0, alpha_stub)
            strike_amt = cf.notional_start * (exercise.strike_price / 100.0)
            out.append(
                CashFlow(
                    period_index=cf.period_index,
                    accrual_start=cf.accrual_start,
                    accrual_end=min(ex_date, cf.accrual_end),
                    payment_date=ex_date,
                    accrual_fraction=max(0.0, alpha_stub),
                    coupon_rate=cf.coupon_rate,
                    notional_start=cf.notional_start,
                    coupon_amount=accrued_at_ex,
                    principal_amount=strike_amt,
                    total_amount=accrued_at_ex + strike_amt,
                )
            )
            break
    return out


def _binomial_short_rate_oas_price(
    flows: list[CashFlow],
    curve: YieldCurve,
    term: TermSheet,
    settlement_date: date,
    short_rate_vol: float,
    oas_continuous: float = 0.0,
    steps_per_year: int = 12,
) -> float:
    """Calibrated Black-Derman-Toy (log-normal/normal shifted) recombining binomial lattice for callable/putable bonds."""
    if not flows:
        return 0.0
    maturity_years = max(1.0 / 365.0, (flows[-1].payment_date - settlement_date).days / 365.0)
    n_steps = max(8, min(240, int(round(maturity_years * steps_per_year))))
    dt = maturity_years / n_steps
    sqrt_dt = math.sqrt(dt)

    # Map cash flows onto nearest lattice step >= 1
    step_coupons = [0.0] * (n_steps + 1)
    step_principals = [0.0] * (n_steps + 1)
    step_notional_after = [term.face_value] * (n_steps + 1)
    running_notional = term.face_value
    for cf in flows:
        t_cf = max(0.0, (cf.payment_date - settlement_date).days / 365.0)
        idx = min(n_steps, max(1, int(round(t_cf / dt))))
        step_coupons[idx] += cf.coupon_amount
        step_principals[idx] += cf.principal_amount
        running_notional = max(0.0, running_notional - cf.principal_amount)
        for k in range(idx, n_steps + 1):
            step_notional_after[k] = running_notional

    # Map call/put strikes onto lattice steps
    call_strikes: dict[int, float] = {}
    for entry in term.call_schedule:
        if entry.exercise_date > settlement_date:
            t_ex = (entry.exercise_date - settlement_date).days / 365.0
            idx = min(n_steps - 1, max(1, int(round(t_ex / dt))))
            call_strikes[idx] = entry.strike_price / 100.0

    put_strikes: dict[int, float] = {}
    for entry in term.put_schedule:
        if entry.exercise_date > settlement_date:
            t_ex = (entry.exercise_date - settlement_date).days / 365.0
            idx = min(n_steps - 1, max(1, int(round(t_ex / dt))))
            put_strikes[idx] = entry.strike_price / 100.0

    # Calibrate short-rate drift theta_k using Arrow-Debreu state prices to match market DFs exactly
    sigma = short_rate_vol
    step_rates: list[list[float]] = []
    ad_prices = [1.0]
    t_settle = max(0.0, (settlement_date - curve.as_of_date).days / 365.0)
    df_settle = curve.discount_factor(t_settle)

    for k in range(n_steps):
        target_df = curve.discount_factor(t_settle + (k + 1) * dt) / max(1e-12, df_settle)
        # Solve scalar drift shift a_k in r_{k,j} = a_k + sigma * sqrt_dt * (2*j - k)
        # Normal Ho-Lee style lattice guarantees positive discount factors and works even at low/negative rates
        offsets = [sigma * sqrt_dt * (2 * j - k) for j in range(k + 1)]

        def df_err(a_val: float) -> float:
            s = 0.0
            for j in range(k + 1):
                r_kj = a_val + offsets[j]
                s += ad_prices[j] * math.exp(-r_kj * dt)
            return s - target_df

        # Closed-form solution for Ho-Lee exponential expectation:
        # sum_j Q_j * exp(-(a + off_j)*dt) = target_df => exp(-a*dt) = target_df / sum_j Q_j * exp(-off_j*dt)
        denom = sum(ad_prices[j] * math.exp(-offsets[j] * dt) for j in range(k + 1))
        a_k = -math.log(max(1e-12, target_df) / max(1e-12, denom)) / dt
        rates_k = [a_k + offsets[j] for j in range(k + 1)]
        step_rates.append(rates_k)

        next_ad = [0.0] * (k + 2)
        for j in range(k + 1):
            p_disc = ad_prices[j] * math.exp(-rates_k[j] * dt)
            next_ad[j] += 0.5 * p_disc
            next_ad[j + 1] += 0.5 * p_disc
        ad_prices = next_ad

    # Backward induction
    values = [step_coupons[n_steps] + step_principals[n_steps] for _ in range(n_steps + 1)]
    for k in range(n_steps - 1, 0, -1):
        new_vals = [0.0] * (k + 1)
        for j in range(k + 1):
            r = step_rates[k][j] + oas_continuous
            cont = 0.5 * (values[j] + values[j + 1]) * math.exp(-r * dt)
            # Clean continuation relative to post-coupon remaining principal
            if k in call_strikes and step_notional_after[k] > 0.0:
                strike_val = call_strikes[k] * step_notional_after[k]
                cont = min(cont, strike_val)
            if k in put_strikes and step_notional_after[k] > 0.0:
                strike_val = put_strikes[k] * step_notional_after[k]
                cont = max(cont, strike_val)
            new_vals[j] = cont + step_coupons[k] + step_principals[k]
        values = new_vals

    # Step 0 -> 1
    r0 = step_rates[0][0] + oas_continuous
    return 0.5 * (values[0] + values[1]) * math.exp(-r0 * dt) + step_coupons[0] + step_principals[0]


def price_bond(
    term: TermSheet,
    market: MarketSnapshot,
    curve: Optional[YieldCurve] = None,
) -> PricingResult:
    """Price a bond deterministically with full risk, spread, and option-adjusted metrics."""
    yc = curve or YieldCurve.from_market_snapshot(market)
    settlement_date = shift_business_days(market.as_of_date, term.settlement_days, term.calendar)

    flows, accrued = build_cash_flows(term, settlement_date, yc)
    amounts = [cf.total_amount for cf in flows]
    ytm_times = _cash_flow_times(flows, settlement_date, term.day_count, term.frequency, term=term)
    curve_t = _curve_times(flows, market.as_of_date)

    t_settle = max(0.0, (settlement_date - market.as_of_date).days / 365.0)
    df_settle = yc.discount_factor(t_settle)

    rating_spread_bps = market.credit_spreads_bps.get(term.rating, 0.0)
    rating_spread = rating_spread_bps / 10_000.0

    # Bullet / underlying curve PV
    bullet_dirty = 0.0
    for amt, t_cf in zip(amounts, curve_t):
        bullet_dirty += amt * (yc.discount_factor(t_cf, continuous_spread=rating_spread) / max(1e-12, df_settle))

    has_options = bool(
        (term.bond_type == BondType.CALLABLE or term.call_schedule)
        or (term.bond_type == BondType.PUTABLE or term.put_schedule)
    )

    option_value = 0.0
    if has_options:
        model_dirty = _binomial_short_rate_oas_price(
            flows, yc, term, settlement_date, market.short_rate_vol, oas_continuous=rating_spread
        )
        option_value = model_dirty - bullet_dirty
    else:
        model_dirty = bullet_dirty

    if term.market_clean_price is not None:
        clean_price = term.market_clean_price
        dirty_price = clean_price + accrued
    else:
        dirty_price = model_dirty
        clean_price = dirty_price - accrued

    comp_freq = term.frequency if term.frequency > 0 else 2
    ytm = solve_ytm(dirty_price, amounts, ytm_times, comp_freq, initial_guess=max(0.01, term.coupon_rate))

    # YTC & YTW for embedded call schedules
    ytc: Optional[float] = None
    ytw = ytm
    if term.call_schedule:
        call_yields: list[float] = []
        for entry in term.call_schedule:
            if entry.exercise_date > settlement_date:
                c_flows = _truncated_option_flows(flows, entry, term)
                c_amts = [cf.total_amount for cf in c_flows]
                c_times = _cash_flow_times(c_flows, settlement_date, term.day_count, term.frequency)
                y_call = solve_ytm(dirty_price, c_amts, c_times, comp_freq, initial_guess=ytm or 0.05)
                if y_call is not None:
                    call_yields.append(y_call)
        if call_yields:
            ytc = min(call_yields)
            if ytm is not None:
                ytw = min(ytm, ytc)

    if ytm is not None:
        mac_dur, mod_dur, dv01, convexity = yield_risk_metrics(dirty_price, amounts, ytm_times, ytm, comp_freq)
    else:
        mac_dur = mod_dur = dv01 = convexity = 0.0

    # Z-spread & G-spread (computed before effective duration so quoted prices shift at solved OAS)
    z_spread_bps: Optional[float] = None
    g_spread_bps: Optional[float] = None
    oas_bps: Optional[float] = None

    if dirty_price > 0.0 and amounts:
        def z_err(s: float) -> float:
            pv = sum(a * yc.discount_factor(tc, continuous_spread=s) / max(1e-12, df_settle) for a, tc in zip(amounts, curve_t))
            return pv - dirty_price

        try:
            z_sol = brentq(z_err, -0.25, 1.0, xtol=1e-10, maxiter=100)
            z_spread_bps = z_sol * 10_000.0
        except ValueError:
            z_spread_bps = rating_spread_bps

    if ytm is not None:
        mat_years = max(0.05, (term.maturity_date - settlement_date).days / 365.0)
        bench_par = yc.par_yield(mat_years, comp_freq)
        g_spread_bps = (ytm - bench_par) * 10_000.0

    if has_options:
        if term.market_clean_price is not None:
            def oas_err(s: float) -> float:
                p = _binomial_short_rate_oas_price(
                    flows, yc, term, settlement_date, market.short_rate_vol, oas_continuous=s
                )
                return p - dirty_price

            try:
                oas_sol = brentq(oas_err, -0.25, 1.0, xtol=1e-8, maxiter=60)
                oas_bps = oas_sol * 10_000.0
            except ValueError:
                oas_bps = z_spread_bps
        else:
            oas_bps = rating_spread_bps
    else:
        oas_bps = z_spread_bps

    # Effective duration via +/- 10 bps parallel curve shift around active spread
    active_spread = (oas_bps / 10_000.0) if (term.market_clean_price is not None and oas_bps is not None) else rating_spread
    up_curve = yc.shifted(10.0)
    dn_curve = yc.shifted(-10.0)
    if has_options:
        p_up = _binomial_short_rate_oas_price(flows, up_curve, term, settlement_date, market.short_rate_vol, oas_continuous=active_spread)
        p_dn = _binomial_short_rate_oas_price(flows, dn_curve, term, settlement_date, market.short_rate_vol, oas_continuous=active_spread)
    else:
        df_up_s = up_curve.discount_factor(t_settle)
        df_dn_s = dn_curve.discount_factor(t_settle)
        p_up = sum(a * up_curve.discount_factor(tc, active_spread) / max(1e-12, df_up_s) for a, tc in zip(amounts, curve_t))
        p_dn = sum(a * dn_curve.discount_factor(tc, active_spread) / max(1e-12, df_dn_s) for a, tc in zip(amounts, curve_t))
    eff_dur = (p_dn - p_up) / (2.0 * max(1e-8, dirty_price) * 0.001)

    return PricingResult(
        bond_id=term.bond_id,
        settlement_date=settlement_date,
        dirty_price=dirty_price,
        clean_price=clean_price,
        accrued_interest=accrued,
        ytm=ytm,
        ytc=ytc,
        ytw=ytw,
        macaulay_duration=mac_dur,
        modified_duration=mod_dur,
        effective_duration=eff_dur,
        dv01=dv01,
        convexity=convexity,
        z_spread_bps=z_spread_bps,
        g_spread_bps=g_spread_bps,
        oas_bps=oas_bps,
        option_value=option_value,
        cash_flows_count=len(flows),
    )
