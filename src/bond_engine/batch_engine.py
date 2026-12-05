"""Vectorized NumPy C-kernel for high-throughput deterministic batch bond pricing, YTM, and risk."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from bond_engine.calendar import shift_business_days
from bond_engine.cashflows import build_cash_flows_arrays
from bond_engine.curves import YieldCurve
from bond_engine.models import MarketSnapshot, TermSheet


@dataclass
class BatchInputs:
    n_bonds: int
    max_flows: int
    amounts_mat: np.ndarray      # (B, M)
    ytm_times_mat: np.ndarray    # (B, M)
    curve_times_mat: np.ndarray  # (B, M)
    freqs: np.ndarray            # (B,)
    accrued: np.ndarray          # (B,)
    spreads: np.ndarray          # (B,)
    df_settle: np.ndarray        # (B,)
    curve_tenors: np.ndarray     # (K,)
    curve_log_dfs: np.ndarray    # (K,)
    curve_zeros: np.ndarray      # (K,)


def prepare_batch(
    bonds: list[TermSheet],
    market: MarketSnapshot,
    curve: YieldCurve | None = None,
) -> BatchInputs:
    """Pack heterogeneous bond cash-flow schedules into dense 2D C-contiguous NumPy tensors."""
    yc = curve or YieldCurve.from_market_snapshot(market)
    n = len(bonds)

    parsed: list[tuple[list[float], list[float], list[float], float, float, float, float]] = []
    max_m = 1
    for term in bonds:
        settle = shift_business_days(market.as_of_date, term.settlement_days, term.calendar)
        amts, t_y, t_c, acc = build_cash_flows_arrays(term, settle, market.as_of_date, yc)
        max_m = max(max_m, len(amts))
        freq = float(term.frequency if term.frequency > 0 else 2)
        sp = market.credit_spreads_bps.get(term.rating, 0.0) / 10_000.0
        t_s = max(0.0, (settle - market.as_of_date).days / 365.0)
        df_s = max(1e-12, yc.discount_factor(t_s))
        parsed.append((amts, t_y, t_c, freq, acc, sp, df_s))

    amounts_mat = np.zeros((n, max_m), dtype=np.float64)
    ytm_times_mat = np.zeros((n, max_m), dtype=np.float64)
    curve_times_mat = np.zeros((n, max_m), dtype=np.float64)
    freqs = np.zeros(n, dtype=np.float64)
    accrued = np.zeros(n, dtype=np.float64)
    spreads = np.zeros(n, dtype=np.float64)
    df_settle = np.ones(n, dtype=np.float64)

    for i, (amts, t_y, t_c, freq, acc, sp, df_s) in enumerate(parsed):
        m_len = len(amts)
        if m_len > 0:
            amounts_mat[i, :m_len] = amts
            ytm_times_mat[i, :m_len] = t_y
            curve_times_mat[i, :m_len] = t_c
        freqs[i] = freq
        accrued[i] = acc
        spreads[i] = sp
        df_settle[i] = df_s

    if yc.interpolation.value == "LOG_LINEAR_DF":
        dense_t = yc.tenors.copy()
        dense_z = yc.zero_rates.copy()
        dense_log_df = yc.log_dfs.copy()
    else:
        grid = np.linspace(1.0 / 365.0, max(35.0, float(yc.tenors[-1])), 500)
        dense_t = np.unique(np.concatenate([yc.tenors, grid]))
        dense_z = np.array([yc.zero_rate(float(t)) for t in dense_t], dtype=np.float64)
        dense_log_df = -dense_z * dense_t

    return BatchInputs(
        n_bonds=n,
        max_flows=max_m,
        amounts_mat=amounts_mat,
        ytm_times_mat=ytm_times_mat,
        curve_times_mat=curve_times_mat,
        freqs=freqs,
        accrued=accrued,
        spreads=spreads,
        df_settle=df_settle,
        curve_tenors=dense_t,
        curve_log_dfs=dense_log_df,
        curve_zeros=dense_z,
    )


def _interp_dfs_vectorized(
    t_mat: np.ndarray,
    tenors: np.ndarray,
    log_dfs: np.ndarray,
    zeros: np.ndarray,
) -> np.ndarray:
    """Log-linear discount factor interpolation with exact short/long flat-zero extrapolation."""
    log_df_interp = np.interp(t_mat, tenors, log_dfs)
    lo_mask = t_mat < tenors[0]
    hi_mask = t_mat > tenors[-1]
    if np.any(lo_mask):
        log_df_interp[lo_mask] = -zeros[0] * t_mat[lo_mask]
    if np.any(hi_mask):
        log_df_interp[hi_mask] = -zeros[-1] * t_mat[hi_mask]
    return np.exp(log_df_interp)


def price_batch(batch: BatchInputs, parallel_shift_bps: float = 0.0) -> dict[str, np.ndarray]:
    """Price all bonds in `batch`, solve YTM via vectorized Newton-Raphson + bisection, and compute risk."""
    n = batch.n_bonds
    if n == 0:
        empty = np.zeros(0, dtype=np.float64)
        return {k: empty for k in ("dirty_price", "clean_price", "ytm", "modified_duration", "dv01", "convexity")}

    shift_cont = parallel_shift_bps / 10_000.0
    base_dfs = _interp_dfs_vectorized(
        batch.curve_times_mat,
        batch.curve_tenors,
        batch.curve_log_dfs,
        batch.curve_zeros,
    )
    spread_adj = np.exp(-(batch.spreads[:, None] + shift_cont) * batch.curve_times_mat)
    dirty = np.sum(batch.amounts_mat * base_dfs * spread_adj, axis=1) / batch.df_settle
    clean = dirty - batch.accrued

    # Vectorized Newton-Raphson YTM solver
    m = batch.freqs[:, None]
    y = np.full(n, 0.05, dtype=np.float64)
    active = dirty > 0.0

    for _ in range(25):
        if not np.any(active):
            break
        idx = np.flatnonzero(active)
        amts_a = batch.amounts_mat[idx]
        t_a = batch.ytm_times_mat[idx]
        m_a = m[idx]
        base_a = np.maximum(1e-6, 1.0 + y[idx, None] / m_a)
        disc_a = np.power(base_a, -m_a * t_a)
        pv_a = np.sum(amts_a * disc_a, axis=1)
        diff_a = pv_a - dirty[idx]

        done_local = np.abs(diff_a) < 1e-10
        if np.all(done_local):
            active[idx] = False
            break

        dpv_a = -np.sum(t_a * amts_a * (disc_a / base_a), axis=1)
        step_ok = (~done_local) & (np.abs(dpv_a) > 1e-12)
        y_cand = y[idx[step_ok]] - diff_a[step_ok] / dpv_a[step_ok]
        in_bounds = (y_cand > -batch.freqs[idx[step_ok]] + 0.01) & (y_cand <= 3.0)

        valid_global = idx[step_ok][in_bounds]
        y[valid_global] = y_cand[in_bounds]
        active[idx[done_local]] = False
        # Stop Newton for out-of-bounds indices so bisection handles them cleanly
        active[idx[step_ok][~in_bounds]] = False

    # Vectorized bisection fallback for any bonds that did not converge via Newton
    base_all = np.maximum(1e-6, 1.0 + y[:, None] / m)
    pv_check = np.sum(batch.amounts_mat * np.power(base_all, -m * batch.ytm_times_mat), axis=1)
    fallback_idx = np.flatnonzero((dirty > 0.0) & (np.abs(pv_check - dirty) > 1e-8))
    if fallback_idx.size > 0:
        lo = -batch.freqs[fallback_idx] + 0.02
        hi = np.full(fallback_idx.size, 2.5, dtype=np.float64)
        amts_f = batch.amounts_mat[fallback_idx]
        t_f = batch.ytm_times_mat[fallback_idx]
        m_f = m[fallback_idx]
        target_f = dirty[fallback_idx]
        for _ in range(55):
            mid = 0.5 * (lo + hi)
            base_m = np.maximum(1e-6, 1.0 + mid[:, None] / m_f)
            f_mid = np.sum(amts_f * np.power(base_m, -m_f * t_f), axis=1)
            too_high = f_mid > target_f
            lo = np.where(too_high, mid, lo)
            hi = np.where(too_high, hi, mid)
        y[fallback_idx] = 0.5 * (lo + hi)

    # Vectorized analytical Duration, DV01, and Convexity
    base_final = np.maximum(1e-6, 1.0 + y[:, None] / m)
    pvs = batch.amounts_mat * np.power(base_final, -m * batch.ytm_times_mat)
    safe_dirty = np.maximum(1e-12, dirty)
    mac_dur = np.sum(batch.ytm_times_mat * pvs, axis=1) / safe_dirty
    mod_dur = mac_dur / base_final[:, 0]
    dv01 = mod_dur * dirty * 1e-4
    conv = np.sum(pvs * batch.ytm_times_mat * (batch.ytm_times_mat + 1.0 / m), axis=1) / (
        safe_dirty * (base_final[:, 0] ** 2)
    )

    return {
        "dirty_price": dirty,
        "clean_price": clean,
        "ytm": y,
        "modified_duration": mod_dur,
        "dv01": dv01,
        "convexity": conv,
    }
