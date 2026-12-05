"""Yield curve bootstrapping, parametric NSS calibration, interpolation, and forwards."""

from __future__ import annotations

import math
from datetime import date
from typing import Optional

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.optimize import least_squares

from bond_engine.daycount import year_fraction
from bond_engine.models import DayCountConvention, InterpolationMethod, MarketSnapshot


def _nss_zero_rate(t: np.ndarray, params: np.ndarray) -> np.ndarray:
    """Nelson-Siegel-Svensson continuous zero-rate formula."""
    b0, b1, b2, b3, tau1, tau2 = params
    t_safe = np.maximum(t, 1e-8)
    x1 = t_safe / tau1
    x2 = t_safe / tau2
    f1 = (1.0 - np.exp(-x1)) / x1
    f2 = f1 - np.exp(-x1)
    f3 = (1.0 - np.exp(-x2)) / x2 - np.exp(-x2)
    return b0 + b1 * f1 + b2 * f2 + b3 * f3


class YieldCurve:
    """Deterministic zero-rate & discount-factor term structure."""

    def __init__(
        self,
        as_of_date: date,
        tenors: np.ndarray,
        zero_rates: np.ndarray,
        interpolation: InterpolationMethod = InterpolationMethod.MONOTONE_CUBIC,
        nss_params: Optional[np.ndarray] = None,
    ) -> None:
        order = np.argsort(tenors)
        self.as_of_date = as_of_date
        self.tenors = np.asarray(tenors[order], dtype=np.float64)
        self.zero_rates = np.asarray(zero_rates[order], dtype=np.float64)
        self.log_dfs = -self.zero_rates * self.tenors
        self.interpolation = interpolation
        self.nss_params = nss_params

        if interpolation == InterpolationMethod.MONOTONE_CUBIC and len(self.tenors) >= 2:
            # Anchor at t=0 using shortest zero rate for smooth short-end behavior
            t_ext = np.concatenate(([0.0], self.tenors))
            z_ext = np.concatenate(([self.zero_rates[0]], self.zero_rates))
            self._pchip = PchipInterpolator(t_ext, z_ext, extrapolate=True)
        else:
            self._pchip = None

    @classmethod
    def from_market_snapshot(cls, snapshot: MarketSnapshot) -> "YieldCurve":
        pts = sorted(snapshot.points, key=lambda p: p.tenor_years)
        tenors = np.array([p.tenor_years for p in pts], dtype=np.float64)
        rates = np.array([p.rate for p in pts], dtype=np.float64)

        if snapshot.curve_type == "ZERO":
            if snapshot.compounding_frequency > 0:
                m = float(snapshot.compounding_frequency)
                zero_rates = m * np.log(1.0 + rates / m)
            else:
                zero_rates = rates
        else:
            zero_rates = cls._bootstrap_par_to_continuous_zero(
                tenors, rates, freq=max(1, snapshot.compounding_frequency)
            )
            if snapshot.interpolation == InterpolationMethod.MONOTONE_CUBIC and len(tenors) >= 2:
                # Iterative refinement so PCHIP zero curve reprices every input par instrument to <1e-10
                freq = max(1, snapshot.compounding_frequency)
                for _ in range(20):
                    tmp = cls(snapshot.as_of_date, tenors, zero_rates, InterpolationMethod.MONOTONE_CUBIC)
                    updated = zero_rates.copy()
                    for i, (T, target_c) in enumerate(zip(tenors, rates)):
                        n_c = max(1, int(round(T * freq)))
                        step = T / n_c
                        if n_c == 1:
                            df_T = 1.0 / max(1e-8, 1.0 + target_c * T)
                        else:
                            pv_int = sum(target_c * step * tmp.discount_factor(k * step) for k in range(1, n_c))
                            df_T = max(1e-8, (1.0 - pv_int) / (1.0 + target_c * step))
                        updated[i] = -math.log(df_T) / T
                    if np.max(np.abs(updated - zero_rates)) < 1e-12:
                        zero_rates = updated
                        break
                    zero_rates = updated

        nss_params = None
        if snapshot.interpolation == InterpolationMethod.NELSON_SIEGEL_SVENSSON:
            nss_params = cls._fit_nss(tenors, zero_rates)

        return cls(
            as_of_date=snapshot.as_of_date,
            tenors=tenors,
            zero_rates=zero_rates,
            interpolation=snapshot.interpolation,
            nss_params=nss_params,
        )

    @staticmethod
    def _bootstrap_par_to_continuous_zero(
        tenors: np.ndarray,
        par_rates: np.ndarray,
        freq: int = 2,
    ) -> np.ndarray:
        """Bootstrap par yields to continuous zero rates via log-linear intermediate DFs."""
        dt = 1.0 / freq
        known_t: list[float] = []
        known_df: list[float] = []
        out_zeros = np.zeros_like(tenors)

        def interp_df(t_val: float) -> float:
            if t_val <= 0.0:
                return 1.0
            if not known_t:
                return math.exp(-par_rates[0] * t_val)
            if t_val <= known_t[0]:
                r0 = -math.log(known_df[0]) / known_t[0]
                return math.exp(-r0 * t_val)
            if t_val >= known_t[-1]:
                rn = -math.log(known_df[-1]) / known_t[-1]
                return math.exp(-rn * t_val)
            idx = int(np.searchsorted(known_t, t_val))
            t_lo, t_hi = known_t[idx - 1], known_t[idx]
            ld_lo, ld_hi = math.log(known_df[idx - 1]), math.log(known_df[idx])
            w = (t_val - t_lo) / (t_hi - t_lo)
            return math.exp(ld_lo + w * (ld_hi - ld_lo))

        for i, (T, c) in enumerate(zip(tenors, par_rates)):
            if T <= dt + 1e-9:
                # Money-market / single-period par instrument: 1 = (1 + c * T) * DF(T)
                df_T = 1.0 / max(1e-8, 1.0 + c * T)
            else:
                n_coupons = max(1, int(round(T * freq)))
                step = T / n_coupons
                pv_intermediate = 0.0
                for k in range(1, n_coupons):
                    t_k = k * step
                    pv_intermediate += (c * step) * interp_df(t_k)
                df_T = (1.0 - pv_intermediate) / (1.0 + c * step)
                df_T = max(1e-8, df_T)

            known_t.append(float(T))
            known_df.append(float(df_T))
            out_zeros[i] = -math.log(df_T) / T

        return out_zeros

    @staticmethod
    def _fit_nss(tenors: np.ndarray, zero_rates: np.ndarray) -> np.ndarray:
        x0 = np.array([zero_rates[-1], zero_rates[0] - zero_rates[-1], 0.0, 0.0, 1.5, 4.0])
        bounds = (
            np.array([-0.10, -0.50, -0.50, -0.50, 0.05, 0.05]),
            np.array([0.50, 0.50, 0.50, 0.50, 30.0, 30.0]),
        )
        res = least_squares(
            lambda p: _nss_zero_rate(tenors, p) - zero_rates,
            x0=x0,
            bounds=bounds,
            max_nfev=500,
        )
        return res.x

    def zero_rate(self, t: float) -> float:
        if t <= 0.0:
            return float(self.zero_rates[0])

        if self.interpolation == InterpolationMethod.NELSON_SIEGEL_SVENSSON and self.nss_params is not None:
            return float(_nss_zero_rate(np.array([t]), self.nss_params)[0])

        if self.interpolation == InterpolationMethod.MONOTONE_CUBIC and self._pchip is not None:
            t_clamped = min(max(t, 0.0), float(self.tenors[-1]))
            if t <= self.tenors[-1]:
                return float(self._pchip(t_clamped))
            return float(self.zero_rates[-1])

        if self.interpolation == InterpolationMethod.LOG_LINEAR_DF:
            if t <= self.tenors[0]:
                return float(self.zero_rates[0])
            if t >= self.tenors[-1]:
                return float(self.zero_rates[-1])
            log_df = float(np.interp(t, self.tenors, self.log_dfs))
            return -log_df / t

        # LINEAR_ZERO fallback
        return float(np.interp(t, self.tenors, self.zero_rates))

    def discount_factor(self, t: float, continuous_spread: float = 0.0) -> float:
        if t <= 0.0:
            return 1.0
        z = self.zero_rate(t) + continuous_spread
        return math.exp(-z * t)

    def forward_rate(
        self,
        start_date: date,
        end_date: date,
        day_count: DayCountConvention = DayCountConvention.ACT_365F,
    ) -> float:
        t1 = max(0.0, year_fraction(self.as_of_date, start_date, day_count))
        t2 = max(t1 + 1e-6, year_fraction(self.as_of_date, end_date, day_count))
        df1 = self.discount_factor(t1)
        df2 = self.discount_factor(t2)
        alpha = max(1e-6, t2 - t1)
        return (df1 / df2 - 1.0) / alpha

    def par_yield(self, maturity_years: float, frequency: int = 2) -> float:
        if maturity_years <= 0.0:
            return float(self.zero_rates[0])
        m = max(1, frequency)
        n = max(1, int(round(maturity_years * m)))
        step = maturity_years / n
        annuity = sum(step * self.discount_factor(k * step) for k in range(1, n + 1))
        df_n = self.discount_factor(maturity_years)
        return (1.0 - df_n) / max(1e-12, annuity)

    def shifted(self, parallel_bps: float) -> "YieldCurve":
        delta = parallel_bps / 10_000.0
        new_nss = None
        if self.nss_params is not None:
            new_nss = self.nss_params.copy()
            new_nss[0] += delta
        return YieldCurve(
            as_of_date=self.as_of_date,
            tenors=self.tenors.copy(),
            zero_rates=self.zero_rates + delta,
            interpolation=self.interpolation,
            nss_params=new_nss,
        )

    def key_rate_shifted(self, key_tenor: float, bps: float = 1.0, width: float = 2.5) -> "YieldCurve":
        """Triangular key-rate tent shift centered at `key_tenor`."""
        delta = bps / 10_000.0
        weights = np.maximum(0.0, 1.0 - np.abs(self.tenors - key_tenor) / width)
        return YieldCurve(
            as_of_date=self.as_of_date,
            tenors=self.tenors.copy(),
            zero_rates=self.zero_rates + delta * weights,
            interpolation=self.interpolation if self.interpolation != InterpolationMethod.NELSON_SIEGEL_SVENSSON else InterpolationMethod.MONOTONE_CUBIC,
        )
