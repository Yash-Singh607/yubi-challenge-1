"""FastAPI institutional fixed-income workbench (Parline) and REST API."""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any

import numpy as np
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from bond_engine.batch_engine import prepare_batch, price_batch
from bond_engine.calendar import shift_business_days
from bond_engine.cashflows import build_cash_flows
from bond_engine.curves import YieldCurve
from bond_engine.elasticity import _build_demand_fn, analyze_demand_clearing
from bond_engine.models import BondType, DemandBook, MarketSnapshot, TermSheet
from bond_engine.pricer import _cash_flow_times, price_bond

DATA_DIR = Path(__file__).resolve().parent.parent.parent / "data"

app = FastAPI(title="Parline Fixed-Income Valuation & Issuance Desk", version="1.0.0")


class PriceRequest(BaseModel):
    bond: TermSheet
    market: MarketSnapshot
    shift_bps: float = 0.0


class ElasticityRequest(BaseModel):
    demand_book: DemandBook
    market: MarketSnapshot


class BatchRunRequest(BaseModel):
    n_bonds: int = Field(default=10_000, ge=100, le=100_000)


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok", "engine": "parline-bond-engine"}


@app.get("/api/sample")
def get_sample_data() -> dict[str, Any]:
    market = json.loads((DATA_DIR / "sample_market.json").read_text(encoding="utf-8"))
    bonds = json.loads((DATA_DIR / "sample_bonds.json").read_text(encoding="utf-8"))
    books = json.loads((DATA_DIR / "sample_demand_books.json").read_text(encoding="utf-8"))
    return {
        "market": market,
        "bonds": bonds[:25],
        "total_bonds_available": len(bonds),
        "demand_books": books,
    }


@app.get("/api/blotter")
def get_market_blotter() -> dict[str, Any]:
    """Price all 200 sample instruments in milliseconds via vectorized batch + exact option pass."""
    t0 = time.perf_counter()
    market_raw = json.loads((DATA_DIR / "sample_market.json").read_text(encoding="utf-8"))
    bonds_raw = json.loads((DATA_DIR / "sample_bonds.json").read_text(encoding="utf-8"))
    market = MarketSnapshot.model_validate(market_raw)
    bonds = [TermSheet.model_validate(b) for b in bonds_raw]
    yc = YieldCurve.from_market_snapshot(market)

    batch = prepare_batch(bonds, market, yc)
    out = price_batch(batch)

    rows = []
    for i, b in enumerate(bonds):
        has_opt = b.bond_type in (BondType.CALLABLE, BondType.PUTABLE) or bool(
            b.call_schedule or b.put_schedule
        )
        if has_opt:
            r = price_bond(b, market, yc)
            clean_p, dirty_p, ytm_v, mod_d, dv01_v = (
                r.clean_price,
                r.dirty_price,
                r.ytm,
                r.modified_duration,
                r.dv01,
            )
        else:
            clean_p = float(out["clean_price"][i])
            dirty_p = float(out["dirty_price"][i])
            ytm_v = float(out["ytm"][i])
            mod_d = float(out["modified_duration"][i])
            dv01_v = float(out["dv01"][i])
        rows.append(
            {
                "index": i,
                "bond": bonds_raw[i],
                "bond_id": b.bond_id,
                "bond_type": b.bond_type.value,
                "rating": b.rating,
                "sector": b.sector,
                "coupon_pct": round(b.coupon_rate * 100.0, 3),
                "maturity_date": b.maturity_date.isoformat(),
                "clean_price": round(clean_p, 4),
                "dirty_price": round(dirty_p, 4),
                "ytm_pct": round(ytm_v * 100.0, 3) if ytm_v is not None else None,
                "mod_dur": round(mod_d, 3),
                "dv01": round(dv01_v, 5),
            }
        )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {"market": market_raw, "count": len(rows), "elapsed_ms": round(elapsed_ms, 2), "rows": rows}


@app.post("/api/batch")
def run_batch_benchmark(req: BatchRunRequest) -> dict[str, Any]:
    market_raw = json.loads((DATA_DIR / "sample_market.json").read_text(encoding="utf-8"))
    bonds_raw = json.loads((DATA_DIR / "sample_bonds.json").read_text(encoding="utf-8"))
    market = MarketSnapshot.model_validate(market_raw)
    base_bonds = [TermSheet.model_validate(b) for b in bonds_raw]
    yc = YieldCurve.from_market_snapshot(market)

    expanded = [base_bonds[i % len(base_bonds)] for i in range(req.n_bonds)]
    t_p0 = time.perf_counter()
    batch = prepare_batch(expanded, market, yc)
    prep_ms = (time.perf_counter() - t_p0) * 1000.0

    _ = price_batch(batch)
    t_k0 = time.perf_counter()
    out = price_batch(batch)
    kernel_ms = (time.perf_counter() - t_k0) * 1000.0

    throughput = req.n_bonds / max(1e-9, kernel_ms / 1000.0)
    clean_arr = out["clean_price"]
    dur_arr = out["modified_duration"]
    hist_counts, hist_edges = np.histogram(np.clip(clean_arr, 20.0, 140.0), bins=10)
    dur_counts, dur_edges = np.histogram(np.clip(dur_arr, 0.0, 25.0), bins=8)

    return {
        "n_bonds": req.n_bonds,
        "prep_ms": round(prep_ms, 2),
        "kernel_ms": round(kernel_ms, 2),
        "throughput_bonds_per_sec": round(throughput, 0),
        "mean_clean": round(float(np.mean(clean_arr)), 4),
        "p10_clean": round(float(np.percentile(clean_arr, 10)), 4),
        "p50_clean": round(float(np.percentile(clean_arr, 50)), 4),
        "p90_clean": round(float(np.percentile(clean_arr, 90)), 4),
        "p50_mod_dur": round(float(np.percentile(dur_arr, 50)), 3),
        "p95_mod_dur": round(float(np.percentile(dur_arr, 95)), 3),
        "histogram": [
            {"bin": f"{hist_edges[i]:.0f}-{hist_edges[i+1]:.0f}", "count": int(hist_counts[i])}
            for i in range(len(hist_counts))
        ],
        "duration_histogram": [
            {"bin": f"{dur_edges[i]:.1f}-{dur_edges[i+1]:.1f}y", "count": int(dur_counts[i])}
            for i in range(len(dur_counts))
        ],
    }


@app.post("/api/price")
def api_price_bond(req: PriceRequest) -> dict[str, Any]:
    base_yc = YieldCurve.from_market_snapshot(req.market)
    is_shifted = abs(req.shift_bps) > 1e-12
    yc = base_yc.shifted(req.shift_bps) if is_shifted else base_yc
    base_result = price_bond(req.bond, req.market, base_yc) if is_shifted else None
    result = price_bond(req.bond, req.market, yc) if is_shifted else base_result
    if result is None:
        result = price_bond(req.bond, req.market, yc)
    base_clean = base_result.clean_price if base_result is not None else result.clean_price

    flows, _ = build_cash_flows(req.bond, result.settlement_date, yc)
    freq = req.bond.frequency if req.bond.frequency > 0 else 2
    curve_grid = [
        {
            "tenor": round(float(t), 2),
            "zero_rate_pct": round(yc.zero_rate(float(t)) * 100.0, 4),
            "par_rate_pct": round(yc.par_yield(float(t), frequency=freq) * 100.0, 4),
            "base_zero_pct": round(base_yc.zero_rate(float(t)) * 100.0, 4),
        }
        for t in np.linspace(0.25, 30.0, 45)
    ]
    market_knots = [
        {"tenor": round(float(t), 3), "zero_rate_pct": round(yc.zero_rate(float(t)) * 100.0, 4)}
        for t in yc.tenors
    ]

    krd = []
    base_dirty = max(1e-8, result.dirty_price)
    for kt in (0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 30.0):
        yc_up = yc.key_rate_shifted(kt, bps=5.0, width=max(1.0, kt * 0.5))
        yc_dn = yc.key_rate_shifted(kt, bps=-5.0, width=max(1.0, kt * 0.5))
        p_up = price_bond(req.bond, req.market, yc_up).dirty_price
        p_dn = price_bond(req.bond, req.market, yc_dn).dirty_price
        krd_val = (p_dn - p_up) / (2.0 * base_dirty * 0.0005)
        krd.append({"tenor": f"{kt:g}Y", "krd": round(krd_val, 3)})

    ladder = []
    for bps in (-100.0, -50.0, -25.0, 0.0, 25.0, 50.0, 100.0):
        yc_s = yc.shifted(bps) if bps != 0.0 else yc
        r_s = price_bond(req.bond, req.market, yc_s)
        ladder.append(
            {
                "shift_bps": bps,
                "dirty_price": round(r_s.dirty_price, 4),
                "clean_price": round(r_s.clean_price, 4),
                "delta_clean": round(r_s.clean_price - result.clean_price, 4),
                "ytm_pct": round(r_s.ytm * 100.0, 3) if r_s.ytm is not None else None,
            }
        )

    return {
        "pricing": result.model_dump(mode="json"),
        "base_clean_price": round(base_clean, 4),
        "is_shifted": is_shifted,
        "cash_flows": [cf.model_dump(mode="json") for cf in flows[:48]],
        "zero_curve": curve_grid,
        "market_knots": market_knots,
        "key_rate_durations": krd,
        "shock_ladder": ladder,
    }


@app.post("/api/elasticity")
def api_elasticity(req: ElasticityRequest) -> dict[str, Any]:
    yc = YieldCurve.from_market_snapshot(req.market)
    clearing = analyze_demand_clearing(req.demand_book, req.market, yc)
    settle = shift_business_days(
        req.market.as_of_date, req.demand_book.bond.settlement_days, req.demand_book.bond.calendar
    )
    flows, accrued = build_cash_flows(req.demand_book.bond, settle, yc)
    amts = [cf.total_amount for cf in flows]
    times = _cash_flow_times(
        flows, settle, req.demand_book.bond.day_count, req.demand_book.bond.frequency, term=req.demand_book.bond
    )
    comp = req.demand_book.bond.frequency if req.demand_book.bond.frequency > 0 else 2
    q_exact, _ = _build_demand_fn(req.demand_book, amts, times, comp, accrued)
    p_vals = np.linspace(req.demand_book.min_price, req.demand_book.max_price, 45)
    target = req.demand_book.target_issue_amount
    curve_pts = []
    for p in p_vals:
        pf = float(p)
        q_val = q_exact(pf)
        proc = min(target, q_val) * (pf / 100.0)
        curve_pts.append(
            {
                "price": round(pf, 3),
                "demand": round(q_val, 2),
                "proceeds": round(proc, 2),
            }
        )
    return {"clearing": clearing.model_dump(mode="json"), "demand_curve": curve_pts}


_DASHBOARD_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Parline — Fixed-Income Valuation &amp; Issuance Desk</title>
<link rel="preconnect" href="https://fonts.googleapis.com" />
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin />
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600;700&display=swap" rel="stylesheet" />
<style>
  :root {
    --bg: #f5f6f8;
    --surface: #ffffff;
    --subtle: #f8fafc;
    --border: #e2e8f0;
    --border-2: #cbd5e1;
    --grid: #f1f5f9;
    --ink: #0f172a;
    --ink-2: #334155;
    --muted: #64748b;
    --accent: #2563eb;
    --accent-soft: #eff6ff;
    --emerald: #059669;
    --emerald-soft: #ecfdf5;
    --amber: #d97706;
    --amber-soft: #fffbeb;
    --red: #dc2626;
    --red-soft: #fef2f2;
    --tip-bg: #0f172a;
    --tip-fg: #f8fafc;
    --bar-bg: #1e293b;
    --sans: "Inter", "Segoe UI Variable Text", "Segoe UI", -apple-system, BlinkMacSystemFont, sans-serif;
    --mono: "JetBrains Mono", "Cascadia Mono", ui-monospace, SFMono-Regular, Consolas, monospace;
  }
  html[data-theme="dark"] {
    --bg: #0d1117;
    --surface: #161b22;
    --subtle: #1c2129;
    --border: #2b313a;
    --border-2: #3b434f;
    --grid: #222832;
    --ink: #e6edf3;
    --ink-2: #c9d1d9;
    --muted: #8b949e;
    --accent: #3b82f6;
    --accent-soft: rgba(59, 130, 246, 0.14);
    --emerald: #34d399;
    --emerald-soft: rgba(52, 211, 153, 0.12);
    --amber: #fbbf24;
    --amber-soft: rgba(251, 191, 36, 0.12);
    --red: #f87171;
    --red-soft: rgba(248, 113, 113, 0.12);
    --tip-bg: #010409;
    --tip-fg: #f0f6fc;
    --bar-bg: #e6edf3;
  }
  * { box-sizing: border-box; }
  html, body {
    margin: 0;
    height: 100%;
    background: var(--bg);
    color: var(--ink);
    font-family: var(--sans);
    font-size: 13px;
    line-height: 1.45;
    -webkit-font-smoothing: antialiased;
    font-variant-numeric: tabular-nums;
  }
  body { display: flex; flex-direction: column; min-height: 100vh; }
  @media (min-width: 1041px) {
    html, body { height: 100vh; overflow: hidden; }
  }

  /* Top Navigation */
  .topbar {
    height: 50px;
    background: var(--surface);
    border-bottom: 1px solid var(--border);
    padding: 0 18px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-shrink: 0;
  }
  .brand-group { display: flex; align-items: center; gap: 24px; }
  .wordmark {
    display: flex; align-items: center; gap: 9px;
    font-size: 16px; font-weight: 700; letter-spacing: -0.02em; color: var(--ink);
  }
  .wordmark-sub {
    font-size: 10.5px; font-weight: 600; color: var(--muted);
    letter-spacing: 0.05em; text-transform: uppercase; padding-left: 8px;
    border-left: 1px solid var(--border);
  }
  nav { display: flex; gap: 3px; }
  .nav-btn {
    background: transparent; border: none; padding: 6px 12px; border-radius: 6px;
    font-size: 12.5px; font-weight: 500; color: var(--muted); cursor: pointer;
    transition: background 0.12s, color 0.12s;
  }
  .nav-btn:hover { background: var(--bg); color: var(--ink); }
  .nav-btn.active { background: var(--accent-soft); color: var(--accent); font-weight: 600; }

  .top-right { display: flex; align-items: center; gap: 12px; font-size: 12px; color: var(--muted); }
  .top-right strong { color: var(--ink); font-weight: 600; font-family: var(--mono); }
  .btn-top {
    color: var(--ink-2); background: var(--surface); text-decoration: none;
    padding: 5px 10px; border: 1px solid var(--border); border-radius: 6px;
    font-size: 12px; font-weight: 500; cursor: pointer;
  }
  .btn-top:hover { background: var(--subtle); }

  /* Smooth Scrollbars & Transitions */
  ::-webkit-scrollbar { width: 6px; height: 6px; }
  ::-webkit-scrollbar-track { background: transparent; }
  ::-webkit-scrollbar-thumb { background: var(--border-2); border-radius: 99px; }
  ::-webkit-scrollbar-thumb:hover { background: var(--muted); }

  @keyframes viewEnter {
    from { opacity: 0; transform: translateY(4px); }
    to { opacity: 1; transform: translateY(0); }
  }
  @keyframes tickFlashUp {
    0% { background-color: var(--emerald-soft); color: var(--emerald); }
    100% { background-color: transparent; }
  }
  @keyframes tickFlashDown {
    0% { background-color: var(--red-soft); color: var(--red); }
    100% { background-color: transparent; }
  }
  @keyframes barProgress {
    0% { transform: translateX(-100%); }
    100% { transform: translateX(250%); }
  }

  @keyframes skeletonShimmer {
    0% { background-position: 200% 0; }
    100% { background-position: -200% 0; }
  }
  .skel-row {
    height: 44px; margin: 8px 12px; border-radius: 6px;
    background: linear-gradient(90deg, var(--grid) 25%, var(--subtle) 50%, var(--grid) 75%);
    background-size: 200% 100%;
    animation: skeletonShimmer 1.3s infinite linear;
  }

  .tick-up { animation: tickFlashUp 0.75s cubic-bezier(0.16, 1, 0.3, 1); border-radius: 4px; }
  .tick-down { animation: tickFlashDown 0.75s cubic-bezier(0.16, 1, 0.3, 1); border-radius: 4px; }

  .progress-line {
    position: absolute; top: 0; left: 0; right: 0; height: 2px; overflow: hidden;
    opacity: 0; transition: opacity 0.15s ease; pointer-events: none;
  }
  .progress-line.active { opacity: 1; }
  .progress-line::after {
    content: ""; display: block; width: 40%; height: 100%;
    background: linear-gradient(90deg, transparent, var(--accent), transparent);
    animation: barProgress 0.9s infinite ease-in-out;
  }

  /* Full-Screen View Container */
  .view {
    width: 100%;
    flex: 1;
    padding: 12px 18px;
    min-height: 0;
    display: flex;
    flex-direction: column;
    animation: viewEnter 0.18s cubic-bezier(0.16, 1, 0.3, 1);
  }
  .hidden { display: none !important; }

  .desk-grid {
    display: grid;
    grid-template-columns: 280px 1fr;
    gap: 12px;
    flex: 1;
    min-height: 0;
  }
  .desk-grid > .card { height: 100%; min-height: 0; overflow: hidden; }
  @media (max-width: 1040px) {
    .desk-grid { grid-template-columns: 1fr; height: auto; }
    .desk-grid > .card { height: 340px; }
  }

  .card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 8px;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04), 0 4px 12px rgba(15, 23, 42, 0.02);
    display: flex;
    flex-direction: column;
    min-width: 0;
    min-height: 0;
    transition: border-color 0.15s ease, box-shadow 0.15s ease;
  }
  .card:hover { border-color: var(--border-2); }
  .card-hd {
    padding: 9px 14px;
    border-bottom: 1px solid var(--border);
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-shrink: 0;
  }
  .card-hd h3 { margin: 0; font-size: 12.5px; font-weight: 600; color: var(--ink); }
  .card-sub { font-size: 11.5px; color: var(--muted); }

  /* Watchlist Left Rail */
  .watchlist-ctrl { padding: 9px 11px; border-bottom: 1px solid var(--border); flex-shrink: 0; display: flex; flex-direction: column; gap: 7px; }
  .watchlist-ctrl input {
    width: 100%; padding: 6px 9px; border: 1px solid var(--border-2);
    border-radius: 5px; font-size: 12.5px; background: var(--subtle); color: var(--ink);
  }
  .watchlist-ctrl input:focus { outline: 2px solid rgba(37, 99, 235, 0.25); background: var(--surface); border-color: var(--accent); }
  .wl-pills { display: flex; gap: 4px; flex-wrap: wrap; }
  .wl-pill {
    font-size: 11px; padding: 2px 7px; border-radius: 4px; border: 1px solid var(--border);
    background: var(--subtle); color: var(--muted); cursor: pointer; font-weight: 500;
  }
  .wl-pill.active { background: var(--accent-soft); color: var(--accent); border-color: var(--accent); font-weight: 600; }

  .watchlist-items { flex: 1; min-height: 0; overflow-y: auto; }
  .wl-item {
    padding: 9px 12px;
    border-bottom: 1px solid var(--grid);
    cursor: pointer;
    display: flex;
    justify-content: space-between;
    align-items: center;
    transition: background 0.1s;
  }
  .wl-item:hover { background: var(--subtle); }
  .wl-item.active { background: var(--accent-soft); border-left: 3px solid var(--accent); padding-left: 9px; }
  .wl-id { font-weight: 600; font-size: 12px; color: var(--ink); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; max-width: 162px; }
  .wl-meta { font-size: 11px; color: var(--muted); margin-top: 2px; display: flex; align-items: center; gap: 5px; }
  .wl-right { text-align: right; font-family: var(--mono); }
  .wl-px { font-size: 12.5px; font-weight: 600; color: var(--ink); }
  .wl-ytm { font-size: 11px; color: var(--emerald); }

  /* Rating & Type Badges */
  .badge {
    display: inline-block; font-size: 10.5px; font-weight: 600; padding: 1px 6px;
    border-radius: 4px; font-family: var(--mono); border: 1px solid var(--border);
    background: var(--subtle); color: var(--ink-2);
  }
  .b-ig { background: var(--emerald-soft); color: var(--emerald); border-color: transparent; }
  .b-hy { background: var(--amber-soft); color: var(--amber); border-color: transparent; }
  .b-opt { background: var(--accent-soft); color: var(--accent); border-color: transparent; }

  /* Tear Sheet Right Canvas */
  .tear-sheet { display: flex; flex-direction: column; gap: 11px; height: 100%; min-height: 0; min-width: 0; }

  .hero {
    position: relative;
    overflow: hidden;
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 8px;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04), 0 4px 12px rgba(15, 23, 42, 0.02);
    padding: 12px 16px;
    flex-shrink: 0;
  }
  .hero-top {
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 12px;
    padding-bottom: 10px;
    border-bottom: 1px solid var(--border);
  }
  .hero-title { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
  .hero-title h2 { margin: 0; font-size: 17px; font-weight: 700; letter-spacing: -0.015em; }
  .hero-sched { font-size: 11.5px; color: var(--muted); margin-top: 3px; font-family: var(--mono); }
  .hero-quote { display: flex; align-items: baseline; gap: 16px; flex-wrap: wrap; }
  .hero-px { font-size: 26px; font-weight: 700; font-family: var(--mono); letter-spacing: -0.02em; }
  .hero-delta { font-size: 12px; font-weight: 600; font-family: var(--mono); padding: 2px 6px; border-radius: 4px; }
  .hero-stat { font-size: 12px; color: var(--muted); }
  .hero-stat strong { color: var(--ink); font-family: var(--mono); font-weight: 600; }

  /* Horizontal Pricing Ticket Bar */
  .ticket-bar {
    display: grid;
    grid-template-columns: repeat(7, minmax(85px, 1fr));
    gap: 10px;
    padding-top: 10px;
    align-items: end;
  }
  @media (max-width: 1180px) { .ticket-bar { grid-template-columns: repeat(3, 1fr); } }
  .t-field label { display: block; font-size: 11px; font-weight: 500; color: var(--muted); margin-bottom: 3px; }
  .t-field input, .t-field select {
    width: 100%; padding: 6px 8px; border: 1px solid var(--border-2); border-radius: 5px;
    font-size: 12px; background: var(--surface); color: var(--ink); font-family: var(--sans);
  }
  .t-field input[type="range"] { padding: 0; accent-color: var(--accent); cursor: pointer; }
  .btn-primary {
    padding: 7px 12px; border-radius: 5px; border: none; background: var(--accent);
    color: #ffffff; font-size: 12px; font-weight: 600; cursor: pointer;
    transition: filter 0.12s ease, transform 0.08s ease;
  }
  .btn-primary:hover { filter: brightness(0.94); transform: translateY(-0.5px); }
  .btn-primary:active { transform: scale(0.985); }
  .btn-ghost {
    background: var(--surface); border: 1px solid var(--border-2); color: var(--ink-2);
    padding: 6px 10px; border-radius: 5px; font-size: 12px; font-weight: 500; cursor: pointer;
    transition: background 0.12s ease, border-color 0.12s ease;
  }
  .btn-ghost:hover { background: var(--subtle); border-color: var(--muted); }

  /* Mid & Bottom Grids */
  .mid-grid {
    display: grid;
    grid-template-columns: 1.45fr 1fr;
    gap: 12px;
    flex-shrink: 0;
  }
  @media (max-width: 1100px) { .mid-grid { grid-template-columns: 1fr; } }

  .canvas-box { position: relative; padding: 10px 12px; height: 220px; flex: 1; min-height: 150px; }
  canvas { width: 100%; height: 100%; display: block; }
  .chart-tip {
    position: absolute; pointer-events: none; display: none;
    background: var(--tip-bg); color: var(--tip-fg); padding: 7px 10px; border-radius: 6px;
    font-size: 11px; font-family: var(--mono); box-shadow: 0 8px 22px rgba(0,0,0,0.24);
    backdrop-filter: blur(8px);
    border: 1px solid rgba(255,255,255,0.1);
    min-width: 155px;
    z-index: 10;
  }
  .tip-row { display: flex; justify-content: space-between; gap: 12px; line-height: 1.5; }
  .tip-k { color: #94a3b8; }
  .tip-v { font-weight: 600; }

  .kv-grid { display: grid; grid-template-columns: 1fr 1fr; }
  .kv-row {
    display: flex; justify-content: space-between; align-items: center;
    padding: 7px 13px; border-bottom: 1px solid var(--grid); border-right: 1px solid var(--grid);
  }
  .kv-row:nth-child(2n) { border-right: none; }
  .kv-k { font-size: 11.5px; color: var(--muted); }
  .kv-v { font-size: 12px; font-weight: 600; font-family: var(--mono); color: var(--ink); }

  .bot-grid {
    display: grid;
    grid-template-columns: 1.45fr 1fr;
    gap: 12px;
    flex: 1;
    min-height: 185px;
    overflow: hidden;
  }
  .bot-grid > .card { height: 100%; min-height: 0; overflow: hidden; }
  @media (max-width: 1100px) { .bot-grid { grid-template-columns: 1fr; height: auto; overflow: visible; } }

  .tbl-wrap { flex: 1; min-height: 0; overflow-y: auto; }
  table { width: 100%; border-collapse: collapse; font-size: 12px; }
  th, td { padding: 7px 11px; border-bottom: 1px solid var(--grid); text-align: right; }
  th {
    position: sticky; top: 0; background: var(--subtle); color: var(--muted);
    font-weight: 600; font-size: 11px; border-bottom: 1px solid var(--border); z-index: 2;
  }
  th:first-child, td:first-child, th:nth-child(2), td:nth-child(2) { text-align: left; }
  td.mono { font-family: var(--mono); }
  tr.clickable { cursor: pointer; }
  tr.clickable:hover td { background: var(--accent-soft); }
  .pos { color: var(--emerald); font-weight: 600; }
  .neg { color: var(--red); font-weight: 600; }

  .dur-bar { display: inline-flex; align-items: center; gap: 7px; justify-content: flex-end; }
  .dur-track { width: 46px; height: 5px; background: var(--grid); border-radius: 3px; overflow: hidden; }
  .dur-fill { height: 100%; background: var(--accent); border-radius: 3px; }

  .legend { display: flex; gap: 12px; font-size: 11.5px; color: var(--muted); align-items: center; }
  .legend i { display: inline-block; width: 12px; height: 2.5px; vertical-align: middle; margin-right: 4px; }
</style>
</head>
<body>

<div class="topbar">
  <div class="brand-group">
    <div class="wordmark">
      <svg width="20" height="20" viewBox="0 0 20 20" fill="none" aria-hidden="true">
        <rect width="20" height="20" rx="4" fill="#2563eb"/>
        <path d="M4.5 14L8.5 9.5L11.5 11.5L15.5 6" stroke="#ffffff" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>
      </svg>
      Parline <span class="wordmark-sub">Fixed Income</span>
    </div>
    <nav>
      <button class="nav-btn active" onclick="showView('sheet', this)">Bond Tear Sheet</button>
      <button class="nav-btn" onclick="showView('blotter', this)">Market Blotter (200)</button>
      <button class="nav-btn" onclick="showView('auctions', this)">Primary Auctions</button>
      <button class="nav-btn" onclick="showView('batch', this)">Batch Engine</button>
    </nav>
  </div>
  <div class="top-right">
    <span>Curve: <strong id="topAsOf">-</strong></span>
    <span>Settle: <strong id="topSettle">-</strong></span>
    <button class="btn-top" id="themeBtn" onclick="toggleTheme()">Dark Mode</button>
    <a class="btn-top" href="/docs">API Docs</a>
  </div>
</div>

<!-- VIEW 1: BOND TEAR SHEET -->
<div id="view-sheet" class="view">
  <div class="desk-grid">
    <div class="card">
      <div class="card-hd">
        <h3>Watchlist</h3>
        <span class="card-sub" id="wlCount">-</span>
      </div>
      <div class="watchlist-ctrl">
        <input id="wlSearch" placeholder="Search bond ID or rating ( / )" oninput="renderWatchlist()" autocomplete="off" />
        <div class="wl-pills" id="wlPills">
          <button class="wl-pill active" onclick="setWlFilter('', this)">All</button>
          <button class="wl-pill" onclick="setWlFilter('FIXED', this)">Fixed</button>
          <button class="wl-pill" onclick="setWlFilter('CALLABLE', this)">Call</button>
          <button class="wl-pill" onclick="setWlFilter('PUTABLE', this)">Put</button>
          <button class="wl-pill" onclick="setWlFilter('FLOATING', this)">FRN</button>
          <button class="wl-pill" onclick="setWlFilter('AMORTIZING', this)">Amort</button>
        </div>
      </div>
      <div id="wlItems" class="watchlist-items">
        <div class="skel-row"></div><div class="skel-row"></div><div class="skel-row"></div>
        <div class="skel-row"></div><div class="skel-row"></div><div class="skel-row"></div>
      </div>
    </div>

    <div class="tear-sheet">
      <div class="hero">
        <div class="progress-line" id="priceProgress"></div>
        <div class="hero-top">
          <div>
            <div class="hero-title">
              <h2 id="hBondId">-</h2>
              <span class="badge" id="hType">-</span>
              <span class="badge" id="hRating">-</span>
              <span class="badge" id="hMaturity">-</span>
            </div>
            <div class="hero-sched" id="hSched"></div>
          </div>
          <div class="hero-quote">
            <div class="hero-px" id="hClean">-</div>
            <span class="hero-delta" id="hDelta" style="display:none;"></span>
            <div class="hero-stat">Dirty <strong id="hDirty">-</strong></div>
            <div class="hero-stat">YTM <strong id="hYtm" style="color:var(--emerald)">-</strong></div>
            <div class="hero-stat">Accrued <strong id="hAccrued">-</strong></div>
          </div>
        </div>

        <div class="ticket-bar">
          <div class="t-field">
            <label>Coupon (%)</label>
            <input id="inCoupon" type="number" step="0.05" autocomplete="off" onchange="priceSelected()" />
          </div>
          <div class="t-field">
            <label>Market Clean Quote</label>
            <input id="inQuote" type="number" step="0.05" autocomplete="off" placeholder="Model PV" onchange="priceSelected()" />
          </div>
          <div class="t-field">
            <label>Day-Count</label>
            <select id="inDc" onchange="priceSelected()">
              <option>ACT/ACT_ICMA</option><option>ACT/ACT_ISDA</option><option>ACT/360</option>
              <option>ACT/365F</option><option>30/360_US</option><option>30E/360</option><option>30E/360_ISDA</option>
            </select>
          </div>
          <div class="t-field">
            <label>Calendar</label>
            <select id="inCal" onchange="priceSelected()">
              <option>US_NYSE</option><option>TARGET</option><option>INDIA_FIMMDA</option><option>WEEKENDS_ONLY</option>
            </select>
          </div>
          <div class="t-field">
            <label>Curve Model</label>
            <select id="inInterp" onchange="priceSelected()">
              <option value="MONOTONE_CUBIC">PCHIP Par-Exact</option>
              <option value="LOG_LINEAR_DF">Log-Linear DF</option>
              <option value="NSS">Nelson-Siegel-Svensson</option>
              <option value="LINEAR_ZERO">Linear Zero</option>
            </select>
          </div>
          <div class="t-field">
            <label>Curve Shock: <strong id="inShockLbl">0 bps</strong></label>
            <input id="inShock" type="range" min="-150" max="150" step="5" value="0" />
          </div>
          <div class="t-field" style="display:flex; gap:6px;">
            <button class="btn-primary" style="flex:1;" onclick="priceSelected()">Price</button>
            <button class="btn-ghost" onclick="selectBond(selectedIdx)">Reset</button>
          </div>
        </div>
        <div id="errBanner" style="display:none; margin-top:8px; padding:6px 10px; border-radius:5px; background:var(--red-soft); color:var(--red); font-size:12px;"></div>
      </div>

      <div class="mid-grid">
        <div class="card">
          <div class="card-hd">
            <h3>Term Structure &amp; Curve Knots</h3>
            <div class="legend">
              <span><i style="background:#2563eb"></i>Zero Rate</span>
              <span><i style="background:#059669"></i>Par Yield</span>
              <span id="baseLegend" style="display:none;"><i style="background:#94a3b8"></i>Base Zero</span>
            </div>
          </div>
          <div class="canvas-box">
            <canvas id="curveCanvas"></canvas>
            <div id="curveTip" class="chart-tip"></div>
          </div>
        </div>

        <div class="card">
          <div class="card-hd">
            <h3>Risk &amp; Key-Rate Durations</h3>
            <span class="card-sub">5 bps tent shifts</span>
          </div>
          <div class="kv-grid">
            <div class="kv-row"><span class="kv-k">Modified Duration</span><span class="kv-v" id="kMod">-</span></div>
            <div class="kv-row"><span class="kv-k">Effective Duration</span><span class="kv-v" id="kEff">-</span></div>
            <div class="kv-row"><span class="kv-k">DV01 (per 100)</span><span class="kv-v" id="kDv01">-</span></div>
            <div class="kv-row"><span class="kv-k">Convexity</span><span class="kv-v" id="kConv">-</span></div>
            <div class="kv-row"><span class="kv-k">Z-Spread / OAS</span><span class="kv-v" id="kOas">-</span></div>
            <div class="kv-row"><span class="kv-k">YTC / YTW</span><span class="kv-v" id="kYtw">-</span></div>
          </div>
          <div class="canvas-box" style="height: 132px; min-height: 120px; flex: none;">
            <canvas id="krdCanvas"></canvas>
            <div id="krdTip" class="chart-tip"></div>
          </div>
        </div>
      </div>

      <div class="bot-grid">
        <div class="card">
          <div class="card-hd">
            <h3>Cash-Flow Schedule</h3>
            <button class="btn-ghost" style="padding:3px 9px; font-size:11.5px;" onclick="exportCashflowsCsv()">Export CSV</button>
          </div>
          <div class="tbl-wrap">
            <table>
              <thead><tr><th>#</th><th>Pay Date</th><th>Coupon %</th><th>Alpha</th><th>Coupon</th><th>Principal</th><th>Total</th></tr></thead>
              <tbody id="cfBody"></tbody>
            </table>
          </div>
        </div>

        <div class="card">
          <div class="card-hd">
            <h3>Parallel Curve Shock Ladder</h3>
            <span class="card-sub">Full Lattice Re-pricing</span>
          </div>
          <div class="tbl-wrap">
            <table>
              <thead><tr><th>Shift</th><th>Clean Price</th><th>&Delta; Clean</th><th>YTM %</th></tr></thead>
              <tbody id="ladderBody"></tbody>
            </table>
          </div>
          <div class="kv-grid" style="border-top:1px solid var(--border); flex-shrink:0;">
            <div class="kv-row"><span class="kv-k">G-Spread</span><span class="kv-v" id="kGSpread">-</span></div>
            <div class="kv-row"><span class="kv-k">Option Value</span><span class="kv-v" id="kOptVal">-</span></div>
            <div class="kv-row"><span class="kv-k">Macaulay Dur</span><span class="kv-v" id="kMac">-</span></div>
            <div class="kv-row"><span class="kv-k">Cash Flows</span><span class="kv-v" id="kCfCount">-</span></div>
          </div>
        </div>
      </div>
    </div>
  </div>
</div>

<!-- VIEW 2: MARKET BLOTTER -->
<div id="view-blotter" class="view hidden">
  <div class="card" style="flex:1; min-height:0; overflow:hidden;">
    <div class="card-hd">
      <div style="display:flex; gap:12px; align-items:center; flex-wrap:wrap;">
        <h3>Institutional Market Blotter</h3>
        <span class="card-sub" id="blotterMeta">-</span>
        <span class="badge" id="blotterAgg">Avg Clean: - | Avg YTM: -</span>
      </div>
      <div style="display:flex; gap:8px; align-items:center;">
        <input id="blotterSearch" placeholder="Search bond ID or sector..." oninput="renderBlotter()" style="padding:5px 9px; border:1px solid var(--border-2); border-radius:5px; font-size:12px; background:var(--surface); color:var(--ink);" />
        <select id="blotterType" onchange="renderBlotter()" style="padding:5px 8px; border:1px solid var(--border-2); border-radius:5px; font-size:12px; background:var(--surface); color:var(--ink);">
          <option value="">All Types</option>
          <option>FIXED</option><option>CALLABLE</option><option>PUTABLE</option>
          <option>FLOATING</option><option>STEP_UP</option><option>AMORTIZING</option><option>ZERO_COUPON</option>
        </select>
        <select id="blotterRating" onchange="renderBlotter()" style="padding:5px 8px; border:1px solid var(--border-2); border-radius:5px; font-size:12px; background:var(--surface); color:var(--ink);">
          <option value="">All Ratings</option>
          <option>SOVEREIGN</option><option>AAA</option><option>AA</option><option>A</option><option>BBB</option><option>BB</option><option>B</option>
        </select>
        <button class="btn-ghost" onclick="exportBlotterCsv()">Export CSV</button>
      </div>
    </div>
    <div style="flex:1; min-height:0; overflow-y:auto;">
      <table>
        <thead>
          <tr id="blotterHead">
            <th data-k="bond_id" style="cursor:pointer" onclick="sortBlotter('bond_id')">Bond ID</th>
            <th data-k="bond_type" style="cursor:pointer" onclick="sortBlotter('bond_type')">Type</th>
            <th data-k="rating" style="cursor:pointer" onclick="sortBlotter('rating')">Rating</th>
            <th data-k="coupon_pct" style="cursor:pointer" onclick="sortBlotter('coupon_pct')">Coupon %</th>
            <th data-k="maturity_date" style="cursor:pointer" onclick="sortBlotter('maturity_date')">Maturity</th>
            <th data-k="clean_price" style="cursor:pointer" onclick="sortBlotter('clean_price')">Clean Price</th>
            <th data-k="dirty_price" style="cursor:pointer" onclick="sortBlotter('dirty_price')">Dirty Price</th>
            <th data-k="ytm_pct" style="cursor:pointer" onclick="sortBlotter('ytm_pct')">YTM %</th>
            <th data-k="mod_dur" style="cursor:pointer" onclick="sortBlotter('mod_dur')">ModDur</th>
            <th data-k="dv01" style="cursor:pointer" onclick="sortBlotter('dv01')">DV01</th>
          </tr>
        </thead>
        <tbody id="blotterBody"></tbody>
      </table>
    </div>
  </div>
</div>

<!-- VIEW 3: PRIMARY AUCTIONS -->
<div id="view-auctions" class="view hidden">
  <div class="desk-grid" style="grid-template-columns: 290px 1fr;">
    <div class="card">
      <div class="card-hd"><h3>Issuance Parameters</h3></div>
      <div style="padding:14px; display:flex; flex-direction:column; gap:12px;">
        <div class="t-field">
          <label>Demand Book Scenario</label>
          <select id="bookSelect" onchange="onBookChange()"></select>
        </div>
        <div class="t-field">
          <label>Target Issue Amount</label>
          <input id="bookTarget" type="number" step="500000" onchange="runAuction()" />
        </div>
        <button class="btn-primary" onclick="runAuction()">Optimize Clearing Price</button>
      </div>
      <div class="kv-grid" style="grid-template-columns:1fr; border-top:1px solid var(--border); margin-top:auto;">
        <div class="kv-row" style="border-right:none;"><span class="kv-k">Allocated Quantity</span><span class="kv-v" id="aAlloc">-</span></div>
        <div class="kv-row" style="border-right:none;"><span class="kv-k">Gross Proceeds @ P*</span><span class="kv-v" id="aGross">-</span></div>
        <div class="kv-row" style="border-right:none;"><span class="kv-k">Max Proceeds @ Opt</span><span class="kv-v" id="aMaxProc">-</span></div>
        <div class="kv-row" style="border-right:none;"><span class="kv-k">Arc Elasticity</span><span class="kv-v" id="aArc">-</span></div>
      </div>
    </div>
    <div class="tear-sheet">
      <div class="hero">
        <div class="hero-top" style="border-bottom:none; padding-bottom:0;">
          <div class="hero-title">
            <h2 id="aIssueId">-</h2>
            <span class="badge" id="aModel">-</span>
          </div>
          <div class="hero-quote">
            <div class="hero-px" id="aClearP">-</div>
            <div class="hero-stat">Clear Yield <strong id="aClearY">-</strong></div>
            <div class="hero-stat">Bid-to-Cover <strong id="aBtc">-</strong></div>
            <div class="hero-stat">Point Ed <strong id="aEd">-</strong></div>
            <div class="hero-stat">Yield Ey <strong id="aEy">-</strong></div>
            <div class="hero-stat">Max Proceeds Px <strong id="aMaxP">-</strong></div>
          </div>
        </div>
      </div>
      <div class="card">
        <div class="card-hd">
          <h3>Demand Schedule Q(P) &amp; Gross Proceeds</h3>
          <div class="legend">
            <span><i style="background:#2563eb"></i>Demand Q(P)</span>
            <span><i style="background:#059669"></i>Normalized Proceeds</span>
            <span><i style="background:#d97706"></i>Clearing P*</span>
          </div>
        </div>
        <div class="canvas-box" style="height: 270px; flex: none;">
          <canvas id="auctionCanvas"></canvas>
          <div id="auctionTip" class="chart-tip"></div>
        </div>
      </div>
      <div class="card" style="flex:1; min-height:0; overflow:hidden;">
        <div class="card-hd">
          <h3>Demand &amp; Proceeds Grid</h3>
          <span class="card-sub" id="auctionAllocSub">-</span>
        </div>
        <div class="tbl-wrap">
          <table>
            <thead><tr><th>Price</th><th>Bid Demand</th><th>Gross Proceeds</th></tr></thead>
            <tbody id="auctionBody"></tbody>
          </table>
        </div>
      </div>
    </div>
  </div>
</div>

<!-- VIEW 4: BATCH ENGINE -->
<div id="view-batch" class="view hidden">
  <div class="hero" style="margin-bottom:12px;">
    <div class="progress-line" id="batchProgress"></div>
    <div class="hero-top" style="border-bottom:none; padding-bottom:0; align-items:center;">
      <div>
        <div class="hero-title">
          <h2>Vectorized NumPy C-Kernel Benchmark</h2>
          <span class="badge b-ig" id="batchStatus">Ready</span>
        </div>
        <div class="card-sub" style="margin-top:3px;">Packs heterogeneous cash-flow tensors and solves Newton-Raphson + bisection YTM across N instruments</div>
      </div>
      <div style="display:flex; gap:10px; align-items:center;">
        <select id="batchSize" onchange="runBatchBench()" style="padding:6px 10px; border:1px solid var(--border-2); border-radius:5px; font-size:12.5px; background:var(--surface); color:var(--ink);">
          <option value="1000">1,000 Bonds</option>
          <option value="10000" selected>10,000 Bonds</option>
          <option value="50000">50,000 Bonds</option>
        </select>
        <button class="btn-primary" style="width:auto; padding:7px 15px;" onclick="runBatchBench()">Execute Batch Kernel</button>
      </div>
    </div>
  </div>

  <div class="card" style="margin-bottom:12px;">
    <div id="batchSummary" class="kv-grid" style="grid-template-columns: repeat(3, 1fr);">
      <div class="kv-row"><span class="kv-k">Batch Size</span><span class="kv-v">-</span></div>
      <div class="kv-row"><span class="kv-k">Kernel Throughput</span><span class="kv-v">-</span></div>
      <div class="kv-row"><span class="kv-k">Prep / Kernel Latency</span><span class="kv-v">-</span></div>
      <div class="kv-row"><span class="kv-k">Clean Price (P10 / P50 / P90)</span><span class="kv-v">-</span></div>
      <div class="kv-row"><span class="kv-k">Mean Clean Price</span><span class="kv-v">-</span></div>
      <div class="kv-row"><span class="kv-k">ModDur (P50 / P95)</span><span class="kv-v">-</span></div>
    </div>
  </div>

  <div class="mid-grid" style="grid-template-columns: 1fr 1fr; flex:1; min-height:0;">
    <div class="card" style="height:100%;">
      <div class="card-hd">
        <h3>Clean Price Distribution</h3>
        <span class="card-sub">Binned portfolio prices</span>
      </div>
      <div class="canvas-box">
        <canvas id="histCanvas"></canvas>
        <div id="histTip" class="chart-tip"></div>
      </div>
    </div>
    <div class="card" style="height:100%;">
      <div class="card-hd">
        <h3>Modified Duration Distribution</h3>
        <span class="card-sub">Portfolio rate sensitivity</span>
      </div>
      <div class="canvas-box">
        <canvas id="durHistCanvas"></canvas>
        <div id="durHistTip" class="chart-tip"></div>
      </div>
    </div>
  </div>
</div>

<script>
let blotterRows = [];
let booksData = [];
let marketData = null;
let selectedIdx = 0;
let lastCashflows = [];
let wlTypeFilter = '';
let blotterSortKey = 'index';
let blotterSortAsc = true;

function cssVar(name) {
  return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
}

function toggleTheme() {
  const html = document.documentElement;
  const dark = html.getAttribute('data-theme') !== 'dark';
  html.setAttribute('data-theme', dark ? 'dark' : 'light');
  localStorage.setItem('parline_theme', dark ? 'dark' : 'light');
  document.getElementById('themeBtn').textContent = dark ? 'Light Mode' : 'Dark Mode';
  if (!document.getElementById('view-sheet').classList.contains('hidden')) priceSelected();
  if (!document.getElementById('view-auctions').classList.contains('hidden')) runAuction();
  if (!document.getElementById('view-batch').classList.contains('hidden')) runBatchBench();
}

(function restoreTheme() {
  if (localStorage.getItem('parline_theme') === 'dark') {
    document.documentElement.setAttribute('data-theme', 'dark');
    const b = document.getElementById('themeBtn');
    if (b) b.textContent = 'Light Mode';
  }
})();

let lastCleanVal = null;
let lastDirtyVal = null;
let filteredWatchlist = [];
const prevLinePts = {};
const lineAnimIds = {};
let heroAnimId = 0;

function flashTick(el, nextVal, prevVal) {
  if (prevVal === null || Math.abs(nextVal - prevVal) < 1e-6) return;
  el.classList.remove('tick-up', 'tick-down');
  void el.offsetWidth;
  el.classList.add(nextVal > prevVal ? 'tick-up' : 'tick-down');
}

function animateNumber(el, fromVal, toVal, decimals, durationMs) {
  if (fromVal === null || isNaN(fromVal) || Math.abs(toVal - fromVal) < 1e-6) {
    el.textContent = toVal.toFixed(decimals);
    return;
  }
  const start = performance.now();
  const token = ++heroAnimId;
  function step(now) {
    if (token !== heroAnimId && el.id === 'hClean') return;
    const t = Math.min(1, (now - start) / durationMs);
    const ease = 1 - Math.pow(1 - t, 3);
    const cur = fromVal + (toVal - fromVal) * ease;
    el.textContent = t >= 1 ? toVal.toFixed(decimals) : cur.toFixed(decimals);
    if (t < 1) requestAnimationFrame(step);
  }
  requestAnimationFrame(step);
}

function showView(name, btn) {
  document.querySelectorAll('.nav-btn').forEach(b => b.classList.remove('active'));
  btn.classList.add('active');
  ['sheet', 'blotter', 'auctions', 'batch'].forEach(v => {
    document.getElementById('view-' + v).classList.toggle('hidden', v !== name);
  });
  if (name === 'sheet') setTimeout(priceSelected, 15);
  if (name === 'auctions') setTimeout(runAuction, 15);
  if (name === 'batch') setTimeout(runBatchBench, 15);
}

function setWlFilter(type, btn) {
  wlTypeFilter = type;
  document.querySelectorAll('.wl-pill').forEach(p => p.classList.remove('active'));
  btn.classList.add('active');
  renderWatchlist();
}

function sortBlotter(key) {
  blotterSortAsc = blotterSortKey === key ? !blotterSortAsc : true;
  blotterSortKey = key;
  renderBlotter();
}

function ratingBadgeClass(r) {
  if (r === 'SOVEREIGN' || r === 'AAA' || r === 'AA' || r === 'A') return 'b-ig';
  return 'b-hy';
}

function setupCanvas(canvas) {
  const box = canvas.parentElement;
  const rect = box.getBoundingClientRect();
  if (rect.width < 40 || rect.height < 40) return null;
  const dpr = window.devicePixelRatio || 1;
  const w = Math.floor(rect.width - 24);
  const h = Math.floor(rect.height - 20);
  canvas.style.width = w + 'px';
  canvas.style.height = h + 'px';
  canvas.width = Math.floor(w * dpr);
  canvas.height = Math.floor(h * dpr);
  const ctx = canvas.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { ctx, w, h };
}

function drawLineCanvas(canvasId, tipId, pts, xKey, y1Key, y2Key, opts) {
  const canvas = document.getElementById(canvasId);
  const tip = document.getElementById(tipId);
  if (!pts || !pts.length) return;
  const setup = setupCanvas(canvas);
  if (!setup) return;
  const { ctx, w, h } = setup;
  const padL = 50, padR = 16, padT = 14, padB = 26;
  const cw = w - padL - padR, ch = h - padT - padB;

  const oldPts = prevLinePts[canvasId];
  const canMorph = oldPts && oldPts.length === pts.length;
  prevLinePts[canvasId] = pts.map(p => ({ ...p }));
  const animToken = (lineAnimIds[canvasId] || 0) + 1;
  lineAnimIds[canvasId] = animToken;

  const cGrid = cssVar('--grid'), cMuted = cssVar('--muted'), cAccent = cssVar('--accent'), cEm = cssVar('--emerald');

  function interpPts(k) {
    if (!canMorph || k >= 1) return pts;
    return pts.map((p, i) => {
      const o = oldPts[i];
      const obj = { ...p };
      obj[y1Key] = o[y1Key] + (p[y1Key] - o[y1Key]) * k;
      if (y2Key && p[y2Key] !== undefined && o[y2Key] !== undefined) {
        obj[y2Key] = o[y2Key] + (p[y2Key] - o[y2Key]) * k;
      }
      if (opts.y3Key && p[opts.y3Key] !== undefined && o[opts.y3Key] !== undefined) {
        obj[opts.y3Key] = o[opts.y3Key] + (p[opts.y3Key] - o[opts.y3Key]) * k;
      }
      return obj;
    });
  }

  function renderFrame(drawPts, hoverPt) {
    const xs = drawPts.map(p => p[xKey]);
    const ys = drawPts.flatMap(p => {
      const arr = [p[y1Key]];
      if (y2Key && p[y2Key] !== undefined) arr.push(p[y2Key]);
      if (opts.y3Key && p[opts.y3Key] !== undefined) arr.push(p[opts.y3Key]);
      return arr;
    });
    const minX = Math.min(...xs), maxX = Math.max(...xs);
    let minY = Math.min(...ys), maxY = Math.max(...ys);
    if (Math.abs(maxY - minY) < 1e-9) { minY -= 0.5; maxY += 0.5; }
    const sx = x => padL + ((x - minX) / (maxX - minX || 1)) * cw;
    const sy = y => padT + ch - ((y - minY) / (maxY - minY || 1)) * ch;

    ctx.clearRect(0, 0, w, h);
    ctx.font = '11px "JetBrains Mono", Consolas, monospace';

    ctx.strokeStyle = cGrid;
    ctx.lineWidth = 1;
    ctx.fillStyle = cMuted;
    for (let i = 0; i <= 4; i++) {
      const y = padT + (ch * i) / 4;
      const val = maxY - ((maxY - minY) * i) / 4;
      const lbl = Math.abs(val) >= 10000 ? (val / 1e6).toFixed(1) + 'M' : val.toFixed(2);
      ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(w - padR, y); ctx.stroke();
      ctx.textAlign = 'right';
      ctx.fillText(lbl, padL - 8, y + 4);
    }
    for (let i = 0; i <= 4; i++) {
      const x = padL + (cw * i) / 4;
      const xv = minX + ((maxX - minX) * i) / 4;
      ctx.textAlign = 'center';
      ctx.fillText(xv.toFixed(1), x, h - 7);
    }

    const grad = ctx.createLinearGradient(0, padT, 0, padT + ch);
    grad.addColorStop(0, 'rgba(37, 99, 235, 0.16)');
    grad.addColorStop(1, 'rgba(37, 99, 235, 0.0)');
    ctx.beginPath();
    drawPts.forEach((p, i) => i ? ctx.lineTo(sx(p[xKey]), sy(p[y1Key])) : ctx.moveTo(sx(p[xKey]), sy(p[y1Key])));
    ctx.lineTo(sx(drawPts[drawPts.length - 1][xKey]), padT + ch);
    ctx.lineTo(sx(drawPts[0][xKey]), padT + ch);
    ctx.closePath();
    ctx.fillStyle = grad;
    ctx.fill();

    if (opts.y3Key) {
      ctx.beginPath();
      ctx.setLineDash([2, 3]);
      ctx.strokeStyle = cMuted;
      ctx.lineWidth = 1.5;
      drawPts.forEach((p, i) => i ? ctx.lineTo(sx(p[xKey]), sy(p[opts.y3Key])) : ctx.moveTo(sx(p[xKey]), sy(p[opts.y3Key])));
      ctx.stroke();
      ctx.setLineDash([]);
    }

    if (y2Key) {
      ctx.beginPath();
      ctx.setLineDash([4, 3]);
      ctx.strokeStyle = cEm;
      ctx.lineWidth = 1.7;
      drawPts.forEach((p, i) => i ? ctx.lineTo(sx(p[xKey]), sy(p[y2Key])) : ctx.moveTo(sx(p[xKey]), sy(p[y2Key])));
      ctx.stroke();
      ctx.setLineDash([]);
    }

    ctx.beginPath();
    ctx.strokeStyle = cAccent;
    ctx.lineWidth = 2.2;
    drawPts.forEach((p, i) => i ? ctx.lineTo(sx(p[xKey]), sy(p[y1Key])) : ctx.moveTo(sx(p[xKey]), sy(p[y1Key])));
    ctx.stroke();

    if (opts.knots && opts.knots.length) {
      opts.knots.forEach(k => {
        ctx.beginPath();
        ctx.arc(sx(k.tenor), sy(k.zero_rate_pct), 2.8, 0, Math.PI * 2);
        ctx.fillStyle = cAccent;
        ctx.fill();
      });
    }

    if (opts.markerX !== undefined && opts.markerX !== null) {
      const mx = sx(opts.markerX);
      ctx.beginPath();
      ctx.setLineDash([4, 3]);
      ctx.strokeStyle = '#d97706';
      ctx.lineWidth = 1.5;
      ctx.moveTo(mx, padT); ctx.lineTo(mx, padT + ch);
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.fillStyle = '#d97706';
      ctx.textAlign = 'left';
      ctx.fillText('P*=' + opts.markerX.toFixed(2), Math.min(w - 75, mx + 5), padT + 12);
    }

    if (hoverPt) {
      const hx = sx(hoverPt[xKey]), hy = sy(hoverPt[y1Key]);
      ctx.beginPath();
      ctx.strokeStyle = cMuted;
      ctx.lineWidth = 1;
      ctx.setLineDash([3, 3]);
      ctx.moveTo(hx, padT); ctx.lineTo(hx, padT + ch);
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.beginPath();
      ctx.arc(hx, hy, 8, 0, Math.PI * 2);
      ctx.fillStyle = 'rgba(37, 99, 235, 0.18)';
      ctx.fill();
      ctx.beginPath();
      ctx.arc(hx, hy, 4.2, 0, Math.PI * 2);
      ctx.fillStyle = cAccent;
      ctx.fill();
      ctx.strokeStyle = cssVar('--surface');
      ctx.lineWidth = 1.5;
      ctx.stroke();
      if (y2Key && hoverPt[y2Key] !== undefined) {
        const hy2 = sy(hoverPt[y2Key]);
        ctx.beginPath();
        ctx.arc(hx, hy2, 3.8, 0, Math.PI * 2);
        ctx.fillStyle = cEm;
        ctx.fill();
        ctx.strokeStyle = cssVar('--surface');
        ctx.lineWidth = 1.3;
        ctx.stroke();
      }
    }
    return { minX, maxX };
  }

  if (canMorph) {
    const startT = performance.now();
    function stepMorph(now) {
      if (lineAnimIds[canvasId] !== animToken) return;
      const t = Math.min(1, (now - startT) / 220);
      const ease = 1 - Math.pow(1 - t, 3);
      renderFrame(interpPts(ease), null);
      if (t < 1) requestAnimationFrame(stepMorph);
    }
    requestAnimationFrame(stepMorph);
  } else {
    renderFrame(pts, null);
  }

  canvas.onmousemove = (ev) => {
    const r = canvas.getBoundingClientRect();
    const xs = pts.map(p => p[xKey]);
    const minX = Math.min(...xs), maxX = Math.max(...xs);
    const px = Math.max(padL, Math.min(w - padR, ev.clientX - r.left));
    const tx = minX + ((px - padL) / cw) * (maxX - minX);
    let nearest = pts[0], bd = Infinity;
    for (const p of pts) {
      const d = Math.abs(p[xKey] - tx);
      if (d < bd) { bd = d; nearest = p; }
    }
    renderFrame(pts, nearest);
    tip.style.display = 'block';
    tip.style.left = Math.min(r.width - 185, Math.max(10, ev.clientX - r.left + 12)) + 'px';
    tip.style.top = Math.max(8, ev.clientY - r.top - 52) + 'px';
    if (opts.tipHtml) {
      tip.innerHTML = opts.tipHtml(nearest);
    } else {
      tip.textContent = opts.tip(nearest);
    }
  };
  canvas.onmouseleave = () => { tip.style.display = 'none'; renderFrame(pts, null); };
}

function drawBarsCanvas(canvasId, tipId, items, xKey, yKey, color, showLabels) {
  const canvas = document.getElementById(canvasId);
  const tip = document.getElementById(tipId);
  if (!items || !items.length) return;
  const setup = setupCanvas(canvas);
  if (!setup) return;
  const { ctx, w, h } = setup;
  const padL = 46, padR = 14, padT = 18, padB = 22;
  const cw = w - padL - padR, ch = h - padT - padB;
  const vals = items.map(d => d[yKey]);
  const maxV = Math.max(1e-6, ...vals);
  const minV = Math.min(0, ...vals);
  const span = maxV - minV || 1;
  const sy = v => padT + ch - ((v - minV) / span) * ch;
  const y0 = sy(0);
  const step = cw / items.length;
  const bw = Math.min(44, step * 0.56);

  const cGrid = cssVar('--grid'), cMuted = cssVar('--muted'), cBorder = cssVar('--border-2'), cAccent = cssVar('--accent');

  function renderBars(hoverIdx, ease) {
    const k = ease === undefined ? 1 : ease;
    ctx.clearRect(0, 0, w, h);
    ctx.font = '10.5px "JetBrains Mono", Consolas, monospace';

    ctx.lineWidth = 1;
    for (let i = 0; i <= 3; i++) {
      const val = minV + (span * i) / 3;
      const gy = sy(val);
      ctx.strokeStyle = cGrid;
      ctx.beginPath(); ctx.moveTo(padL, gy); ctx.lineTo(w - padR, gy); ctx.stroke();
      ctx.fillStyle = cMuted;
      ctx.textAlign = 'right';
      ctx.fillText(val >= 1000 ? Math.round(val).toLocaleString() : val.toFixed(1), padL - 7, gy + 4);
    }

    ctx.strokeStyle = cBorder;
    ctx.beginPath(); ctx.moveTo(padL, y0); ctx.lineTo(w - padR, y0); ctx.stroke();

    const labelEvery = items.length > 8 && w < 700 ? 2 : 1;
    items.forEach((it, idx) => {
      const x = padL + idx * step + (step - bw) / 2;
      const targetYv = sy(it[yKey]);
      const yv = y0 + (targetYv - y0) * k;
      const bh = Math.max(1.5, Math.abs(yv - y0));
      const topY = Math.min(y0, yv);

      ctx.fillStyle = idx === hoverIdx ? cAccent : color;
      ctx.beginPath();
      const rad = Math.min(3, bw / 4, bh);
      ctx.roundRect(x, topY, bw, bh, [rad, rad, 0, 0]);
      ctx.fill();

      if (showLabels && k > 0.9) {
        ctx.fillStyle = cMuted;
        ctx.textAlign = 'center';
        ctx.fillText(Number(it[yKey]).toFixed(2), padL + idx * step + step / 2, Math.max(11, topY - 4));
      }

      if (idx % labelEvery === 0) {
        ctx.fillStyle = cMuted;
        ctx.textAlign = 'center';
        ctx.fillText(it[xKey], padL + idx * step + step / 2, h - 5);
      }
    });
  }

  let animStart = null;
  function stepAnim(ts) {
    if (!animStart) animStart = ts;
    const t = Math.min(1, (ts - animStart) / 260);
    const ease = 1 - Math.pow(1 - t, 3);
    renderBars(-1, ease);
    if (t < 1) requestAnimationFrame(stepAnim);
  }
  requestAnimationFrame(stepAnim);

  canvas.onmousemove = (ev) => {
    const r = canvas.getBoundingClientRect();
    const idx = Math.min(items.length - 1, Math.max(0, Math.floor(((ev.clientX - r.left) - padL) / step)));
    const it = items[idx];
    renderBars(idx);
    tip.style.display = 'block';
    tip.style.left = Math.min(r.width - 150, Math.max(8, ev.clientX - r.left + 10)) + 'px';
    tip.style.top = '8px';
    tip.textContent = `${it[xKey]}: ${Number(it[yKey]).toLocaleString()}`;
  };
  canvas.onmouseleave = () => { tip.style.display = 'none'; renderBars(-1); };
}

async function init() {
  const [bRes, sRes] = await Promise.all([fetch('/api/blotter'), fetch('/api/sample')]);
  const blotter = await bRes.json();
  const sample = await sRes.json();
  blotterRows = blotter.rows;
  marketData = blotter.market;
  booksData = sample.demand_books;

  document.getElementById('topAsOf').textContent = marketData.as_of_date;
  document.getElementById('wlCount').textContent = `${blotterRows.length} bonds`;
  document.getElementById('blotterMeta').textContent = `${blotterRows.length} priced in ${blotter.elapsed_ms} ms`;

  const bs = document.getElementById('bookSelect');
  booksData.forEach((d, i) => bs.add(new Option(`${d.issue_id} (${d.model_type})`, i)));
  document.getElementById('bookTarget').value = booksData[0].target_issue_amount;

  document.getElementById('inShock').oninput = e => {
    document.getElementById('inShockLbl').textContent = `${e.target.value > 0 ? '+' : ''}${e.target.value} bps`;
  };
  document.getElementById('inShock').onchange = () => priceSelected();

  renderWatchlist();
  renderBlotter();
  selectBond(0);
}

function renderWatchlist() {
  const q = document.getElementById('wlSearch').value.trim().toLowerCase();
  filteredWatchlist = blotterRows.filter(r =>
    (!wlTypeFilter || r.bond_type === wlTypeFilter) &&
    (!q || r.bond_id.toLowerCase().includes(q) || r.bond_type.toLowerCase().includes(q) || r.rating.toLowerCase().includes(q))
  );
  document.getElementById('wlItems').innerHTML = filteredWatchlist.map(r => `
    <div id="wl-${r.index}" class="wl-item ${r.index === selectedIdx ? 'active' : ''}" onclick="selectBond(${r.index})">
      <div>
        <div class="wl-id">${r.bond_id}</div>
        <div class="wl-meta">
          <span class="badge ${ratingBadgeClass(r.rating)}">${r.rating}</span>
          <span>${r.bond_type} &middot; ${r.coupon_pct}%</span>
        </div>
      </div>
      <div class="wl-right">
        <div class="wl-px">${r.clean_price.toFixed(3)}</div>
        <div class="wl-ytm">${r.ytm_pct !== null ? r.ytm_pct.toFixed(2) + '%' : '-'}</div>
      </div>
    </div>
  `).join('');
  const activeEl = document.getElementById('wl-' + selectedIdx);
  if (activeEl) activeEl.scrollIntoView({ block: 'nearest' });
}

function getFilteredBlotter() {
  const q = document.getElementById('blotterSearch').value.trim().toLowerCase();
  const t = document.getElementById('blotterType').value;
  const rat = document.getElementById('blotterRating').value;
  return blotterRows
    .filter(r =>
      (!q || r.bond_id.toLowerCase().includes(q) || (r.sector || '').toLowerCase().includes(q) || r.rating.toLowerCase().includes(q)) &&
      (!t || r.bond_type === t) &&
      (!rat || r.rating === rat)
    )
    .slice()
    .sort((a, b) => {
      const va = a[blotterSortKey], vb = b[blotterSortKey];
      if (va === null || va === undefined) return 1;
      if (vb === null || vb === undefined) return -1;
      const cmp = typeof va === 'string' ? va.localeCompare(vb) : (va - vb);
      return blotterSortAsc ? cmp : -cmp;
    });
}

function renderBlotter() {
  const rows = getFilteredBlotter();
  const maxDur = Math.max(1, ...rows.map(r => r.mod_dur || 0));

  document.querySelectorAll('#blotterHead th').forEach(th => {
    const k = th.getAttribute('data-k');
    const base = th.textContent.replace(/ [▲▼]$/, '');
    th.textContent = k === blotterSortKey ? `${base} ${blotterSortAsc ? '▲' : '▼'}` : base;
  });

  const validYtms = rows.filter(r => r.ytm_pct !== null).map(r => r.ytm_pct);
  const avgClean = rows.length ? rows.reduce((s, r) => s + r.clean_price, 0) / rows.length : 0;
  const avgYtm = validYtms.length ? validYtms.reduce((s, v) => s + v, 0) / validYtms.length : 0;
  document.getElementById('blotterAgg').textContent =
    `${rows.length} shown · Avg Clean ${avgClean.toFixed(2)} · Avg YTM ${avgYtm.toFixed(2)}%`;

  document.getElementById('blotterBody').innerHTML = rows.map(r => `
    <tr class="clickable" onclick="selectBond(${r.index}); showView('sheet', document.querySelectorAll('.nav-btn')[0]);">
      <td><strong>${r.bond_id}</strong></td>
      <td><span class="badge">${r.bond_type}</span></td>
      <td><span class="badge ${ratingBadgeClass(r.rating)}">${r.rating}</span></td>
      <td class="mono">${r.coupon_pct.toFixed(3)}%</td>
      <td class="mono">${r.maturity_date}</td>
      <td class="mono"><strong>${r.clean_price.toFixed(4)}</strong></td>
      <td class="mono">${r.dirty_price.toFixed(4)}</td>
      <td class="mono pos">${r.ytm_pct !== null ? r.ytm_pct.toFixed(3) + '%' : '-'}</td>
      <td class="mono">
        <div class="dur-bar">
          <span>${r.mod_dur.toFixed(2)}</span>
          <div class="dur-track"><div class="dur-fill" style="width:${Math.min(100, (r.mod_dur / maxDur) * 100).toFixed(0)}%"></div></div>
        </div>
      </td>
      <td class="mono">${r.dv01.toFixed(5)}</td>
    </tr>
  `).join('');
}

function selectBond(idx) {
  selectedIdx = idx;
  const row = blotterRows[idx];
  const b = row.bond;
  const coupEl = document.getElementById('inCoupon');
  coupEl.value = (b.coupon_rate * 100).toFixed(3);
  coupEl.disabled = b.bond_type === 'ZERO_COUPON';
  document.getElementById('inQuote').value = b.market_clean_price != null ? b.market_clean_price : '';
  document.getElementById('inDc').value = b.day_count;
  document.getElementById('inCal').value = b.calendar;
  document.getElementById('inShock').value = 0;
  document.getElementById('inShockLbl').textContent = '0 bps';

  document.getElementById('hBondId').textContent = b.bond_id;
  document.getElementById('hType').textContent = b.bond_type;
  const rEl = document.getElementById('hRating');
  rEl.textContent = `${b.rating} · ${b.frequency}x/yr`;
  rEl.className = `badge ${ratingBadgeClass(b.rating)}`;
  document.getElementById('hMaturity').textContent = `Mat ${b.maturity_date}`;

  const parts = [`${b.day_count}`, `${b.calendar}`, `${b.business_day_convention}`];
  if (b.call_schedule && b.call_schedule.length) {
    parts.push(`Call: ${b.call_schedule.map(c => `${c.exercise_date}@${c.strike_price}`).join(', ')}`);
  }
  if (b.put_schedule && b.put_schedule.length) {
    parts.push(`Put: ${b.put_schedule.map(p => `${p.exercise_date}@${p.strike_price}`).join(', ')}`);
  }
  if (b.ex_dividend_days > 0) parts.push(`ExDiv: ${b.ex_dividend_days}d`);
  document.getElementById('hSched').textContent = parts.join('  ·  ');

  renderWatchlist();
  priceSelected();
}

async function priceSelected() {
  if (!blotterRows.length || !marketData) return;
  const errEl = document.getElementById('errBanner');
  errEl.style.display = 'none';

  const b = structuredClone(blotterRows[selectedIdx].bond);
  const cVal = parseFloat(document.getElementById('inCoupon').value);
  if (!isNaN(cVal) && b.bond_type !== 'ZERO_COUPON') b.coupon_rate = cVal / 100.0;
  const qv = document.getElementById('inQuote').value.trim();
  if (qv) {
    const qNum = parseFloat(qv);
    if (isNaN(qNum) || qNum <= 0) {
      errEl.textContent = 'Market Clean Quote must be greater than 0.';
      errEl.style.display = 'block';
      return;
    }
    b.market_clean_price = qNum;
  } else {
    b.market_clean_price = null;
  }
  b.day_count = document.getElementById('inDc').value;
  b.calendar = document.getElementById('inCal').value;
  const m = structuredClone(marketData);
  m.interpolation = document.getElementById('inInterp').value;
  const shift = parseFloat(document.getElementById('inShock').value || '0');

  const prog = document.getElementById('priceProgress');
  prog.classList.add('active');
  const res = await fetch('/api/price', {
    method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ bond: b, market: m, shift_bps: shift })
  });
  prog.classList.remove('active');
  if (!res.ok) {
    const txt = await res.text();
    errEl.textContent = `Pricing error (${res.status}): ${txt.slice(0, 180)}`;
    errEl.style.display = 'block';
    return;
  }
  const data = await res.json();
  const p = data.pricing;
  lastCashflows = data.cash_flows;

  document.getElementById('topSettle').textContent = p.settlement_date;
  const cleanEl = document.getElementById('hClean');
  animateNumber(cleanEl, lastCleanVal, p.clean_price, 4, 190);
  flashTick(cleanEl, p.clean_price, lastCleanVal);
  lastCleanVal = p.clean_price;
  const dirtyEl = document.getElementById('hDirty');
  animateNumber(dirtyEl, lastDirtyVal, p.dirty_price, 4, 190);
  lastDirtyVal = p.dirty_price;
  document.getElementById('hYtm').textContent = p.ytm !== null ? `${(p.ytm * 100).toFixed(3)}%` : '-';
  document.getElementById('hAccrued').textContent = p.accrued_interest.toFixed(4);

  const dEl = document.getElementById('hDelta');
  if (data.is_shifted) {
    const diff = p.clean_price - data.base_clean_price;
    dEl.style.display = 'inline-block';
    dEl.textContent = `${diff >= 0 ? '+' : ''}${diff.toFixed(4)} vs base`;
    dEl.style.background = diff >= 0 ? 'var(--emerald-soft)' : 'var(--red-soft)';
    dEl.style.color = diff >= 0 ? 'var(--emerald)' : 'var(--red)';
  } else {
    dEl.style.display = 'none';
  }
  document.getElementById('baseLegend').style.display = data.is_shifted ? 'inline' : 'none';

  document.getElementById('kMod').textContent = p.modified_duration.toFixed(3);
  document.getElementById('kEff').textContent = p.effective_duration.toFixed(3);
  document.getElementById('kDv01').textContent = p.dv01.toFixed(5);
  document.getElementById('kConv').textContent = p.convexity.toFixed(2);
  const zS = p.z_spread_bps !== null ? p.z_spread_bps.toFixed(1) : '-';
  const oS = p.oas_bps !== null ? p.oas_bps.toFixed(1) : '-';
  document.getElementById('kOas').textContent = `${zS} / ${oS} bps`;
  const ytcS = p.ytc !== null ? (p.ytc * 100).toFixed(2) + '%' : '-';
  const ytwS = p.ytw !== null ? (p.ytw * 100).toFixed(2) + '%' : '-';
  document.getElementById('kYtw').textContent = `${ytcS} / ${ytwS}`;
  document.getElementById('kGSpread').textContent = p.g_spread_bps !== null ? `${p.g_spread_bps.toFixed(1)} bps` : '-';
  document.getElementById('kOptVal').textContent = p.option_value.toFixed(4);
  document.getElementById('kMac').textContent = p.macaulay_duration.toFixed(3);
  document.getElementById('kCfCount').textContent = `${p.cash_flows_count} periods`;

  drawLineCanvas('curveCanvas', 'curveTip', data.zero_curve, 'tenor', 'zero_rate_pct', 'par_rate_pct', {
    y3Key: data.is_shifted ? 'base_zero_pct' : null,
    knots: data.market_knots,
    tipHtml: pt => {
      const shRow = data.is_shifted
        ? `<div class="tip-row"><span class="tip-k">Base Zero</span><span class="tip-v">${pt.base_zero_pct.toFixed(3)}%</span></div>`
        : '';
      return `
        <div class="tip-row"><span class="tip-k">Tenor</span><span class="tip-v">${pt.tenor}Y</span></div>
        <div class="tip-row"><span class="tip-k">Zero Rate</span><span class="tip-v" style="color:#60a5fa">${pt.zero_rate_pct.toFixed(3)}%</span></div>
        <div class="tip-row"><span class="tip-k">Par Yield</span><span class="tip-v" style="color:#34d399">${pt.par_rate_pct.toFixed(3)}%</span></div>
        ${shRow}`;
    }
  });
  drawBarsCanvas('krdCanvas', 'krdTip', data.key_rate_durations, 'tenor', 'krd', cssVar('--accent'), true);

  const maxFlow = Math.max(1e-6, ...data.cash_flows.slice(0, 36).map(c => c.total_amount));
  document.getElementById('cfBody').innerHTML = data.cash_flows.slice(0, 36).map(c => {
    const pct = Math.min(100, (c.total_amount / maxFlow) * 100).toFixed(0);
    const barCol = c.principal_amount > 0 ? 'rgba(37, 99, 235, 0.12)' : 'rgba(5, 150, 105, 0.11)';
    const bgStyle = `background: linear-gradient(90deg, transparent ${100 - pct}%, ${barCol} ${100 - pct}%);`;
    return `
      <tr>
        <td class="mono">${c.period_index}</td>
        <td class="mono">${c.payment_date}${c.is_ex_dividend ? ' <span class="badge b-hy">EX</span>' : ''}</td>
        <td class="mono">${(c.coupon_rate * 100).toFixed(2)}%</td>
        <td class="mono">${c.accrual_fraction.toFixed(4)}</td>
        <td class="mono">${c.coupon_amount.toFixed(4)}</td>
        <td class="mono">${c.principal_amount.toFixed(4)}</td>
        <td class="mono" style="${bgStyle}"><strong>${c.total_amount.toFixed(4)}</strong></td>
      </tr>`;
  }).join('');

  const maxDelta = Math.max(1e-6, ...data.shock_ladder.map(r => Math.abs(r.delta_clean)));
  document.getElementById('ladderBody').innerHTML = data.shock_ladder.map(r => {
    const cls = r.delta_clean > 1e-6 ? 'pos' : (r.delta_clean < -1e-6 ? 'neg' : '');
    const alpha = Math.min(0.22, (Math.abs(r.delta_clean) / maxDelta) * 0.2).toFixed(3);
    const tint = r.delta_clean > 1e-6
      ? `background: rgba(5, 150, 105, ${alpha});`
      : (r.delta_clean < -1e-6 ? `background: rgba(220, 38, 38, ${alpha});` : '');
    return `<tr>
      <td class="mono">${r.shift_bps > 0 ? '+' : ''}${r.shift_bps} bps</td>
      <td class="mono">${r.clean_price.toFixed(4)}</td>
      <td class="mono ${cls}" style="${tint}">${r.delta_clean > 0 ? '+' : ''}${r.delta_clean.toFixed(4)}</td>
      <td class="mono">${r.ytm_pct !== null ? r.ytm_pct.toFixed(3) + '%' : '-'}</td>
    </tr>`;
  }).join('');
}

function exportCashflowsCsv() {
  if (!lastCashflows.length) return;
  const hdr = 'period,accrual_start,accrual_end,payment_date,alpha,coupon_rate,coupon,principal,total\n';
  const rows = lastCashflows.map(c =>
    [c.period_index, c.accrual_start, c.accrual_end, c.payment_date, c.accrual_fraction, c.coupon_rate, c.coupon_amount, c.principal_amount, c.total_amount].join(',')
  ).join('\n');
  const blob = new Blob([hdr + rows], { type: 'text/csv' });
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = `${blotterRows[selectedIdx].bond_id}_cashflows.csv`;
  a.click();
}

function exportBlotterCsv() {
  const rows = getFilteredBlotter();
  if (!rows.length) return;
  const hdr = 'bond_id,bond_type,rating,coupon_pct,maturity_date,clean_price,dirty_price,ytm_pct,mod_dur,dv01\n';
  const body = rows.map(r =>
    [r.bond_id, r.bond_type, r.rating, r.coupon_pct, r.maturity_date, r.clean_price, r.dirty_price, r.ytm_pct ?? '', r.mod_dur, r.dv01].join(',')
  ).join('\n');
  const blob = new Blob([hdr + body], { type: 'text/csv' });
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = 'parline_market_blotter.csv';
  a.click();
}

function onBookChange() {
  const bk = booksData[document.getElementById('bookSelect').value];
  document.getElementById('bookTarget').value = bk.target_issue_amount;
  runAuction();
}

async function runAuction() {
  if (!booksData.length || !marketData) return;
  const bk = structuredClone(booksData[document.getElementById('bookSelect').value]);
  const tVal = parseFloat(document.getElementById('bookTarget').value);
  if (!isNaN(tVal) && tVal > 0) bk.target_issue_amount = tVal;
  const res = await fetch('/api/elasticity', {
    method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ demand_book: bk, market: marketData })
  });
  if (!res.ok) return;
  const data = await res.json();
  const c = data.clearing;
  document.getElementById('aIssueId').textContent = c.issue_id;
  document.getElementById('aModel').textContent = c.model_type;
  document.getElementById('aClearP').textContent = c.clearing_price.toFixed(4);
  document.getElementById('aClearY').textContent = c.clearing_yield !== null ? (c.clearing_yield * 100).toFixed(3) + '%' : '-';
  document.getElementById('aBtc').textContent = c.bid_to_cover_ratio.toFixed(2) + 'x';
  document.getElementById('aEd').textContent = c.point_price_elasticity.toFixed(3);
  document.getElementById('aEy').textContent = c.yield_elasticity.toFixed(3);
  document.getElementById('aMaxP').textContent = c.proceeds_maximizing_price.toFixed(2);
  document.getElementById('aAlloc').textContent = `${(c.allocated_quantity / 1e6).toFixed(2)}M`;
  document.getElementById('aGross').textContent = `${(c.gross_proceeds / 1e6).toFixed(2)}M`;
  document.getElementById('aMaxProc').textContent = `${(c.max_proceeds / 1e6).toFixed(2)}M`;
  document.getElementById('aArc').textContent = c.arc_price_elasticity.toFixed(3);
  document.getElementById('auctionAllocSub').textContent =
    `Allocated: ${(c.allocated_quantity / 1e6).toFixed(2)}M / ${(c.target_issue_amount / 1e6).toFixed(2)}M`;

  const maxDem = Math.max(1, ...data.demand_curve.map(x => x.demand));
  const maxProc = Math.max(1, ...data.demand_curve.map(x => x.proceeds));
  const enriched = data.demand_curve.map(pt => ({ ...pt, proc_scaled: (pt.proceeds / maxProc) * maxDem }));

  drawLineCanvas('auctionCanvas', 'auctionTip', enriched, 'price', 'demand', 'proc_scaled', {
    markerX: c.clearing_price,
    tipHtml: pt => `
      <div class="tip-row"><span class="tip-k">Price</span><span class="tip-v">${pt.price.toFixed(2)}</span></div>
      <div class="tip-row"><span class="tip-k">Demand</span><span class="tip-v" style="color:#60a5fa">${(pt.demand/1e6).toFixed(2)}M</span></div>
      <div class="tip-row"><span class="tip-k">Proceeds</span><span class="tip-v" style="color:#34d399">${(pt.proceeds/1e6).toFixed(2)}M</span></div>`
  });
  document.getElementById('auctionBody').innerHTML = data.demand_curve
    .filter((_, idx) => idx % 2 === 0)
    .map(pt => {
      const isClear = Math.abs(pt.price - c.clearing_price) < 0.3;
      return `<tr style="${isClear ? 'background:var(--amber-soft); font-weight:600;' : ''}">
        <td class="mono">${pt.price.toFixed(2)}${isClear ? ' <span class="badge b-hy">P*</span>' : ''}</td>
        <td class="mono">${(pt.demand / 1e6).toFixed(2)}M</td>
        <td class="mono">${(pt.proceeds / 1e6).toFixed(2)}M</td>
      </tr>`;
    }).join('');
}

async function runBatchBench() {
  const n = parseInt(document.getElementById('batchSize').value, 10);
  const stEl = document.getElementById('batchStatus');
  const bProg = document.getElementById('batchProgress');
  stEl.textContent = 'Running...';
  bProg.classList.add('active');
  const res = await fetch('/api/batch', {
    method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ n_bonds: n })
  });
  bProg.classList.remove('active');
  if (!res.ok) {
    stEl.textContent = 'Error';
    return;
  }
  const d = await res.json();
  stEl.textContent = `${d.throughput_bonds_per_sec.toLocaleString()} bonds/sec`;
  document.getElementById('batchSummary').innerHTML = `
    <div class="kv-row"><span class="kv-k">Batch Size</span><span class="kv-v">${d.n_bonds.toLocaleString()} bonds</span></div>
    <div class="kv-row"><span class="kv-k">Kernel Throughput</span><span class="kv-v pos">${d.throughput_bonds_per_sec.toLocaleString()} bonds/sec</span></div>
    <div class="kv-row"><span class="kv-k">Prep / Kernel Latency</span><span class="kv-v">${d.prep_ms} ms / ${d.kernel_ms} ms</span></div>
    <div class="kv-row"><span class="kv-k">Clean Price (P10 / P50 / P90)</span><span class="kv-v">${d.p10_clean} / ${d.p50_clean} / ${d.p90_clean}</span></div>
    <div class="kv-row"><span class="kv-k">Mean Clean Price</span><span class="kv-v">${d.mean_clean}</span></div>
    <div class="kv-row"><span class="kv-k">ModDur (P50 / P95)</span><span class="kv-v">${d.p50_mod_dur} / ${d.p95_mod_dur}</span></div>
  `;
  drawBarsCanvas('histCanvas', 'histTip', d.histogram, 'bin', 'count', cssVar('--bar-bg'), false);
  drawBarsCanvas('durHistCanvas', 'durHistTip', d.duration_histogram, 'bin', 'count', cssVar('--accent'), false);
}

document.addEventListener('keydown', (e) => {
  const tag = document.activeElement.tagName;
  if (e.key === '/' && tag !== 'INPUT' && tag !== 'SELECT') {
    e.preventDefault();
    const el = document.getElementById('wlSearch');
    if (el) el.focus();
  } else if ((e.key === 'ArrowDown' || e.key === 'ArrowUp') && tag !== 'INPUT' && tag !== 'SELECT') {
    if (!document.getElementById('view-sheet').classList.contains('hidden') && filteredWatchlist.length) {
      e.preventDefault();
      const pos = filteredWatchlist.findIndex(r => r.index === selectedIdx);
      const nextPos = e.key === 'ArrowDown'
        ? Math.min(filteredWatchlist.length - 1, pos + 1)
        : Math.max(0, pos - 1);
      if (nextPos >= 0) selectBond(filteredWatchlist[nextPos].index);
    }
  }
});

window.addEventListener('resize', () => {
  if (!document.getElementById('view-sheet').classList.contains('hidden')) priceSelected();
  if (!document.getElementById('view-auctions').classList.contains('hidden')) runAuction();
  if (!document.getElementById('view-batch').classList.contains('hidden')) runBatchBench();
});

init();
</script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
def dashboard() -> str:
    return _DASHBOARD_HTML
