"""Command-line interface for end-to-end execution, benchmarking, and web workbench."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Optional

import numpy as np
import orjson
import typer
import uvicorn
from rich.console import Console
from rich.table import Table

from bond_engine.batch_engine import prepare_batch, price_batch
from bond_engine.curves import YieldCurve
from bond_engine.elasticity import analyze_demand_clearing
from bond_engine.models import DemandBook, MarketSnapshot, TermSheet
from bond_engine.pricer import price_bond

app = typer.Typer(help="Yubi High-Precision Bond Pricing & Elasticity Engine")
console = Console()

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
DEFAULT_DATA = ROOT_DIR / "data"
DEFAULT_OUT = ROOT_DIR / "output"


def _load_inputs(
    market_path: Path,
    bonds_path: Path,
    demand_path: Optional[Path] = None,
) -> tuple[MarketSnapshot, list[TermSheet], list[DemandBook]]:
    market = MarketSnapshot.model_validate(orjson.loads(market_path.read_bytes()))
    bonds = [TermSheet.model_validate(item) for item in orjson.loads(bonds_path.read_bytes())]
    books: list[DemandBook] = []
    if demand_path and demand_path.exists():
        books = [DemandBook.model_validate(item) for item in orjson.loads(demand_path.read_bytes())]
    return market, bonds, books


@app.command()
def run(
    market_file: Path = typer.Option(DEFAULT_DATA / "sample_market.json", help="Market snapshot JSON"),
    bonds_file: Path = typer.Option(DEFAULT_DATA / "sample_bonds.json", help="Bond term sheets JSON"),
    demand_file: Path = typer.Option(DEFAULT_DATA / "sample_demand_books.json", help="Demand books JSON"),
    output_file: Path = typer.Option(DEFAULT_OUT / "valuation_report.json", help="Output JSON report path"),
) -> None:
    """Run end-to-end deterministic pricing, Numba batch throughput check, and elasticity clearing."""
    t_total_start = time.perf_counter()
    market, bonds, books = _load_inputs(market_file, bonds_file, demand_file)
    curve = YieldCurve.from_market_snapshot(market)

    # 1. Exact deterministic single-bond pricing across all sample instruments
    t_exact_start = time.perf_counter()
    results = [price_bond(b, market, curve) for b in bonds]
    t_exact = time.perf_counter() - t_exact_start

    bond_tbl = Table(title=f"Deterministic Bond Valuation (Showcase of {len(results)} Instruments)")
    bond_tbl.add_column("Bond ID", style="cyan")
    bond_tbl.add_column("Dirty", justify="right")
    bond_tbl.add_column("Clean", justify="right")
    bond_tbl.add_column("Accrued", justify="right")
    bond_tbl.add_column("YTM (%)", justify="right")
    bond_tbl.add_column("ModDur", justify="right")
    bond_tbl.add_column("DV01", justify="right")
    bond_tbl.add_column("OAS (bps)", justify="right")

    for r in results[:10]:
        ytm_str = f"{r.ytm * 100:.3f}" if r.ytm is not None else "-"
        oas_str = f"{r.oas_bps:.1f}" if r.oas_bps is not None else "-"
        bond_tbl.add_row(
            r.bond_id,
            f"{r.dirty_price:.4f}",
            f"{r.clean_price:.4f}",
            f"{r.accrued_interest:.4f}",
            ytm_str,
            f"{r.modified_duration:.3f}",
            f"{r.dv01:.5f}",
            oas_str,
        )
    console.print(bond_tbl)

    # 2. Vectorized NumPy batch throughput check on 10,000 bonds
    expanded = [bonds[i % len(bonds)] for i in range(10_000)]
    batch = prepare_batch(expanded, market, curve)
    _ = price_batch(batch)  # Warmup
    t_b0 = time.perf_counter()
    batch_out = price_batch(batch)
    t_batch = time.perf_counter() - t_b0
    throughput = len(expanded) / max(1e-9, t_batch)

    # 3. Price Elasticity of Demand & Clearing Optimization
    clearing_results = [analyze_demand_clearing(bk, market, curve) for bk in books]
    if clearing_results:
        el_tbl = Table(title="Price Elasticity of Demand & Primary Clearing Results")
        el_tbl.add_column("Issue ID", style="green")
        el_tbl.add_column("Model")
        el_tbl.add_column("Clear Price", justify="right")
        el_tbl.add_column("Clear Yield (%)", justify="right")
        el_tbl.add_column("BTC", justify="right")
        el_tbl.add_column("Point Ed", justify="right")
        el_tbl.add_column("Yield Ey", justify="right")
        el_tbl.add_column("Max Proceeds Price", justify="right")
        for c in clearing_results:
            cy = f"{c.clearing_yield * 100:.3f}" if c.clearing_yield is not None else "-"
            el_tbl.add_row(
                c.issue_id,
                c.model_type,
                f"{c.clearing_price:.4f}",
                cy,
                f"{c.bid_to_cover_ratio:.2f}x",
                f"{c.point_price_elasticity:.3f}",
                f"{c.yield_elasticity:.3f}",
                f"{c.proceeds_maximizing_price:.2f}",
            )
        console.print(el_tbl)

    output_file.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "as_of_date": market.as_of_date.isoformat(),
        "instruments_priced_exact": len(results),
        "exact_engine_seconds": round(t_exact, 4),
        "vectorized_batch_10k_seconds": round(t_batch, 5),
        "vectorized_throughput_bonds_per_sec": round(throughput, 1),
        "vectorized_mean_clean_price": round(float(np.mean(batch_out["clean_price"])), 6),
        "valuations": [r.model_dump(mode="json") for r in results],
        "elasticity_clearing": [c.model_dump(mode="json") for c in clearing_results],
    }
    output_file.write_bytes(orjson.dumps(report, option=orjson.OPT_INDENT_2))

    elapsed = time.perf_counter() - t_total_start
    console.print(
        f"[bold green]Completed end-to-end run in {elapsed:.2f}s[/bold green] | "
        f"Exact: {len(results)} bonds in {t_exact:.3f}s | "
        f"Vectorized Batch (10k): {throughput:,.0f} bonds/sec | "
        f"Report -> {output_file}"
    )


@app.command()
def benchmark(
    market_file: Path = typer.Option(DEFAULT_DATA / "sample_market.json"),
    bonds_file: Path = typer.Option(DEFAULT_DATA / "sample_bonds.json"),
    n_bonds: int = typer.Option(50_000, help="Batch size for throughput benchmark"),
) -> None:
    """Measure exact per-bond latency percentiles (p50/p95/p99) and Numba batch throughput at scale."""
    market, bonds, _ = _load_inputs(market_file, bonds_file)
    curve = YieldCurve.from_market_snapshot(market)

    # Single-bond latency distribution
    latencies_us: list[float] = []
    for b in bonds:
        t0 = time.perf_counter_ns()
        _ = price_bond(b, market, curve)
        latencies_us.append((time.perf_counter_ns() - t0) / 1_000.0)
    arr = np.array(latencies_us)
    console.print(
        f"Exact Single-Bond Latency (us, n={len(bonds)}): "
        f"p50={np.percentile(arr, 50):.1f}us, "
        f"p95={np.percentile(arr, 95):.1f}us, "
        f"p99={np.percentile(arr, 99):.1f}us"
    )

    # Vectorized kernel scaling across 1k, 10k, n_bonds
    for size in (1_000, 10_000, n_bonds):
        expanded = [bonds[i % len(bonds)] for i in range(size)]
        t_prep0 = time.perf_counter()
        batch = prepare_batch(expanded, market, curve)
        t_prep = time.perf_counter() - t_prep0
        _ = price_batch(batch)  # Warmup

        runs_ms = []
        for _ in range(5):
            t0 = time.perf_counter()
            _ = price_batch(batch)
            runs_ms.append((time.perf_counter() - t0) * 1_000.0)
        med_ms = float(np.median(runs_ms))
        tps = size / (med_ms / 1_000.0)
        console.print(
            f"Vectorized Batch (N={size:>6,}): prep={t_prep*1000:.1f}ms | "
            f"kernel_median={med_ms:.2f}ms | throughput={tps:,.0f} bonds/sec"
        )


@app.command()
def serve(
    host: str = typer.Option("127.0.0.1"),
    port: int = typer.Option(8000),
) -> None:
    """Launch the local FastAPI interactive bond pricing & elasticity workbench."""
    browser_host = "127.0.0.1" if host == "0.0.0.0" else host
    console.print(
        f"[bold green]Yubi Bond Pricing & Elasticity Workbench:[/bold green] "
        f"http://{browser_host}:{port}  (Docs: http://{browser_host}:{port}/docs)"
    )
    uvicorn.run("bond_engine.web:app", host=host, port=port, reload=False)
