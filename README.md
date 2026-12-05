# High-Precision Bond Pricing & Price-Elasticity Engine

Deterministic, vectorized fixed-income valuation, risk analytics, OAS lattice pricing, and primary-issuance demand-elasticity clearing engine built for the **Yubi Engineering Campus Challenge (Problem Statement 1)**.

## Architecture & Execution Flow

```text
  MarketSnapshot (US Treasury / Custom Par or Zero Curve)
        │
        ▼
  YieldCurve (Iterative PCHIP / Log-Linear DF / NSS Calibration)
        │
        ├──► Calendar & Day-Count Engine (US_NYSE, TARGET, INDIA_FIMMDA; 7 Day Counts)
        │         │
        │         ▼
        │    Cash-Flow Schedule Builder (Bullet, FRN, Step-Up, Amortizing, Stubs, Ex-Div)
        │         │
        │         ├──► Exact Pricer + Ho-Lee/BDT Binomial OAS Lattice (Callable/Putable)
        │         ├──► Vectorized NumPy Tensor Batch Kernel (62k–121k bonds/sec)
        │         └──► Price Elasticity & Clearing Optimizer (Order Book, Constant-Ed, Logistic)
        │
        ▼
  JSON Valuation Report (output/valuation_report.json) & Optional FastAPI UI
```

## Repository Structure

```text
yubi-challenge-1/
├── README.md
├── SUBMISSION.md
├── Dockerfile
├── Makefile
├── pyproject.toml
├── requirements.lock
├── data/
│   ├── real_yield_curve.json        # Live U.S. Treasury yield curve snapshot (2026-12-03)
│   ├── ust_yield_curve_raw.csv      # Raw 2026 U.S. Treasury par curve history
│   ├── sample_market.json           # Market snapshot with credit spreads
│   ├── sample_bonds.json            # 200 heterogeneous bond term sheets
│   └── sample_demand_books.json     # Order-book & parametric demand elasticity fixtures
├── scripts/
│   ├── fetch_market_data.py         # Fetches real U.S. Treasury / FRED curves
│   └── generate_dataset.py          # Deterministic seeded portfolio & order-book generator
├── src/bond_engine/
│   ├── models.py                    # Strict Pydantic v2 schemas & conventions
│   ├── calendar.py                  # Algorithmic calendars & business-day rolling
│   ├── daycount.py                  # 7 exact day-count conventions (ICMA, ISDA, 30/360, etc.)
│   ├── cashflows.py                 # Schedule generation, stubs, amortization, ex-dividend
│   ├── curves.py                    # Iterative par-curve bootstrapper, PCHIP, Log-Linear DF, NSS
│   ├── pricer.py                    # Exact pricing, hybrid Newton+Brent YTM/YTC/YTW, OAS, Z/G-spread
│   ├── batch_engine.py              # Vectorized 2D NumPy tensor kernel for batch valuation
│   ├── elasticity.py                # Price elasticity of demand & auction clearing optimizer
│   ├── cli.py                       # Typer CLI (run, benchmark, serve)
│   └── web.py                       # Parline FastAPI workbench & HiDPI Canvas UI
├── run.py                           # Zero-setup cross-platform CLI launcher
└── tests/                           # Automated unit, invariant, parity, API & edge-case tests
```

## One-Command Execution

### Local Python (Python 3.11, pinned via `requirements.lock` / `pyproject.toml`)
- **Cross-Platform (No `PYTHONPATH` Needed):**
  ```bash
  python run.py
  ```
- **Linux / macOS / Git Bash:**
  ```bash
  PYTHONPATH=src python -m bond_engine run
  ```
- **Windows Command Prompt (`cmd.exe`):**
  ```bat
  set PYTHONPATH=src&& python -m bond_engine run
  ```
- **Windows PowerShell:**
  ```powershell
  $env:PYTHONPATH="src"; python -m bond_engine run
  ```
*(Or `make run` on Linux/macOS/WSL.)*  
This builds/prices all 200 sample instruments, runs a 10,000-bond vectorized throughput check, solves primary clearing & price elasticity across all demand books, and writes `output/valuation_report.json` in ~3 seconds.

### Docker
```bash
docker build -t yubi-bond-engine . && docker run --rm yubi-bond-engine
```

### Run Automated Invariant & Edge-Case Tests
```bash
PYTHONPATH=src pytest
```

### Run Latency & 50k-Bond Scaling Benchmark
```bash
PYTHONPATH=src python -m bond_engine benchmark --n-bonds 50000
```

### Launch Parline Interactive Web Workbench
```bash
python run.py serve --port 8000
```
Open `http://127.0.0.1:8000` to inspect the 200-bond Market Blotter, Tear Sheet yield curves, Key-Rate Durations, Primary Auction demand clearing, and live Batch Kernel benchmarks.
