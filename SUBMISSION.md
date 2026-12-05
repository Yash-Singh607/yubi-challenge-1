**Submission Header:** Problem 1 – High-Precision Bond Pricing Engine  
**Candidate Name:** Yash Pratap Singh  
**Institution & Roll Identifier:** VIT Bhopal University | 23BAI10012  
**GitHub Repository Link:** https://github.com/Yash-Singh607/yubi-challenge-1  
**Target Commit Hash:** 064fa14491043f1df9420db2476c7bfb7e9d3a46  

---

### 1. Problem Definition
Institutional fixed-income platforms require deterministic valuation across complex term sheets, market conventions, embedded optionality, and primary-issuance demand. Textbook calculators omit business-day rolling, stubs, ex-dividend windows, par-curve consistency, and price elasticity of demand. This engine models end-to-end bond pricing, risk analytics, and demand-clearing optimization at high throughput with strict numerical invariants.

### 2. Solution Approach with Usecase
1. **Market Ingestion:** Load a `MarketSnapshot` (U.S. Treasury par curve `2026-12-03` plus rating spreads) and bootstrap zero rates via `YieldCurve`.
2. **Schedule & Convention Resolution:** `TermSheet` inputs resolve through algorithmic calendars (`US_NYSE`, `TARGET`, `INDIA_FIMMDA`) and 7 exact day-count conventions (`ACT/ACT_ICMA`, `ACT/ACT_ISDA`, `ACT/360`, `ACT/365F`, `30/360_US`, `30E/360`, `30E/360_ISDA`).
3. **Valuation & Risk:** Compute clean/dirty price, accrued interest, hybrid Newton-Brent YTM/YTC/YTW, durations, Key-Rate Durations, DV01, convexity, Z/G-spread, and binomial-lattice OAS for callable/putable bonds.
4. **Batch & Elasticity Clearing:** Price 50,000+ instruments via a vectorized 2D NumPy tensor kernel, and optimize primary clearing prices across order-book and parametric demand curves.

**Key Decision Trade-off:** Pure Python with a vectorized 2D NumPy C-kernel was chosen over Rust or Numba/LLVM JIT for live architectural defensibility and cross-OS portability while exceeding 57,000–83,000 bonds/sec.

### 3. User Interface Design
**Parline** (`src/bond_engine/web.py`, `python run.py serve`) provides a full-screen 4-view FastAPI workbench with HiDPI `<canvas>` charting, light/dark themes, a 200-bond live Market Blotter, Tear Sheet with curve-shock morphing and Key-Rate Durations, Primary Auctions clearing, and live Batch Kernel telemetry.

### 4. System Architecture & Technical Approach
- **Curve Bootstrapping (`curves.py`):** Sequential par-to-zero bootstrapping plus 20-step iterative Monotone Cubic (`PchipInterpolator`) refinement recovers input par knots to $<10^{-10}$ without overshoot. NSS calibration uses bounded `least_squares`.
- **Root-Finding & Options (`pricer.py`):** YTM uses damped Newton-Raphson with `brentq` fallback for negative or distressed yields. Callable/putable bonds use an Arrow-Debreu calibrated Ho-Lee lattice (12 steps/year).
- **Vectorized Batch Kernel (`batch_engine.py`):** `build_cash_flows_arrays` packs schedules directly without Pydantic overhead into padded `(B, M)` float64 tensors for C-speed curve lookup, vectorized Newton/bisection, and analytical risk.
- **Price Elasticity (`elasticity.py`):** Computes point/arc elasticity, yield elasticity, clearing price $P^*$, and proceeds-maximizing price across `ORDER_BOOK`, `CONSTANT_ELASTICITY`, and `LOGISTIC` models.

### 5. Invariants, Concurrency & Edge Conditions
Guaranteed invariants verified across 27 automated `pytest` cases:
- **Accounting Identity:** $\text{Dirty} = \text{Clean} + \text{Accrued}$ ($<10^{-10}$), and exact Street-convention par pricing ($P(c) = 100$ to $10^{-12}$).
- **No-Arbitrage Bounds:** $\text{Price}_{\text{callable}} \le \text{Price}_{\text{bullet}} \le \text{Price}_{\text{putable}}$; strict price–yield monotonicity ($\partial P/\partial y < 0$) and positive bullet convexity.
- **Conservation & Determinism:** Amortizing principal repayments sum to `face_value` ($<10^{-10}$); repeated single and batch runs are bitwise identical.
- **Adversarial Edge Cases:** Negative yields (`-1.5%`), distressed quotes (`30.0`), 1-day-to-maturity, 50-year `LONG_FRONT` stubs, ICMA Rule 251 quasi-coupon stubs, Feb-29 EOM preservation, and ex-dividend negative accrued interest.

### 6. Empirical Benchmarks & Performance Metrics
Measured on Windows 11 (Python 3.11.9, NumPy 2.4.2, SciPy 1.17.1) using live U.S. Treasury `2026-12-03` curve and 200 seeded multi-type instruments:
- **End-to-End Pipeline (`python run.py run`):** `3.51s` total (exact 200 bonds in `1.451s` + 10k batch + 3 elasticity clearing books).
- **Exact Single-Bond Latency (incl. OAS lattices):** `p50 = 1.96 ms`, `p95 = 37.95 ms`, `p99 = 72.02 ms`.
- **Vectorized Batch Kernel Throughput:** `83,532 bonds/sec` (`11.97 ms` median at $N=1{,}000$), `59,209 bonds/sec` (`168.89 ms` at $N=10{,}000$), `57,270 bonds/sec` (`873.06 ms` at $N=50{,}000$).

### 7. Trade-Off Analysis & Scalability Limits
- **Trade-Offs:** Padding batch tensors to `(B, M)` trades minor memory overhead (48 MB at 50k×120) for branchless SIMD C execution. Using Ho-Lee over log-normal BDT trades minor tail differences for unconditional stability under negative rates.
- **10× Scale Bottleneck:** At $N=50{,}000$, Python schedule packing (`prepare_batch`) takes `8.06s` versus `0.87s` for the NumPy valuation kernel (~90% prep overhead). At 10× scale (500k bonds), Python schedule iteration becomes the bottleneck.
- **Remediation:** Pre-serialize static cash-flow tensors (`Arrow/Parquet` or shared memory) and parallelize schedule generation across `multiprocessing` workers or a Cython/PyO3 schedule packer.

### 8. AI Assistance Audit Log (Mandatory)
- **Tools Used:** Antigravity (Google DeepMind) engineering assistant.
- **Diagnosed AI Flaws & Fixes:**
  1. **ICMA Rule 251 Stub Reference Period Bug:** `build_cash_flows` initially passed `(a_start, a_end)` instead of quasi-coupon boundaries for `ACT/ACT_ICMA` stubs, inflating short-stub coupons to a full period. *Fix:* Added `quasi_ref_period(...)` in `cashflows.py` and verified short/long stubs in `tests/test_cashflows_and_pricing.py`.
  2. **Non-Portable LLVM Dependency & Escaped JS Strings:** Initial `numba`/`llvmlite` failed under Windows Application Control (`WinError 4551`), and non-raw HTML strings broke embedded JS `\n` escapes. *Fix:* Replaced Numba with a pure vectorized 2D NumPy solver and raw HTML strings validated via `node --check`.
