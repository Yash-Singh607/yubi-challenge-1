"""Deterministic generator for sample market, complex bond portfolios, and demand books."""

from __future__ import annotations

import json
from datetime import date, datetime, timedelta
from pathlib import Path
import random

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def build_sample_market() -> dict:
    real_path = DATA_DIR / "real_yield_curve.json"
    if real_path.exists():
        real = json.loads(real_path.read_text(encoding="utf-8"))
        # Convert MM/DD/YYYY -> YYYY-MM-DD
        dt = datetime.strptime(real["as_of_date"], "%m/%d/%Y").date()
        points = [{"tenor_years": p["tenor_years"], "rate": p["par_yield"]} for p in real["par_curve"]]
    else:
        dt = date(2026, 12, 3)
        points = [
            {"tenor_years": 0.25, "rate": 0.0434},
            {"tenor_years": 0.5, "rate": 0.0452},
            {"tenor_years": 1.0, "rate": 0.0471},
            {"tenor_years": 2.0, "rate": 0.0486},
            {"tenor_years": 5.0, "rate": 0.0492},
            {"tenor_years": 10.0, "rate": 0.0508},
            {"tenor_years": 30.0, "rate": 0.0542},
        ]

    return {
        "as_of_date": dt.isoformat(),
        "curve_type": "PAR",
        "compounding_frequency": 2,
        "interpolation": "MONOTONE_CUBIC",
        "points": points,
        "credit_spreads_bps": {
            "SOVEREIGN": 0.0,
            "AAA": 35.0,
            "AA+": 55.0,
            "AA": 75.0,
            "A": 115.0,
            "BBB": 175.0,
            "BB": 340.0,
        },
        "short_rate_vol": 0.012,
    }


def generate_sample_bonds(as_of: date, n_bonds: int = 200, seed: int = 42) -> list[dict]:
    rng = random.Random(seed)
    day_counts = [
        "ACT/ACT_ICMA",
        "ACT/ACT_ISDA",
        "ACT/360",
        "ACT/365F",
        "30/360_US",
        "30E/360",
        "30E/360_ISDA",
    ]
    calendars = ["US_NYSE", "TARGET", "INDIA_FIMMDA", "WEEKENDS_ONLY"]
    bday_convs = ["MODIFIED_FOLLOWING", "FOLLOWING", "PRECEDING", "UNADJUSTED"]
    ratings = ["SOVEREIGN", "AAA", "AA+", "AA", "A", "BBB", "BB"]
    bond_types = ["FIXED", "ZERO_COUPON", "FLOATING", "STEP_UP", "AMORTIZING", "CALLABLE", "PUTABLE"]
    stubs = ["SHORT_FRONT", "LONG_FRONT", "SHORT_BACK", "LONG_BACK"]

    bonds: list[dict] = []

    # Showcase canonical structures first
    bonds.append({
        "bond_id": "UST-10Y-BENCHMARK",
        "bond_type": "FIXED",
        "face_value": 100.0,
        "issue_date": (as_of - timedelta(days=180)).isoformat(),
        "maturity_date": date(as_of.year + 10, as_of.month, 15).isoformat(),
        "coupon_rate": 0.0508,
        "frequency": 2,
        "day_count": "ACT/ACT_ICMA",
        "business_day_convention": "FOLLOWING",
        "calendar": "US_NYSE",
        "rating": "SOVEREIGN",
        "sector": "TREASURY",
    })
    bonds.append({
        "bond_id": "YUBI-IND-CORP-CALLABLE-5Y",
        "bond_type": "CALLABLE",
        "face_value": 100.0,
        "issue_date": (as_of - timedelta(days=120)).isoformat(),
        "maturity_date": date(as_of.year + 5, 6, 30).isoformat(),
        "coupon_rate": 0.0725,
        "frequency": 2,
        "day_count": "ACT/365F",
        "business_day_convention": "MODIFIED_FOLLOWING",
        "calendar": "INDIA_FIMMDA",
        "rating": "AA",
        "sector": "NBFC",
        "call_schedule": [
            {"exercise_date": date(as_of.year + 2, 6, 30).isoformat(), "strike_price": 101.5},
            {"exercise_date": date(as_of.year + 3, 6, 30).isoformat(), "strike_price": 100.5},
            {"exercise_date": date(as_of.year + 4, 6, 30).isoformat(), "strike_price": 100.0},
        ],
    })
    bonds.append({
        "bond_id": "YUBI-AMORT-ABS-4Y",
        "bond_type": "AMORTIZING",
        "face_value": 100.0,
        "issue_date": (as_of - timedelta(days=60)).isoformat(),
        "maturity_date": date(as_of.year + 4, 3, 31).isoformat(),
        "coupon_rate": 0.068,
        "frequency": 4,
        "day_count": "ACT/360",
        "business_day_convention": "MODIFIED_FOLLOWING",
        "calendar": "INDIA_FIMMDA",
        "equal_amortization": True,
        "rating": "AA+",
        "sector": "SECURITIZED",
    })
    bonds.append({
        "bond_id": "EU-FRN-SOFR-3Y",
        "bond_type": "FLOATING",
        "face_value": 100.0,
        "issue_date": (as_of - timedelta(days=45)).isoformat(),
        "maturity_date": date(as_of.year + 3, 9, 30).isoformat(),
        "coupon_rate": 0.05,
        "frequency": 4,
        "day_count": "ACT/360",
        "business_day_convention": "MODIFIED_FOLLOWING",
        "calendar": "TARGET",
        "floating_spread_bps": 135.0,
        "floating_floor": 0.035,
        "floating_cap": 0.085,
        "index_fixing_rate": 0.0452,
        "rating": "A",
        "sector": "BANKING",
    })
    bonds.append({
        "bond_id": "STEP-UP-INFRA-6Y",
        "bond_type": "STEP_UP",
        "face_value": 100.0,
        "issue_date": (as_of - timedelta(days=90)).isoformat(),
        "maturity_date": date(as_of.year + 6, 12, 15).isoformat(),
        "coupon_rate": 0.055,
        "frequency": 2,
        "day_count": "30/360_US",
        "business_day_convention": "MODIFIED_FOLLOWING",
        "calendar": "US_NYSE",
        "step_schedule": [
            {"effective_date": (as_of - timedelta(days=90)).isoformat(), "coupon_rate": 0.055},
            {"effective_date": date(as_of.year + 2, 12, 15).isoformat(), "coupon_rate": 0.065},
            {"effective_date": date(as_of.year + 4, 12, 15).isoformat(), "coupon_rate": 0.075},
        ],
        "rating": "BBB",
        "sector": "INFRASTRUCTURE",
    })
    bonds.append({
        "bond_id": "STRIPS-ZERO-10Y",
        "bond_type": "ZERO_COUPON",
        "face_value": 100.0,
        "issue_date": (as_of - timedelta(days=10)).isoformat(),
        "maturity_date": date(as_of.year + 10, 11, 15).isoformat(),
        "coupon_rate": 0.0,
        "frequency": 0,
        "day_count": "ACT/ACT_ISDA",
        "business_day_convention": "UNADJUSTED",
        "calendar": "US_NYSE",
        "rating": "AAA",
        "sector": "SOVEREIGN_STRIP",
    })
    bonds.append({
        "bond_id": "PUTABLE-CORP-5Y",
        "bond_type": "PUTABLE",
        "face_value": 100.0,
        "issue_date": (as_of - timedelta(days=30)).isoformat(),
        "maturity_date": date(as_of.year + 5, 11, 15).isoformat(),
        "coupon_rate": 0.058,
        "frequency": 2,
        "day_count": "30E/360",
        "business_day_convention": "MODIFIED_FOLLOWING",
        "calendar": "TARGET",
        "rating": "A",
        "sector": "INDUSTRIAL",
        "put_schedule": [
            {"exercise_date": date(as_of.year + 2, 11, 15).isoformat(), "strike_price": 99.5},
            {"exercise_date": date(as_of.year + 3, 11, 15).isoformat(), "strike_price": 100.0},
        ],
    })

    for i in range(len(bonds), n_bonds):
        btype = bond_types[i % len(bond_types)]
        years_to_mat = rng.choice([1, 2, 3, 5, 7, 10, 15, 20])
        issue_offset = rng.randint(15, 500)
        issue_dt = as_of - timedelta(days=issue_offset)
        mat_yr = as_of.year + years_to_mat
        mat_mo = rng.randint(1, 12)
        mat_day = rng.choice([15, 28, 30, 31])
        while True:
            try:
                mat_dt = date(mat_yr, mat_mo, mat_day)
                break
            except ValueError:
                mat_day -= 1

        freq = 0 if btype == "ZERO_COUPON" else rng.choice([1, 2, 4])
        coupon = 0.0 if btype == "ZERO_COUPON" else round(rng.uniform(0.035, 0.095), 4)
        entry: dict = {
            "bond_id": f"BOND-{i:04d}-{btype[:4]}",
            "bond_type": btype,
            "face_value": 100.0,
            "issue_date": issue_dt.isoformat(),
            "maturity_date": mat_dt.isoformat(),
            "coupon_rate": coupon,
            "frequency": freq,
            "day_count": rng.choice(day_counts),
            "business_day_convention": rng.choice(bday_convs),
            "calendar": rng.choice(calendars),
            "stub_type": rng.choice(stubs),
            "ex_dividend_days": rng.choice([0, 0, 0, 5, 7]),
            "rating": rng.choice(ratings),
            "sector": rng.choice(["CORPORATE", "NBFC", "BANKING", "INFRA", "SOVEREIGN"]),
        }
        if btype == "FLOATING":
            entry["floating_spread_bps"] = round(rng.uniform(40.0, 260.0), 1)
            entry["floating_floor"] = 0.025
            entry["floating_cap"] = 0.11
            entry["index_fixing_rate"] = 0.045
        elif btype == "STEP_UP":
            mid_yr = as_of.year + max(1, years_to_mat // 2)
            entry["step_schedule"] = [
                {"effective_date": issue_dt.isoformat(), "coupon_rate": coupon},
                {"effective_date": date(mid_yr, mat_dt.month, min(28, mat_dt.day)).isoformat(), "coupon_rate": round(coupon + 0.0125, 4)},
            ]
        elif btype == "AMORTIZING":
            entry["equal_amortization"] = True
        elif btype == "CALLABLE" and years_to_mat >= 3:
            c_yr = as_of.year + max(1, years_to_mat // 2)
            entry["call_schedule"] = [
                {"exercise_date": date(c_yr, mat_dt.month, min(28, mat_dt.day)).isoformat(), "strike_price": 101.0},
                {"exercise_date": date(c_yr + 1, mat_dt.month, min(28, mat_dt.day)).isoformat(), "strike_price": 100.0},
            ]
        elif btype == "PUTABLE" and years_to_mat >= 3:
            p_yr = as_of.year + max(1, years_to_mat // 2)
            entry["put_schedule"] = [
                {"exercise_date": date(p_yr, mat_dt.month, min(28, mat_dt.day)).isoformat(), "strike_price": 99.5},
            ]
        bonds.append(entry)

    return bonds


def generate_sample_demand_books(bonds: list[dict]) -> list[dict]:
    bond_map = {b["bond_id"]: b for b in bonds}
    b0 = bond_map["UST-10Y-BENCHMARK"]
    b1 = bond_map["YUBI-IND-CORP-CALLABLE-5Y"]
    b2 = bond_map["YUBI-AMORT-ABS-4Y"]

    return [
        {
            "issue_id": "PRIMARY-AUCTION-ORDERBOOK-10Y",
            "bond": b0,
            "target_issue_amount": 5_000_000.0,
            "min_price": 92.0,
            "max_price": 106.0,
            "model_type": "ORDER_BOOK",
            "orders": [
                {"investor_id": "INS-PENSION-01", "price": 101.25, "quantity": 900_000.0},
                {"investor_id": "INS-SOVEREIGN-02", "price": 100.60, "quantity": 1_400_000.0},
                {"investor_id": "INS-MUTUAL-03", "price": 100.10, "quantity": 1_500_000.0},
                {"investor_id": "INS-BANK-04", "yield_rate": 0.0512, "quantity": 1_750_000.0},
                {"investor_id": "INS-HF-05", "yield_rate": 0.0525, "quantity": 2_200_000.0},
                {"investor_id": "INS-DISTRESSED-06", "price": 97.50, "quantity": 3_000_000.0},
            ],
        },
        {
            "issue_id": "CONST-ELASTICITY-NBFC-5Y",
            "bond": b1,
            "target_issue_amount": 2_500_000.0,
            "min_price": 90.0,
            "max_price": 108.0,
            "model_type": "CONSTANT_ELASTICITY",
            "base_quantity": 2_800_000.0,
            "reference_price": 100.0,
            "elasticity_epsilon": 5.2,
        },
        {
            "issue_id": "LOGISTIC-DEMAND-ABS-4Y",
            "bond": b2,
            "target_issue_amount": 3_200_000.0,
            "min_price": 94.0,
            "max_price": 105.0,
            "model_type": "LOGISTIC",
            "base_quantity": 3_500_000.0,
            "reference_price": 100.5,
            "logistic_steepness": 0.45,
        },
    ]


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    market = build_sample_market()
    as_of = date.fromisoformat(market["as_of_date"])
    bonds = generate_sample_bonds(as_of, n_bonds=200, seed=42)
    books = generate_sample_demand_books(bonds)

    (DATA_DIR / "sample_market.json").write_text(json.dumps(market, indent=2), encoding="utf-8")
    (DATA_DIR / "sample_bonds.json").write_text(json.dumps(bonds, indent=2), encoding="utf-8")
    (DATA_DIR / "sample_demand_books.json").write_text(json.dumps(books, indent=2), encoding="utf-8")
    print(f"Generated sample_market.json, sample_bonds.json ({len(bonds)} bonds), sample_demand_books.json ({len(books)} books).")


if __name__ == "__main__":
    main()
