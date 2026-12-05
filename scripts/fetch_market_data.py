"""Fetch real public yield curve data (U.S. Treasury / FRED) into data/."""

from __future__ import annotations

import csv
import io
import json
from datetime import datetime, timezone
from pathlib import Path
import requests

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

TREASURY_TENORS = {
    "1 Mo": 1.0 / 12.0,
    "2 Mo": 2.0 / 12.0,
    "3 Mo": 3.0 / 12.0,
    "4 Mo": 4.0 / 12.0,
    "6 Mo": 6.0 / 12.0,
    "1 Yr": 1.0,
    "2 Yr": 2.0,
    "3 Yr": 3.0,
    "5 Yr": 5.0,
    "7 Yr": 7.0,
    "10 Yr": 10.0,
    "20 Yr": 20.0,
    "30 Yr": 30.0,
}

FRED_SERIES = [
    ("DGS1MO", 1.0 / 12.0),
    ("DGS3MO", 3.0 / 12.0),
    ("DGS6MO", 6.0 / 12.0),
    ("DGS1", 1.0),
    ("DGS2", 2.0),
    ("DGS3", 3.0),
    ("DGS5", 5.0),
    ("DGS7", 7.0),
    ("DGS10", 10.0),
    ("DGS20", 20.0),
    ("DGS30", 30.0),
]


def fetch_ust_yield_curve() -> dict | None:
    year = datetime.now(timezone.utc).year
    for yr in (year, year - 1, 2025, 2024):
        url = (
            f"https://home.treasury.gov/resource-center/data-chart-center/"
            f"interest-rates/daily-treasury-rates.csv/{yr}/all"
            f"?type=daily_treasury_yield_curve&field_tdr_date_value={yr}&page&_format=csv"
        )
        try:
            resp = requests.get(url, timeout=15, headers={"User-Agent": "Mozilla/5.0"})
            if resp.status_code == 200 and "Date" in resp.text[:200]:
                rows = list(csv.DictReader(io.StringIO(resp.text)))
                if rows:
                    (DATA_DIR / "ust_yield_curve_raw.csv").write_text(resp.text, encoding="utf-8")
                    latest = rows[0]
                    points = []
                    for col, tenor in TREASURY_TENORS.items():
                        val = latest.get(col, "").strip()
                        if val:
                            points.append({"tenor_years": round(tenor, 6), "par_yield": float(val) / 100.0})
                    if len(points) >= 5:
                        return {
                            "source": "U.S. Department of the Treasury",
                            "url": url,
                            "as_of_date": latest["Date"],
                            "history_rows": len(rows),
                            "par_curve": sorted(points, key=lambda x: x["tenor_years"]),
                            "recent_snapshots": _extract_snapshots(rows[:10]),
                        }
        except Exception:
            continue
    return None


def _extract_snapshots(rows: list[dict]) -> list[dict]:
    snaps = []
    for r in rows:
        pts = []
        for col, tenor in TREASURY_TENORS.items():
            val = r.get(col, "").strip()
            if val:
                pts.append({"tenor_years": round(tenor, 6), "par_yield": float(val) / 100.0})
        if pts:
            snaps.append({"date": r["Date"], "points": sorted(pts, key=lambda x: x["tenor_years"])})
    return snaps


def fetch_fred_curve() -> dict | None:
    points = []
    as_of = None
    for sid, tenor in FRED_SERIES:
        url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}"
        try:
            resp = requests.get(url, timeout=15)
            if resp.status_code == 200:
                lines = [ln.strip() for ln in resp.text.splitlines() if ln.strip()]
                for ln in reversed(lines[1:]):
                    dt, val = ln.split(",", 1)
                    if val not in ("", "."):
                        points.append({"tenor_years": round(tenor, 6), "par_yield": float(val) / 100.0})
                        if as_of is None:
                            as_of = dt
                        break
        except Exception:
            continue
    if len(points) >= 5:
        return {
            "source": "FRED (Federal Reserve Economic Data)",
            "as_of_date": as_of,
            "par_curve": sorted(points, key=lambda x: x["tenor_years"]),
        }
    return None


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    result = fetch_ust_yield_curve()
    if result is None:
        result = fetch_fred_curve()
    if result is None:
        raise RuntimeError("Failed to fetch real yield curve data from Treasury and FRED.")

    out_path = DATA_DIR / "real_yield_curve.json"
    out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"Saved real market curve from {result['source']} (as_of={result['as_of_date']}) -> {out_path}")


if __name__ == "__main__":
    main()
