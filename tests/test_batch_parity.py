"""Parity tests between exact single-bond pricer and Numba @njit batch kernel."""

import json
from pathlib import Path
import numpy as np

from bond_engine.batch_engine import prepare_batch, price_batch
from bond_engine.curves import YieldCurve
from bond_engine.models import BondType, InterpolationMethod, MarketSnapshot, TermSheet
from bond_engine.pricer import price_bond

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def test_vectorized_batch_exact_parity_and_determinism():
    market = MarketSnapshot.model_validate(
        json.loads((DATA_DIR / "sample_market.json").read_text(encoding="utf-8"))
    )
    # Under LOG_LINEAR_DF on non-option bonds, Numba kernel matches exact pricer tightly
    market_ll = market.model_copy(update={"interpolation": InterpolationMethod.LOG_LINEAR_DF})
    yc = YieldCurve.from_market_snapshot(market_ll)
    all_bonds = [
        TermSheet.model_validate(b)
        for b in json.loads((DATA_DIR / "sample_bonds.json").read_text(encoding="utf-8"))
    ]
    non_opt = [b for b in all_bonds if b.bond_type not in (BondType.CALLABLE, BondType.PUTABLE)][:60]

    exact_res = [price_bond(b, market_ll, yc) for b in non_opt]
    batch = prepare_batch(non_opt, market_ll, yc)
    out1 = price_batch(batch)
    out2 = price_batch(batch)

    # Bitwise determinism across repeated batch runs
    assert np.array_equal(out1["dirty_price"], out2["dirty_price"])
    assert np.array_equal(out1["ytm"], out2["ytm"])

    # Tight numerical parity against exact engine
    for i, er in enumerate(exact_res):
        assert abs(out1["dirty_price"][i] - er.dirty_price) < 5e-4
        assert abs(out1["clean_price"][i] - er.clean_price) < 5e-4
        if er.ytm is not None:
            assert abs(out1["ytm"][i] - er.ytm) < 1e-5
            assert abs(out1["dv01"][i] - er.dv01) < 1e-5
