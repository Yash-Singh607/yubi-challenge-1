"""Smoke and contract tests for the FastAPI interactive workbench endpoints."""

from fastapi.testclient import TestClient

from bond_engine.web import app

client = TestClient(app)


def test_web_dashboard_and_api_endpoints():
    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "ok"

    r_home = client.get("/")
    assert r_home.status_code == 200
    assert "Parline" in r_home.text

    r_sample = client.get("/api/sample")
    assert r_sample.status_code == 200
    sample = r_sample.json()
    assert len(sample["bonds"]) >= 5
    assert len(sample["demand_books"]) >= 3

    r_price = client.post(
        "/api/price",
        json={"bond": sample["bonds"][0], "market": sample["market"], "shift_bps": 25.0},
    )
    assert r_price.status_code == 200
    p_data = r_price.json()
    assert p_data["pricing"]["dirty_price"] > 0.0
    assert p_data["is_shifted"] is True
    assert p_data["base_clean_price"] > p_data["pricing"]["clean_price"]
    assert len(p_data["cash_flows"]) > 0
    assert len(p_data["zero_curve"]) == 45
    assert "par_rate_pct" in p_data["zero_curve"][0]
    assert len(p_data["market_knots"]) >= 5
    assert len(p_data["key_rate_durations"]) == 7
    assert len(p_data["shock_ladder"]) == 7

    r_blotter = client.get("/api/blotter")
    assert r_blotter.status_code == 200
    assert r_blotter.json()["count"] >= 50

    r_batch = client.post("/api/batch", json={"n_bonds": 500})
    assert r_batch.status_code == 200
    assert r_batch.json()["throughput_bonds_per_sec"] > 0

    r_el = client.post(
        "/api/elasticity",
        json={"demand_book": sample["demand_books"][0], "market": sample["market"]},
    )
    assert r_el.status_code == 200
    el_data = r_el.json()
    assert el_data["clearing"]["clearing_price"] > 0.0
    assert len(el_data["demand_curve"]) == 45

    # Verify pricing works across every bond type in the blotter & all demand books
    blotter_rows = r_blotter.json()["rows"]
    seen_types = set()
    for row in blotter_rows:
        bt = row["bond_type"]
        if bt not in seen_types:
            seen_types.add(bt)
            rp = client.post("/api/price", json={"bond": row["bond"], "market": sample["market"], "shift_bps": 0.0})
            assert rp.status_code == 200
            assert rp.json()["pricing"]["dirty_price"] > 0.0
    assert len(seen_types) >= 6

    for bk in sample["demand_books"]:
        re = client.post("/api/elasticity", json={"demand_book": bk, "market": sample["market"]})
        assert re.status_code == 200
        assert re.json()["clearing"]["clearing_price"] > 0.0
