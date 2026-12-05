"""End-to-end CLI smoke test covering `bond_engine run`."""

import json
from pathlib import Path

from typer.testing import CliRunner

from bond_engine.cli import app


def test_cli_end_to_end_run_generates_valid_report(tmp_path: Path):
    runner = CliRunner()
    out_file = tmp_path / "cli_report.json"
    result = runner.invoke(app, ["run", "--output-file", str(out_file)])
    assert result.exit_code == 0, result.output
    assert out_file.exists()

    payload = json.loads(out_file.read_text(encoding="utf-8"))
    assert payload["instruments_priced_exact"] == 200
    assert len(payload["valuations"]) == 200
    assert len(payload["elasticity_clearing"]) == 3
    assert payload["vectorized_throughput_bonds_per_sec"] > 0
