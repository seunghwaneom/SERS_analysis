from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.run_cc_mechanism_validation import generate_series, run_protocol


def test_unsupported_family_cannot_generate_or_partially_publish(tmp_path):
    source = Path(__file__).resolve().parents[1] / "scripts" / "cc_mechanism_synthetic_protocol.json"
    protocol = json.loads(source.read_text(encoding="utf-8"))
    invalid = dict(protocol["scenarios"][2], family="E-raito")
    with pytest.raises(ValueError, match="Unsupported generating"):
        generate_series(protocol, invalid, 31, tmp_path / "inputs")

    # A late invalid scenario must be rejected before the first valid one runs.
    protocol["scenarios"] = [protocol["scenarios"][0], invalid]
    protocol["replicates_per_scenario"] = 1
    protocol["model_settings"]["max_nfev"] = 1
    manifest = tmp_path / "protocol.json"
    manifest.write_text(json.dumps(protocol), encoding="utf-8")
    output = tmp_path / "analysis"
    with pytest.raises(ValueError, match="Unsupported generating"):
        run_protocol(manifest, output)
    assert not output.exists()
