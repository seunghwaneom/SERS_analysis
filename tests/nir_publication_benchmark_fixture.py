from __future__ import annotations

from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from sers_core import pipeline
from sers_core.config import (
    AnalysisConfig,
    acquisition_profile_sha256,
    built_in_acquisition_profile,
)


def _sha256(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def _write_corpus(root: Path) -> tuple[np.ndarray, np.ndarray]:
    root.mkdir()
    x = np.linspace(1120.0, 1280.0, 241)
    peak = (
        12.0
        + 0.01 * (x - x[0])
        + 80.0 * np.exp(-0.5 * ((x - 1200.0) / 3.0) ** 2)
        + 0.02 * np.sin(np.arange(x.size))
    )
    flat = 12.0 + 0.01 * (x - x[0])
    observations = root / "observations.npz"
    np.savez(
        observations,
        offsets=np.array([0, x.size, 2 * x.size], dtype=np.int64),
        x=np.concatenate((x, x)),
        y=np.concatenate((peak, flat)),
    )
    records = [
        {
            "record_id": "synthetic-0000-00",
            "case_id": "synthetic-spectrum-grid-v1",
            "kind": "synthetic_recovery_and_intervals",
            "cell_index": 0,
            "replicate_index": 0,
            "shape": "hidden-fixture-label",
            "fwhm_cm1": 6.0,
        },
        {
            "record_id": "synthetic-0000-01",
            "case_id": "synthetic-spectrum-grid-v1",
            "kind": "synthetic_recovery_and_intervals",
            "cell_index": 0,
            "replicate_index": 1,
            "shape": "hidden-fixture-label",
            "fwhm_cm1": 6.0,
        },
    ]
    (root / "records.json").write_text(
        json.dumps(records, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (root / "design.json").write_text(
        '{"hidden_design_factors":["must-not-enter-fit"]}\n',
        encoding="utf-8",
    )
    # Deliberately not an NPZ: prediction may hash this asset but must not load it.
    (root / "truth.npz").write_bytes(b"sealed truth sentinel")
    assets = ("observations.npz", "records.json", "design.json", "truth.npz")
    manifest = {
        "schema_version": 1,
        "generator_version": "fixture",
        "protocol_sha256": "a" * 64,
        "record_count": 2,
        "case_record_counts": {"synthetic-spectrum-grid-v1": 2},
        "asset_sha256": {
            name: _sha256(root / name)
            for name in assets
        },
    }
    (root / "manifest.json").write_text(
        json.dumps(manifest, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return x, peak


def _config(root: Path) -> AnalysisConfig:
    profile = built_in_acquisition_profile()
    return AnalysisConfig(
        base_dir=str(root),
        acquisition_profile=profile,
        acquisition_profile_sha256=acquisition_profile_sha256(profile),
        profile_source_kind="built_in",
        profile_base_id=profile.profile_id,
        fit_attempts=1,
        fit_maxfev=1800,
        assessment_fit_attempts=1,
        assessment_fit_maxfev=1000,
        despike_enabled=False,
        spectrum_normalization="none",
        random_seed=0,
        verbose=False,
    )


def _request(root: Path):
    # Import the callable before the lazy request/result types.
    fit_benchmark = pipeline.fit_publication_benchmark
    from sers_core.nir_publication_benchmark_types import (
        BenchmarkSeal,
        PublicationBenchmarkFitRequest,
    )

    config = _config(root)
    return fit_benchmark, PublicationBenchmarkFitRequest(
        corpus_root=root,
        corpus_manifest_sha256=_sha256(root / "manifest.json"),
        config=config,
        baseline_specs=(
            config.acquisition_profile.discovery.baseline,
        ),
        seal=BenchmarkSeal(
            record_count=2,
            point_count=482,
            case_record_counts=(
                ("synthetic-spectrum-grid-v1", 2),
            ),
        ),
        max_workers=1,
    )
