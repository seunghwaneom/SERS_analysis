"""Prepare, freeze or diagnose NIR publication protocols."""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Callable

from sers_core.types import CancelCheck

from .contracts import CLIOutcome, CLIUsageError
from .nir_request import resolve_staged_nir_request
from .profile_options import _require_staged_profile_provider
from .source_scope import _staged_candidate_source_paths, normalize_analysis_type


def run_publication(
    args: argparse.Namespace,
    progress_callback: Callable[[str, int, int], None] | None,
    cancel_check: CancelCheck | None,
) -> CLIOutcome | None:
    if getattr(args, "publication_phase", None) == "prepare-validation":
        if normalize_analysis_type(getattr(args, "analysis_type", "nir")) != "nir":
            raise CLIUsageError(
                "--publication-phase prepare-validation requires NIR analysis."
            )
        if not getattr(args, "publication_output", None):
            raise CLIUsageError(
                "--publication-phase prepare-validation requires "
                "--publication-output DIRECTORY."
            )
        if not getattr(args, "frozen_protocol", None):
            raise CLIUsageError(
                "--publication-phase prepare-validation requires "
                "--frozen-protocol JSON."
            )
        from sers_core.nir_publication_corpus import (
            PublicationCorpusError,
            prepare_validation_corpus,
        )

        try:
            result = prepare_validation_corpus(
                Path(args.publication_output),
                Path(args.frozen_protocol),
            )
        except PublicationCorpusError as exc:
            raise CLIUsageError(str(exc)) from exc
        print(f"VALIDATION_CORPUS: {result.output_path}")
        return CLIOutcome(0, result, None, None, None)
    if getattr(args, "publication_phase", None) == "freeze":
        if normalize_analysis_type(getattr(args, "analysis_type", "nir")) != "nir":
            raise CLIUsageError("--publication-phase freeze requires NIR analysis.")
        if not getattr(args, "publication_output", None):
            raise CLIUsageError("--publication-phase freeze requires --publication-output DIRECTORY.")
        if not getattr(args, "protocol_input", None):
            raise CLIUsageError("--publication-phase freeze requires --protocol-input JSON.")
        from sers_core.nir_publication_protocol import (
            PublicationProtocolError,
            freeze_publication_protocol,
        )

        try:
            result = freeze_publication_protocol(Path(args.publication_output), Path(args.protocol_input))
        except PublicationProtocolError as exc:
            raise CLIUsageError(str(exc)) from exc
        print(f"FROZEN_PUBLICATION_PROTOCOL: {result.output_path}")
        return CLIOutcome(0, result, None, None, None)
    if getattr(args, "publication_phase", None) == "diagnose":
        if normalize_analysis_type(getattr(args, "analysis_type", "nir")) != "nir":
            raise CLIUsageError("--publication-phase diagnose requires NIR analysis.")
        if not getattr(args, "publication_output", None):
            raise CLIUsageError(
                "--publication-phase diagnose requires --publication-output DIRECTORY."
            )
        from sers_core.nir_publication_diagnostics import run_publication_diagnosis
        from sers_core.run_spec import nir_run_spec_to_analysis_config

        data_root = Path(args.data_root).expanduser().resolve()
        source_paths = _staged_candidate_source_paths(args, data_root)
        if len(source_paths) != 1:
            raise CLIUsageError(
                "--publication-phase diagnose currently requires exactly one source root."
            )
        run_spec, _ = resolve_staged_nir_request(args, source_paths=source_paths)
        _require_staged_profile_provider(run_spec.acquisition_profile)
        config = nir_run_spec_to_analysis_config(run_spec, base_dir=source_paths[0])
        result = run_publication_diagnosis(
            Path(source_paths[0]),
            Path(args.publication_output),
            config,
            progress_callback=progress_callback,
            cancel_check=cancel_check,
        )
        print(f"PUBLICATION_DIAGNOSTIC: {result.output_path}")
        return CLIOutcome(0, result, config, run_spec, None)
    return None
