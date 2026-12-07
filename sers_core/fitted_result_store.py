"""Save resolved single fits and combine checked saved packages for plotting.

Single fits use the existing comparison package, so each saved folder is also
readable by the normal comparison loader. No replay path reads ASC or fits data.
"""

from __future__ import annotations

from dataclasses import replace
from hashlib import sha256
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import MappingProxyType
from typing import Sequence

from ._atomic_publication import _atomic_rename_noreplace
from .comparison_plot_evidence import encode_comparison_plot_result
from .multicohort_store import ComparisonStore, StoredComparison, load_comparison
from .multicohort_summary import summarize_cohort
from .multicohort_types import CohortEntry, ComparisonRequest
from .scenarios import analysis_plan_to_dict
from .spot_summary import summary_cohort_id
from .types import AnalysisResult, canonical_json_bytes


def fitted_cohort(result: AnalysisResult) -> CohortEntry:
    """Retain literal admitted metadata; never infer a missing metal or date."""
    sources = result.source_records or result.raw_records
    identities = {
        (summary_cohort_id(record), record.metadata.get("sam_compound"),
         record.metadata.get("date_dir"), record.metadata.get("metal_group_path"))
        for record in sources
    }
    if len(identities) != 1:
        raise ValueError("Save one fitted experiment cohort at a time.")
    folder, molecule, date, metal = identities.pop()
    if not molecule or not date:
        raise ValueError("The fitted records need their admitted molecule and date metadata.")
    metal = None if metal in (None, "Unknown", "") else metal
    identity = sha256(canonical_json_bytes([folder, molecule, date, metal])).hexdigest()[:16]
    return CohortEntry(
        f"{date}|{metal or 'Unknown'}|{molecule}|{identity}", molecule, metal, date,
        folder, tuple(record.filepath for record in sources), "automatic",
    )


def save_fitted_result(result: AnalysisResult, output: str | Path) -> Path:
    """Publish all fit evidence to a new folder; leave an existing folder intact."""
    output = Path(output).expanduser().absolute()
    if os.path.lexists(output):
        raise FileExistsError(f"The saved-fit folder already exists: {output}")
    # Capture/validate before creating any destination. The resolved-plan codec
    # also rejects assessment drafts and independent-finalization results.
    evidence = encode_comparison_plot_result(result)
    entry = fitted_cohort(result)
    projection = summarize_cohort(result, entry)
    request = ComparisonRequest(
        "fit-" + sha256(evidence).hexdigest()[:20], result.plan.acquisition_profile.profile_id,
        (entry,),
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".saved-fit-", dir=output.parent) as temporary:
        stage = Path(temporary) / "result"
        store = ComparisonStore(stage, request)
        store.write_cohort(
            projection, plan=analysis_plan_to_dict(result.plan), gallery_evidence=evidence,
        )
        load_comparison(stage)  # Validate the exact bytes before atomic publication.
        _atomic_rename_noreplace(stage, output)
    return output


def load_fitted_results(paths: Sequence[str | Path]) -> StoredComparison:
    """Combine single-fit and multi-cohort packages without recomputing evidence.

    Each package is validated independently before assigning view-local IDs.
    Original window audits retain their package-local IDs and hashes; source_items
    binds those audits to the combined view. No new common window is calculated.
    Overlapping source membership is rejected as in ordinary comparisons.
    """
    if not paths:
        raise ValueError("Choose at least one saved-result folder.")
    roots = tuple(Path(path).expanduser().resolve() for path in paths)
    roots = tuple(path.parent if path.name == "comparison.json" else path for path in roots)
    if len(set(roots)) != len(roots):
        raise ValueError("The same saved-result folder was selected more than once.")
    try:
        stores = tuple(load_comparison(root) for root in roots)
    except (KeyError, TypeError, AttributeError, IndexError) as error:
        raise ValueError("The saved-result package has an invalid structure.") from error
    entries, reference_entries, statuses = [], [], []
    cohorts, references, windows, results, sources = {}, {}, {}, {}, {}
    conventions = {store.request.rel_a_convention for store in stores}
    if len(conventions) != 1:
        raise ValueError("Saved results use different relative-area conventions.")
    for index, (root, store) in enumerate(zip(roots, stores, strict=True)):
        if not store.cohorts:
            raise ValueError(f"This folder has no resolved saved dataset to plot: {root}")
        # IDs are local to a saved package; keep their original text and add an
        # ordered namespace so unrelated packages cannot overwrite one another.
        ids = {
            old: f"saved-{index + 1}|{old}" for old in (
                *(entry.cohort_id for entry in store.request.cohorts),
                *(entry.reference_id for entry in store.request.references),
            )
        }
        sources.update((key, (str(root), old)) for old, key in ids.items())
        entries.extend(replace(entry, cohort_id=ids[entry.cohort_id]) for entry in store.request.cohorts)
        reference_entries.extend(replace(
            entry, reference_id=ids[entry.reference_id],
            in_cohort_id=ids[entry.in_cohort_id] if entry.in_cohort_id is not None else None,
        ) for entry in store.request.references)
        statuses.extend(replace(status, item_id=ids[status.item_id]) for status in store.statuses)
        cohorts.update((ids[old], replace(projection, cohort_id=ids[old]))
                       for old, projection in store.cohorts.items())
        references.update((ids[old], tuple(replace(row, owner_id=ids[old]) for row in rows))
                          for old, rows in store.references.items())
        results.update((ids[old], result) for old, result in store.folder_results.items())
        windows.update((ids[old], audit) for old, audit in store.comparison_windows.items())
    identity = sha256(canonical_json_bytes([
        [str(root), store.request.content_sha256()] for root, store in zip(roots, stores, strict=True)
    ])).hexdigest()[:20]
    try:
        request = ComparisonRequest(
            "saved-fits-" + identity, "saved-per-result-profiles", tuple(entries), tuple(reference_entries),
            rel_a_convention=conventions.pop(),
        )
    except ValueError as error:
        if any(reason in str(error) for reason in (
            "belongs to more than one cohort", "belongs to more than one reference",
            "already a cohort member",
        )):
            raise ValueError("Selected saved results contain the same source spectra; choose independent datasets.") from error
        raise
    return StoredComparison(
        request, tuple(statuses), MappingProxyType(cohorts), MappingProxyType(references),
        MappingProxyType(windows), MappingProxyType(results), MappingProxyType(sources),
    )
