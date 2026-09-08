"""Complete, verifiable, no-replace general-SERS publication batches."""
from __future__ import annotations

import csv
from dataclasses import replace
from hashlib import sha256
import json
import os
from pathlib import Path, PurePosixPath
import re
import secrets
import shutil
import stat
import tempfile
from textwrap import fill
from typing import Final

from matplotlib.figure import Figure

from .general_sers_publication_types import (
    PUBLICATION_GROUP_IDS,
    GeneralSersPublicationEvidence,
    PublicationBatchExportRequest,
    PublicationBatchExportResult,
    PublicationCoverageRequest,
    PublicationGroupId,
)
from .nir_publication_export import PublicationFigureExportError
from .nir_publication_export_data import _asset_stem, _export_asset
from .nir_publication_plot_common import (
    RecordGroup, configure_figure, has_applied_potential, published_components,
)
from .nir_publication_plot_comparisons import (
    ComparisonScope, build_relative_comparison, comparison_scopes,
)
from .nir_publication_plot_quantities import build_quantities
from .nir_publication_plot_sensitivity import build_failure_asset, build_sensitivity
from .nir_publication_plot_spectra import build_fit_diagnostics, build_overlay_heatmap
from .nir_publication_plot_types import PublicationFigureAsset, PublicationPlotRow
from .nir_publication_result import PublicationQuantificationResult
from .visuals import VisualStyle, get_visual_style

GENERAL_SERS_BATCH_SCHEMA_VERSION: Final = "general-sers-publication-batch/v1"
GENERAL_SERS_BATCH_MANIFEST_FILENAME: Final = "manifest.json"
_SHA256 = re.compile(r"[0-9a-f]{64}")
_FAILURE_SCOPE_ID: Final = "archive-failures"
_FAILURE_COHORT_ID: Final = "source-failures"
_FAILURE_REGION_ID: Final = "source-admission"
_REQUIRED_ROLES: Final = frozenset((
    "diagnostics", "analysis_config", "analysis_plan", "support_protocol",
    "corpus_manifest", "support_envelope", "source_manifest",
))


def complete_publication_coverage(
    result: PublicationQuantificationResult,
) -> tuple[PublicationCoverageRequest, ...]:
    identities = sorted(
        {(record.cohort_id, record.region.region_id) for record in result.records}
    )
    coverage = tuple(
        PublicationCoverageRequest(
            f"cohort:{cohort}:region:{region}", (cohort,), (region,),
            PUBLICATION_GROUP_IDS,
        )
        for cohort, region in identities
    )
    for scope in comparison_scopes(result):
        cohorts = tuple(sorted({
            record.cohort_id for record in scope.records
            if has_applied_potential(record) and published_components(record)
        }))
        if len(cohorts) > 1:
            regions = tuple(sorted({
                record.region.region_id for record in scope.records
                if record.cohort_id in cohorts
            }))
            coverage += (PublicationCoverageRequest(
                scope.scope_id, cohorts, regions, ("relative-comparisons",),
            ),)
    if result.failures:
        coverage += (PublicationCoverageRequest(
            _FAILURE_SCOPE_ID, (_FAILURE_COHORT_ID,), (_FAILURE_REGION_ID,),
            PUBLICATION_GROUP_IDS,
        ),)
    return coverage


def _scope_records(result, scope):
    cohorts, regions = frozenset(scope.cohort_ids), frozenset(scope.region_ids)
    return tuple(record for record in result.records
                 if record.cohort_id in cohorts and record.region.region_id in regions)


def _unsupported_asset(result, scope, group_id, reasons, style):
    reasons = tuple(dict.fromkeys(reasons)) or ("group_unavailable",)
    figure = Figure(figsize=(8.4, 4.6))
    axis = figure.subplots()
    gid = f"{group_id}:{scope.scope_id}:unsupported"
    axis.set_axis_off()
    scope_label = fill(f"Scope: {scope.scope_id}", width=68)
    axis.text(0.5, 0.5,
              f"Unsupported publication group\n{group_id}\n{scope_label}\n"
              + "\n".join(reasons),
              ha="center", va="center", color=style.warning, gid=gid)
    configure_figure(figure, style, gid)
    figure.tight_layout()
    row = PublicationPlotRow(
        group_id, scope.scope_id,
        scope.cohort_ids[0] if len(scope.cohort_ids) == 1 else None,
        scope.region_ids[0] if len(scope.region_ids) == 1 else None,
        "", None, None, None, None, None, None, "unsupported_group", None,
        None, None, None, None, "1", None, None, None, None, None, None,
        None, None, None, "unsupported", reasons, gid,
        uncertainty_unavailable_reason=None,
    )
    return PublicationFigureAsset(
        group_id, scope.scope_id, scope.cohort_ids, scope.region_ids, figure,
        (row,), 0, 1, result.diagnostic_sha256, result.protocol_sha256,
        result.corpus_manifest_sha256, result.source_tree_sha256,
    )


def _unsupported_reasons(group_id, records):
    if not records:
        return ("scope_has_no_matching_records",)
    if group_id in ("quantities-vs-potential", "relative-comparisons") and any(
        not has_applied_potential(record) for record in records
    ):
        return ("potential_metadata_unavailable",)
    return {
        "quantities-vs-potential": ("no_supported_quantities",),
        "relative-comparisons": ("no_common_validated_reference",),
        "potential-overlays-heatmaps": ("fit_diagnostics_unavailable",),
        "fit-diagnostics": ("fit_diagnostics_unavailable",),
    }.get(group_id, ("group_unavailable",))


def _retarget(asset, scope):
    if asset.scope_id == scope.scope_id:
        return asset
    return replace(asset, scope_id=scope.scope_id, cohort_ids=scope.cohort_ids,
                   region_ids=scope.region_ids,
                   table_rows=tuple(replace(row, scope_id=scope.scope_id)
                                    for row in asset.table_rows))


def _build_group(evidence, scope, group_id, style):
    result = evidence.quantification
    if scope.scope_id == _FAILURE_SCOPE_ID:
        reasons = ("all_source_records_failed",)
        if group_id == "model-baseline-sensitivity":
            asset = build_failure_asset(result, style)
            if asset is not None:
                return replace(
                    asset, cohort_ids=scope.cohort_ids, region_ids=scope.region_ids,
                ), "unsupported", reasons
        return _unsupported_asset(result, scope, group_id, reasons, style), "unsupported", reasons
    records = _scope_records(result, scope)
    if not records:
        reasons = _unsupported_reasons(group_id, records)
        return _unsupported_asset(result, scope, group_id, reasons, style), "unsupported", reasons
    if group_id == "relative-comparisons":
        asset = build_relative_comparison(
            result, ComparisonScope(scope.scope_id, records), style,
            evidence.ratio_covariances,
        )
    elif len(scope.cohort_ids) != 1 or len(scope.region_ids) != 1:
        reasons = ("group_requires_single_cohort_region_scope",)
        return _unsupported_asset(result, scope, group_id, reasons, style), "unsupported", reasons
    else:
        record_group = RecordGroup(scope.cohort_ids[0], scope.region_ids[0], records)
        builders = {
            "potential-overlays-heatmaps": build_overlay_heatmap,
            "fit-diagnostics": build_fit_diagnostics,
            "quantities-vs-potential": build_quantities,
            "model-baseline-sensitivity": build_sensitivity,
        }
        asset = builders[group_id](result, record_group, style)
    if asset is None:
        reasons = _unsupported_reasons(group_id, records)
        return _unsupported_asset(result, scope, group_id, reasons, style), "unsupported", reasons
    unsupported_rows = tuple(row for row in asset.table_rows
                             if row.comparison_status == "unsupported")
    if (group_id != "quantities-vs-potential" and unsupported_rows
            and len(unsupported_rows) == len(asset.table_rows)):
        reasons = tuple(dict.fromkeys(reason for row in unsupported_rows
                                     for reason in row.failure_reasons))
        return _unsupported_asset(result, scope, group_id, reasons, style), "unsupported", reasons
    return _retarget(asset, scope), "supported", ()


def _descriptor(path, payload, kind):
    return {"kind": kind, "path": path, "byte_size": len(payload),
            "sha256": sha256(payload).hexdigest()}


def _artifact_bytes(artifact):
    if artifact.content is not None:
        payload = artifact.content
    else:
        assert artifact.source_path is not None
        try:
            payload = artifact.source_path.read_bytes()
        except OSError as exc:
            raise ValueError(f"Evidence artifact is unreadable: {artifact.artifact_id}: {exc}") from exc
    if sha256(payload).hexdigest() != artifact.sha256:
        raise ValueError(f"Evidence artifact digest mismatch: {artifact.artifact_id}")
    return payload


def _canonical_self_hash(payload: bytes, role: str) -> str:
    try:
        value = json.loads(payload.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"{role} evidence is not valid self-hashed JSON.") from exc
    if not isinstance(value, dict):
        raise ValueError(f"{role} evidence must be a self-hashed JSON object.")
    claimed = value.get("content_sha256")
    body = {key: item for key, item in value.items() if key != "content_sha256"}
    canonical = json.dumps(
        body, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")
    expected = sha256(canonical).hexdigest()
    if claimed != expected:
        raise ValueError(f"{role} evidence content_sha256 self-hash mismatch.")
    return expected


def _validate_result_evidence_binding(result, artifacts) -> dict[str, str]:
    by_role: dict[str, list[bytes]] = {}
    for role, payload in artifacts:
        by_role.setdefault(role, []).append(payload)
    bindings = (
        ("diagnostic_sha256", "diagnostics", False),
        ("protocol_sha256", "support_protocol", True),
        ("corpus_manifest_sha256", "corpus_manifest", True),
        ("source_tree_sha256", "source_manifest", False),
    )
    for result_name, role, self_hashed in bindings:
        payloads = by_role.get(role, [])
        if len(payloads) != 1:
            raise ValueError(f"{result_name} requires exactly one {role} evidence artifact.")
        bound = (_canonical_self_hash(payloads[0], role) if self_hashed
                 else sha256(payloads[0]).hexdigest())
        if getattr(result, result_name) != bound:
            raise ValueError(
                f"Publication result {result_name} is not bound to its {role} evidence."
            )
    envelopes = by_role.get("support_envelope", [])
    if len(envelopes) != 1:
        raise ValueError(
            "Publication decisions require exactly one support_envelope evidence artifact."
        )
    envelope_sha256 = _canonical_self_hash(envelopes[0], "support_envelope")
    envelope = json.loads(envelopes[0].decode("utf-8"))
    references = {
        "protocol_sha256": result.protocol_sha256,
        "corpus_manifest_sha256": result.corpus_manifest_sha256,
    }
    if any(envelope.get(name) != value for name, value in references.items()):
        raise ValueError(
            "support_envelope protocol/corpus references do not match publication evidence."
        )
    return {
        "support_envelope_sha256": envelope_sha256,
        "diagnostic_sha256": result.diagnostic_sha256,
        "source_tree_sha256": result.source_tree_sha256,
        **references,
    }


def _result_digests(result):
    values = {
        "diagnostic_sha256": result.diagnostic_sha256,
        "protocol_sha256": result.protocol_sha256,
        "corpus_manifest_sha256": result.corpus_manifest_sha256,
        "source_tree_sha256": result.source_tree_sha256,
    }
    if any(not isinstance(value, str) or _SHA256.fullmatch(value) is None
           for value in values.values()):
        raise ValueError("Publication result contains an invalid SHA-256 digest.")
    return values


def _safe_relative(value):
    if not isinstance(value, str) or not value or "\\" in value:
        raise ValueError("Manifest path is not a safe relative POSIX path.")
    path = PurePosixPath(value)
    if path.is_absolute() or any(part in ("", ".", "..") or ":" in part
                                 for part in path.parts):
        raise ValueError(f"Unsafe manifest path: {value!r}.")
    return path


def _read_manifest(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Publication manifest is unavailable: {path}")
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Invalid publication manifest: {path}") from exc
    if not isinstance(value, dict):
        raise ValueError("Publication manifest must be a JSON object.")
    return value


def _list(value, name):
    if not isinstance(value, list):
        raise ValueError(f"Manifest {name} must be a list.")
    return value


def validate_publication_batch(path: str | Path) -> dict[str, object]:
    supplied = Path(path).expanduser().absolute()
    if supplied.is_symlink():
        raise ValueError(f"Symlink publication path is forbidden: {supplied}")
    manifest_path = (supplied if supplied.name == GENERAL_SERS_BATCH_MANIFEST_FILENAME
                     else supplied / GENERAL_SERS_BATCH_MANIFEST_FILENAME)
    root = manifest_path.parent
    manifest = _read_manifest(manifest_path)
    if (manifest.get("schema_version") != GENERAL_SERS_BATCH_SCHEMA_VERSION
            or manifest.get("type") != "general_sers_publication_batch"):
        raise ValueError("Unsupported general-SERS publication batch manifest.")

    indexed = {}
    for raw in _list(manifest.get("files"), "files"):
        if not isinstance(raw, dict):
            raise ValueError("Manifest file descriptor must be an object.")
        relative = _safe_relative(raw.get("path"))
        key = str(relative).casefold()
        if key in indexed:
            raise ValueError("Duplicate manifest file path.")
        size, digest = raw.get("byte_size"), raw.get("sha256")
        if (not isinstance(size, int) or size < 0 or not isinstance(digest, str)
                or _SHA256.fullmatch(digest) is None):
            raise ValueError("Invalid manifest file size or digest.")
        target = root.joinpath(*relative.parts)
        if target.is_symlink() or not target.is_file():
            raise ValueError(f"Manifest file is missing or linked: {relative}")
        payload = target.read_bytes()
        if len(payload) != size or sha256(payload).hexdigest() != digest:
            raise ValueError(f"Manifest file size or digest mismatch: {relative}")
        indexed[key] = raw

    actual = set()
    for target in root.rglob("*"):
        relative = target.relative_to(root).as_posix()
        _safe_relative(relative)
        if target.is_symlink():
            raise ValueError(f"Symlinks are forbidden: {relative}")
        if target.is_file() and target != manifest_path:
            actual.add(relative.casefold())
    if actual != set(indexed):
        raise ValueError("Publication batch has missing or extra files.")

    digests = manifest.get("result_digests")
    digest_names = {"diagnostic_sha256", "protocol_sha256",
                    "corpus_manifest_sha256", "source_tree_sha256"}
    if (not isinstance(digests, dict) or set(digests) != digest_names
            or any(not isinstance(value, str) or _SHA256.fullmatch(value) is None
                   for value in digests.values())):
        raise ValueError("Invalid publication result digests.")

    coverage_ids, coverage_paths = set(), set()
    supported = unsupported = 0
    for raw in _list(manifest.get("coverage"), "coverage"):
        if not isinstance(raw, dict):
            raise ValueError("Coverage entry must be an object.")
        scope_id, group_id = raw.get("scope_id"), raw.get("group_id")
        if (not isinstance(scope_id, str) or not isinstance(group_id, str)
                or group_id not in PUBLICATION_GROUP_IDS):
            raise ValueError("Invalid coverage identity.")
        identity = (scope_id.casefold(), group_id.casefold())
        if identity in coverage_ids:
            raise ValueError("Duplicate publication coverage identity.")
        coverage_ids.add(identity)
        status = raw.get("status")
        if status == "supported":
            supported += 1
        elif status == "unsupported":
            unsupported += 1
        else:
            raise ValueError("Invalid publication coverage status.")
        if raw.get("result_digests") != digests:
            raise ValueError("Figure/result digest disagreement.")
        if raw.get("publication_decision_provenance") != manifest.get(
            "publication_decision_provenance"
        ):
            raise ValueError("Coverage/publication decision provenance disagreement.")
        paths = raw.get("paths")
        if (not isinstance(paths, dict)
                or set(paths) != {"pdf", "svg", "png", "csv"}):
            raise ValueError("Coverage must link all four exported formats.")
        for extension, value in paths.items():
            relative = _safe_relative(value)
            if (relative.suffix != f".{extension}"
                    or str(relative).casefold() not in indexed):
                raise ValueError("Coverage path is absent or has the wrong format.")
            coverage_paths.add(str(relative).casefold())
        csv_path = root.joinpath(*_safe_relative(paths["csv"]).parts)
        with csv_path.open(encoding="utf-8", newline="") as source:
            rows = list(csv.DictReader(source))
        if raw.get("row_count") != len(rows):
            raise ValueError("Coverage CSV row count disagreement.")
        failure_table = (
            scope_id == _FAILURE_SCOPE_ID
            and group_id == "model-baseline-sensitivity"
            and rows
            and all(row.get("series_kind") == "source_failure" for row in rows)
        )
        if status == "unsupported" and not failure_table and (
            len(rows) != 1
            or rows[0].get("series_kind") != "unsupported_group"
            or rows[0].get("comparison_status") != "unsupported"
        ):
            raise ValueError("Unsupported coverage lacks its exact status row.")
    figure_paths = {
        key for key, item in indexed.items()
        if str(item.get("kind", "")).startswith("figure_")
        or item.get("kind") == "exact_table_csv"
    }
    if coverage_paths != figure_paths:
        raise ValueError("Coverage links omit or add figure assets.")
    if (manifest.get("supported_group_count") != supported
            or manifest.get("unsupported_group_count") != unsupported):
        raise ValueError("Coverage status counts disagree with the manifest.")
    if manifest.get("exported_scope_count") != len({item[0] for item in coverage_ids}):
        raise ValueError("Exported scope count disagrees with coverage.")

    evidence_ids, evidence_paths, roles = set(), set(), {}
    evidence_payloads = []
    for raw in _list(manifest.get("evidence"), "evidence"):
        if not isinstance(raw, dict):
            raise ValueError("Evidence entry must be an object.")
        artifact_id, role = raw.get("artifact_id"), raw.get("role")
        allowed_roles = _REQUIRED_ROLES | {"source_input"}
        if (not isinstance(artifact_id, str) or not artifact_id
                or not isinstance(role, str) or role not in allowed_roles):
            raise ValueError("Invalid evidence identity.")
        if artifact_id.casefold() in evidence_ids:
            raise ValueError("Duplicate evidence identity.")
        evidence_ids.add(artifact_id.casefold())
        roles[role] = roles.get(role, 0) + 1
        relative = _safe_relative(raw.get("path"))
        key = str(relative).casefold()
        if (relative.parts[0] != "evidence" or key not in indexed
                or key in evidence_paths):
            raise ValueError("Evidence artifact link is invalid or duplicated.")
        descriptor = indexed[key]
        if (raw.get("byte_size") != descriptor.get("byte_size")
                or raw.get("sha256") != descriptor.get("sha256")):
            raise ValueError("Evidence descriptor disagrees with its file.")
        evidence_paths.add(key)
        evidence_payloads.append((role, root.joinpath(*relative.parts).read_bytes()))
    if any(roles.get(role) != 1 for role in _REQUIRED_ROLES):
        raise ValueError("Required publication evidence role is missing or duplicated.")
    artifact_paths = {key for key, item in indexed.items()
                      if item.get("kind") == "evidence_artifact"}
    if evidence_paths != artifact_paths:
        raise ValueError("Evidence links omit or add packaged artifacts.")
    if figure_paths | artifact_paths != set(indexed):
        raise ValueError("Every packaged file must have exactly one manifest purpose.")
    digest_view = type("ManifestDigests", (), digests)()
    decision_provenance = _validate_result_evidence_binding(
        digest_view, evidence_payloads
    )
    if manifest.get("publication_decision_provenance") != decision_provenance:
        raise ValueError("Invalid publication decision provenance.")
    for count_name, identities_name in (
        ("source_record_count", "source_record_ids"),
        ("record_count", "record_ids"),
        ("failure_count", "failure_ids"),
    ):
        identities = _list(manifest.get(identities_name), identities_name)
        if (not all(isinstance(value, str) and value for value in identities)
                or len({value.casefold() for value in identities}) != len(identities)
                or manifest.get(count_name) != len(identities)):
            raise ValueError(f"Invalid exact {count_name}.")
    if (manifest["record_ids"] != manifest["source_record_ids"]
            or manifest["record_count"] != manifest["source_record_count"]):
        raise ValueError("Legacy record accounting must identify unique physical sources.")
    region_ids = _list(manifest.get("record_region_ids"), "record_region_ids")
    region_keys = []
    for identity in region_ids:
        if (not isinstance(identity, dict)
                or set(identity) != {"record_id", "region_id"}
                or not all(isinstance(value, str) and value for value in identity.values())):
            raise ValueError("Invalid record-region identity.")
        region_keys.append((identity["record_id"].casefold(), identity["region_id"].casefold()))
    if (len(set(region_keys)) != len(region_keys)
            or manifest.get("record_region_count") != len(region_ids)):
        raise ValueError("Invalid exact record_region_count.")
    return manifest


def _rollback(linked, directories):
    failures = []
    for source, target in reversed(linked):
        try:
            if os.path.samestat(source.stat(), target.stat()):
                target.unlink()
            else:
                failures.append(f"preserved non-owned file: {target}")
        except FileNotFoundError:
            pass
        except OSError as exc:
            failures.append(f"{target}: {exc}")
    for directory in reversed(directories):
        try:
            directory.rmdir()
        except FileNotFoundError:
            pass
        except OSError:
            if directory != directories[0]:
                failures.append(f"preserved non-empty directory: {directory}")
    return tuple(failures)


def _publish(staged, destination, names):
    try:
        destination.mkdir()
    except FileExistsError as exc:
        raise FileExistsError(
            f"Publication batch destination already exists: {destination}"
        ) from exc
    directories, linked = [destination], []
    try:
        for name in names:
            relative = _safe_relative(name)
            source = staged.joinpath(*relative.parts)
            target = destination.joinpath(*relative.parts)
            missing, parent = [], target.parent
            while parent != destination and not parent.exists():
                missing.append(parent)
                parent = parent.parent
            for directory in reversed(missing):
                directory.mkdir()
                directories.append(directory)
            os.link(source, target)
            linked.append((source, target))
    except OSError as exc:
        cleanup = _rollback(linked, directories)
        raise PublicationFigureExportError(
            f"Could not publish general-SERS publication batch: {exc}", cleanup
        ) from exc


def export_publication_batch(
    request: PublicationBatchExportRequest,
) -> PublicationBatchExportResult:
    destination = request.output_dir.expanduser().resolve(strict=False)
    if os.path.lexists(destination):
        raise FileExistsError(
            f"Publication batch destination already exists: {destination}"
        )
    destination.parent.mkdir(parents=True, exist_ok=True)
    staged = Path(tempfile.mkdtemp(
        prefix=f".{destination.name}.general-sers-{secrets.token_hex(4)}-",
        dir=destination.parent,
    ))
    figures = []
    try:
        style = get_visual_style("paper", "light", export=True)
        result = request.evidence.quantification
        digests = _result_digests(result)
        artifact_payloads = tuple(
            (artifact, _artifact_bytes(artifact))
            for artifact in request.evidence.artifacts
        )
        decision_provenance = _validate_result_evidence_binding(
            result, ((artifact.role, payload) for artifact, payload in artifact_payloads)
        )
        coverage_rows, files = [], []
        supported = unsupported = 0
        for scope in request.coverage:
            for group_id in scope.group_ids:
                asset, status, reasons = _build_group(
                    request.evidence, scope, group_id, style
                )
                figures.append(asset.figure)
                stem = _asset_stem(asset)
                exported, descriptors = _export_asset(asset, staged, stem)
                files.extend(descriptors)
                paths = {
                    (str(item["kind"]).removeprefix("figure_")
                     if str(item["kind"]).startswith("figure_") else "csv"):
                    item["path"]
                    for item in descriptors
                }
                coverage_rows.append({
                    "scope_id": scope.scope_id,
                    "cohort_ids": list(scope.cohort_ids),
                    "region_ids": list(scope.region_ids),
                    "group_id": group_id,
                    "status": status,
                    "reasons": list(reasons),
                    "row_count": exported["row_count"],
                    "paths": paths,
                    "result_digests": digests,
                    "publication_decision_provenance": decision_provenance,
                })
                if status == "supported":
                    supported += 1
                else:
                    unsupported += 1
        evidence_rows = []
        for artifact, payload in artifact_payloads:
            relative = _safe_relative(artifact.package_path)
            target = staged.joinpath(*relative.parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(payload)
            descriptor = _descriptor(
                artifact.package_path, payload, "evidence_artifact"
            )
            files.append(descriptor)
            evidence_rows.append({
                "artifact_id": artifact.artifact_id,
                "role": artifact.role,
                "path": artifact.package_path,
                "media_type": artifact.media_type,
                "byte_size": descriptor["byte_size"],
                "sha256": descriptor["sha256"],
            })
        scope_count = len({scope.scope_id.casefold() for scope in request.coverage})
        manifest = {
            "schema_version": GENERAL_SERS_BATCH_SCHEMA_VERSION,
            "type": "general_sers_publication_batch",
            "result_digests": digests,
            "publication_decision_provenance": decision_provenance,
            "source_record_count": len(dict.fromkeys(
                record.record_id for record in result.records
            )),
            "source_record_ids": list(dict.fromkeys(
                record.record_id for record in result.records
            )),
            "record_region_count": len(result.records),
            "record_region_ids": [
                {"record_id": record.record_id, "region_id": record.region.region_id}
                for record in result.records
            ],
            "record_count": len(dict.fromkeys(
                record.record_id for record in result.records
            )),
            "record_ids": list(dict.fromkeys(
                record.record_id for record in result.records
            )),
            "failure_count": len(result.failures),
            "failure_ids": [failure.record_id for failure in result.failures],
            "exported_scope_count": scope_count,
            "supported_group_count": supported,
            "unsupported_group_count": unsupported,
            "coverage": coverage_rows,
            "evidence": evidence_rows,
            "files": sorted(files, key=lambda item: str(item["path"])),
        }
        manifest_path = staged / GENERAL_SERS_BATCH_MANIFEST_FILENAME
        manifest_path.write_text(
            json.dumps(manifest, ensure_ascii=False, sort_keys=True,
                       allow_nan=False, separators=(",", ":")) + "\n",
            encoding="utf-8",
        )
        validate_publication_batch(staged)
        names = tuple(str(item["path"]) for item in manifest["files"]) + (
            GENERAL_SERS_BATCH_MANIFEST_FILENAME,
        )
        _publish(staged, destination, names)
        return PublicationBatchExportResult(
            destination / GENERAL_SERS_BATCH_MANIFEST_FILENAME,
            scope_count,
            supported,
            unsupported,
        )
    finally:
        for figure in figures:
            figure.clear()
        if staged.exists():
            staged.chmod(staged.stat().st_mode | stat.S_IWRITE)
            shutil.rmtree(staged)
