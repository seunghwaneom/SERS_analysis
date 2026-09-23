from __future__ import annotations

import copy
from dataclasses import replace
from datetime import datetime, timedelta, timezone
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import struct
import tempfile
import unittest
from unittest.mock import patch
import zlib

import nbformat
import numpy as np

from sers_core import recording
from sers_core.recording import (
    BUNDLE_SCHEMA_VERSION,
    BUNDLE_SCHEMA_VERSION,
    BUNDLE_TYPE,
    CONTENT_SCHEMA_VERSION,
    DEFAULT_RUNS_FOLDER,
    MANAGED_ASSET_DIRS,
    RECORD_SCHEMA_VERSION,
    REDACTION_SENTINEL,
    LegacyRecordingArtifactView,
    NIRExportOutcome,
    NIRExportRequest,
    PublishedExportRecord,
    RecordingContext,
    RecordingError,
    RecordingTarget,
    ReportDestinationError,
    export_and_record_nir,
    inspect_png_text_privacy,
    _has_supported_marker,
    load_analysis_record,
    load_recording_bundle,
    load_recording_content,
    preflight_report_destination,
    publish_completed_export,
    publish_completed_export,
    sanitize_free_text,
    sanitize_path_value,
    validate_analysis_record_v2,
    validate_recording_bundle_v2,
    validate_recording_content_v2,
)
from sers_core.config import (
    acquisition_profile_sha256,
    build_analysis_plan_draft,
    built_in_acquisition_profile,
    resolve_analysis_plan,
)
from sers_core.reporting import (
    REPORT_MANIFEST_SCHEMA_VERSION,
    load_report_manifest,
    resolve_report_output_path,
    write_report_manifest,
)
from sers_core.types import (
    CandidateSet,
    ComponentRecommendation,
    FinalRegionDecision,
    ModelAssessment,
    ModelChoice,
    ParameterUncertainty,
    PeakCandidate,
    PeakComponentFit,
    ResidualDiagnostics,
    SelectedRegion,
    SpectralRecord,
    AnalysisResult,
    FitResult,
    RegionAnalysisResult,
    freeze_json_mapping,
)


PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
FIXED_TIME = datetime(2025, 2, 12, 14, 10, 11, 123456, tzinfo=timezone.utc)
TOKEN_A = "0123456789abcdef"
TOKEN_B = "fedcba9876543210"


def test_report_default_output_uses_nearest_dated_source_directory(tmp_path: Path) -> None:
    output_root = tmp_path / "reports"
    destination = resolve_report_output_path(
        tmp_path / "20250801" / "archive" / "20260917" / "Ag sample",
        output_root=output_root,
        save_scope="selected",
    )
    assert destination == output_root / "20260917" / "selected" / "Ag_sample"
    assert not output_root.exists()


def test_report_default_output_keeps_unknown_acquisition_date_explicit(tmp_path: Path) -> None:
    assert resolve_report_output_path(
        tmp_path / "Ag sample", output_root=tmp_path / "reports"
    ) == tmp_path / "reports" / "Unknown" / "selected" / "Ag_sample"


def png_chunk(kind: bytes, payload: bytes) -> bytes:
    crc = zlib.crc32(payload, zlib.crc32(kind)) & 0xFFFFFFFF
    return struct.pack(">I", len(payload)) + kind + payload + struct.pack(">I", crc)


def png_text_chunk(kind: str, keyword: str, text: str) -> bytes:
    key = keyword.encode("latin-1")
    if kind == "tEXt":
        return png_chunk(b"tEXt", key + b"\0" + text.encode("latin-1"))
    if kind == "zTXt":
        return png_chunk(b"zTXt", key + b"\0\0" + zlib.compress(text.encode("latin-1")))
    if kind == "iTXt":
        return png_chunk(b"iTXt", key + b"\0\0\0en\0Description\0" + text.encode("utf-8"))
    raise ValueError(kind)


def png_bytes(fields: tuple[tuple[str, str, str], ...] = ()) -> bytes:
    ihdr = struct.pack(">IIBBBBB", 1, 1, 8, 6, 0, 0, 0)
    return b"".join((
        PNG_SIGNATURE,
        png_chunk(b"IHDR", ihdr),
        *(png_text_chunk(*field) for field in fields),
        png_chunk(b"IDAT", zlib.compress(b"\0\0\0\0\xff")),
        png_chunk(b"IEND", b""),
    ))


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def tree_hashes(root: Path) -> dict[str, str]:
    return {
        path.relative_to(root).as_posix(): sha256(path)
        for path in sorted(root.rglob("*"))
        if path.is_file()
    } if root.exists() else {}


def deep_update(target: dict[str, object], updates: dict[str, object]) -> None:
    for key, value in updates.items():
        if isinstance(target.get(key), dict) and isinstance(value, dict):
            deep_update(target[key], value)
        else:
            target[key] = copy.deepcopy(value)


def parse_frontmatter(markdown: str) -> dict[str, object]:
    lines = markdown.splitlines()
    if not lines or lines[0] != "---":
        raise AssertionError("missing frontmatter")
    end = lines.index("---", 1)
    parsed: dict[str, object] = {}
    index = 1
    while index < end:
        if lines[index] == "tags:":
            index += 1
            tags: list[str] = []
            while index < end and lines[index].startswith("  - "):
                tags.append(json.loads(lines[index][4:]))
                index += 1
            parsed["tags"] = tags
            continue
        key, value = lines[index].split(":", 1)
        parsed[key] = json.loads(value.strip())
        index += 1
    return parsed


def staged_recording_result(
    source_path: str,
    *,
    provider_version: str = "1.2.1",
    component_center: float = 2230.0,
    provenance_variant: str = "primary",
) -> AnalysisResult:
    base_profile = built_in_acquisition_profile()
    if provider_version == "project-endpoint/v1":
        baseline = replace(
            base_profile.discovery.baseline,
            method="endpoint",
            parameters=freeze_json_mapping({}),
            provider="project_endpoint",
            provider_version=provider_version,
        )
    else:
        baseline = replace(
            base_profile.discovery.baseline,
            provider_version=provider_version,
        )
    profile = replace(
        base_profile,
        discovery=replace(base_profile.discovery, baseline=baseline),
    )
    region = SelectedRegion(
        "region-a",
        (2215.0, 2245.0),
        ("candidate-a", "candidate-b"),
        "cli_plan",
        "Recording fixture region.",
    )
    choices = (
        ModelChoice("pseudo_voigt", 1),
        ModelChoice("asymmetric_pseudo_voigt", 1),
        ModelChoice("pseudo_voigt", 2),
        ModelChoice("asymmetric_pseudo_voigt", 2),
    )
    residual = ResidualDiagnostics(0.0, 1.0, 0.05, 1.8, 0, ("white_residuals",))
    assessments = tuple(
        ModelAssessment(
            choice,
            1,
            60,
            6 if choice.component_count == 1 else 12,
            10.0 + index,
            20.0 + index,
            21.0 + index,
            22.0 + index,
            5.0,
            True,
            (),
            (residual,),
            fit_status="fit_success",
        )
        for index, choice in enumerate(choices)
    )
    recommendation = ComponentRecommendation(
        region.region_id,
        "recommended",
        choices[0],
        assessments,
        "Single component selected.",
        assessment_input_sha256="a" * 64,
    )
    decision = FinalRegionDecision(
        region.region_id,
        choices[0],
        "cli_auto_unambiguous",
        None,
        "fixture",
        "2026-08-28T00:00:00Z",
    )
    plan = resolve_analysis_plan(
        build_analysis_plan_draft(
            lifecycle="assessed",
            acquisition_profile=profile,
            candidates=CandidateSet(
                profile.region_search.search_range_cm1,
                (PeakCandidate("candidate-a", 2230.0, 10.0, 4.0, 1, 1, 1.0, ()),
                 PeakCandidate("candidate-b", 2235.0, 10.0, 4.0, 1, 1, 1.0, ())),
                profile.discovery,
                ("source-a",),
            ),
            selected_regions=(region,),
            recommendations=(recommendation,),
            partial_decisions=(decision,),
            preprocessing_provenance={
                "profile_sha256": acquisition_profile_sha256(profile),
                "normalization": "minmax",
                "variant": provenance_variant,
                "operator_note": "D:/outside/private/operator-note.txt",
            },
        )
    )
    component = PeakComponentFit(
        "component-a",
        None,
        100.0,
        component_center,
        2.0,
        0.4,
        None,
        4.7,
        (ParameterUncertainty("center_cm1", 0.1),),
    )
    fit = FitResult(
        filepath=source_path,
        region_id=region.region_id,
        region_bounds_cm1=region.bounds_cm1,
        model_family="pseudo_voigt",
        components=(component,),
        parameter_order=("component-a.height", "component-a.center_cm1"),
        covariance=None,
        success=True,
        error=None,
        voltage=-0.5,
        spot_folder="spot-a",
        rmse=0.2,
        r2_like=0.99,
        aicc=21.0,
        bic=22.0,
        background_method=baseline.method,
        baseline_provenance=(
            ("provider", baseline.provider),
            ("provider_version", provider_version),
            ("parameters", (("lam", 100000.0),)),
        ),
    )
    record = SpectralRecord(
        source_path,
        datetime(2026, 8, 28, tzinfo=timezone.utc),
        -0.5,
        1,
        "spot-a",
        "a",
        np.asarray([2215.0, 2245.0]),
        np.asarray([1.0, 2.0]),
    )
    return AnalysisResult(
        [record],
        [record],
        None,
        plan,
        [
            RegionAnalysisResult(
                region,
                recommendation,
                decision,
                [fit],
                {"residual_provenance": {"method": "standardized"}},
            )
        ],
        {
            "message": "complete",
            "output_path": "D:/outside/private/diagnostics.json",
            "recorded_at": "2026-08-28T12:00:00Z",
        },
    )


class RecordingTests(unittest.TestCase):
    def test_global_plot_manifest_uses_unique_collision_safe_assets(self) -> None:
        first_dir, second_dir = self.unique("plot-a"), self.unique("plot-b")
        first_dir.mkdir(); second_dir.mkdir()
        first, second = first_dir / "figure.png", second_dir / "figure.png"
        first.write_bytes(png_bytes())
        second.write_bytes(png_bytes((("tEXt", "Source", "second"),)))
        output = self.unique("global-plots")
        manifest = write_report_manifest(
            staged_recording_result(str(self.base_dir / "input-a.asc")), output,
            assets={"global_plot": (first, second)}, generated_at="2026-09-04T00:00:00Z",
        )
        paths = [item["path"] for item in manifest["plot_manifest"]]
        self.assertEqual(paths, ["assets/global_plot/figure.png", "assets/global_plot/figure-2.png"])
        self.assertEqual(len(paths), len(set(paths)))
        self.assertEqual([item["order"] for item in manifest["plot_manifest"]], [0, 1])
        for item in manifest["plot_manifest"]:
            asset = next(asset for asset in manifest["assets"] if asset["path"] == item["path"])
            self.assertEqual((item["sha256"], item["byte_size"]), (asset["sha256"], asset["byte_size"]))
        malformed = copy.deepcopy(manifest)
        malformed["plot_manifest"][0]["asset_key"] = "forged"
        with self.assertRaisesRegex(ValueError, "asset_key"):
            load_report_manifest(malformed)
        view = load_report_manifest(output / "summary_manifest.json")
        self.assertEqual(tuple(item["path"] for item in view["plot_manifest"]), tuple(paths))

    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.privacy_root = self.root / "canonical-sers-root"
        self.base_dir = self.privacy_root / "20250212" / "Au" / "dataset-one"
        self.base_dir.mkdir(parents=True)
        (self.base_dir / "input-a.asc").write_text("source\n", encoding="utf-8")
        self.sequence = 0

    def unique(self, name: str) -> Path:
        self.sequence += 1
        return self.root / f"{name}-{self.sequence}"

    def vault(self, name: str) -> Path:
        vault = self.unique(name)
        (vault / ".obsidian").mkdir(parents=True)
        return vault

    def target(self, vault: Path, runs: str = DEFAULT_RUNS_FOLDER) -> RecordingTarget:
        relative = PurePosixPath(runs)
        return RecordingTarget(vault, vault.joinpath(*relative.parts), relative)

    def assert_no_publication(self, vault: Path) -> None:
        self.assertEqual(list(vault.rglob("bundle_manifest.json")), [])

    def context(
        self,
        *,
        vault: Path | None = None,
        environment: dict[str, str] | None = None,
        privacy_root: str | Path | None = None,
        clock: datetime = FIXED_TIME,
        token: str = TOKEN_A,
        canonicalize=None,
        volume_identity=None,
        promote_directory=None,
    ) -> RecordingContext:
        if environment is None:
            environment = {"SERS_OBSIDIAN_VAULT": str(vault)} if vault is not None else {}
        context = RecordingContext(
            environment=environment,
            privacy_root=self.privacy_root if privacy_root is None else privacy_root,
            clock=lambda: clock,
            event_token_factory=lambda: token,
            volume_identity=volume_identity or (lambda _path: "volume-a"),
        )
        if canonicalize is not None:
            context = replace(context, canonicalize=canonicalize)
        if promote_directory is not None:
            context = replace(context, promote_directory=promote_directory)
        return context






















    def test_sanitizers_normalize_in_root_and_redact_whole_or_embedded_leaks(self) -> None:
        root = r"D:\Google\KAIST\_CCM\SERS"
        allowed = (
            (root + r"\2025\sample.asc", root, "2025/sample.asc"),
            (r"D:\\Google\\KAIST\\_CCM\\SERS\\2025\\sample.asc", root, "2025/sample.asc"),
            ("file:///D:/Google/KAIST/_CCM/SERS/2025/sample.asc", root, "2025/sample.asc"),
            ("/srv/sers/2025/sample.asc", "/srv/sers", "2025/sample.asc"),
            (r"folder\nested\sample.asc", root, "folder/nested/sample.asc"),
            ("https://example.test/data/sample.asc", root, "https://example.test/data/sample.asc"),
            (REDACTION_SENTINEL, root, REDACTION_SENTINEL),
        )
        for value, privacy_root, expected in allowed:
            with self.subTest(value=value):
                self.assertEqual(sanitize_path_value(value, privacy_root), expected)

        leaks = (
            r"C:\Users\alice\secret\sample.asc",
            r"\\server\share\secret\sample.asc",
            "file:///C:/Users/alice/secret/sample.asc",
            "/home/alice/secret/sample.asc",
        )
        for leak in leaks:
            with self.subTest(leak=leak):
                self.assertEqual(sanitize_path_value(leak, root), REDACTION_SENTINEL)
                sanitized = sanitize_free_text(f"Failure near {leak} while exporting", root)
                self.assertEqual(
                    sanitized,
                    f"Failure near {REDACTION_SENTINEL}",
                )
                for fragment in ("alice", "secret", "C:", "server", "home"):
                    self.assertNotIn(fragment.casefold(), sanitized.casefold())

        safe_values = (
            "See https://example.test/docs/path and http://example.test/assets/file.png",
            "See https://example.test/docs/a/../b?next=C:Private/path unchanged.",
            "Use assets/folder_spectra/plot.png and [[assets/spot_voltage/plot.png]].",
            "Open ![the figure](./assets/figure.png) from a safe relative link.",
            r"Open .\assets\figure.png from a safe relative path.",
            "Compare [the figure](assets/figure.png) with the input/output ratio.",
            "Plot the current / voltage curve for O'Brien's sample.",
            r"Keep Markdown escapes \_draft and \.literal unchanged.",
        )
        for safe in safe_values:
            with self.subTest(safe=safe):
                self.assertEqual(sanitize_free_text(safe, root), safe)
                self.assertFalse(recording._has_path_token(safe, root))

    def test_free_text_redaction_discards_ambiguous_suffix_and_validator_agrees(self) -> None:
        root = r"D:\Google\KAIST\_CCM\SERS"
        cases = (
            (
                "windows-spaces-unicode",
                'Failure near "',
                r"C:\Users\Alice Smith\연구 (비밀)\Secret File.asc",
                '" while exporting',
            ),
            (
                "unc-spaces-unicode",
                'Failure near "',
                r"\\server\Shared Data\연구 (비밀)\Secret File.asc",
                '" while exporting',
            ),
            (
                "file-uri-spaces-unicode",
                'Failure near "',
                "file:///C:/Users/Alice Smith/연구 (비밀)/Secret File.asc",
                '" while exporting',
            ),
            (
                "posix-spaces-unicode",
                'Failure near "',
                "/home/Alice Smith/연구 (비밀)/Secret File.asc",
                '" while exporting',
            ),
            (
                "apostrophe",
                "Failure near '",
                r"C:\Users\O'Brien Smith\Secret File.asc",
                "' while exporting",
            ),
            (
                "escaped-double-quote",
                'Failure near "',
                r'C:\Users\Alice Smith\"Quoted Folder\Secret File.asc',
                '" while exporting',
            ),
            (
                "escaped-backtick",
                "Failure near `",
                r"C:\Users\Alice Smith\`Quoted Folder\Secret File.asc",
                "` while exporting",
            ),
            (
                "escaped-angle",
                "Failure near <",
                r"C:\Users\Alice Smith\>Quoted Folder\Secret File.asc",
                "> while exporting",
            ),
            (
                "newline-posix",
                "Failure near '",
                "/home/Alice Smith/line\nbreak/Secret File.asc",
                "' while exporting\ncontinued diagnostics",
            ),
        )
        for name, prefix, leak, suffix in cases:
            with self.subTest(name=name):
                original = prefix + leak + suffix
                sanitized = sanitize_free_text(original, root)
                self.assertEqual(sanitized, prefix + REDACTION_SENTINEL)
                for fragment in (
                    "alice smith",
                    "secret file",
                    "연구",
                    "비밀",
                    "server",
                    "home",
                    "c:",
                    "quoted folder",
                    "break",
                    "while exporting",
                    "continued diagnostics",
                ):
                    self.assertNotIn(fragment.casefold(), sanitized.casefold())
                self.assertTrue(recording._has_path_token(original, root))
                self.assertFalse(recording._has_path_token(sanitized, root))
                with self.assertRaises(RecordingError) as raised:
                    recording._validate_structure_privacy(
                        {"message": original},
                        root,
                        "summary_manifest.json",
                    )
                self.assertEqual(raised.exception.location, "summary_manifest.json/message")
                recording._validate_structure_privacy(
                    {"message": sanitized},
                    root,
                    "summary_manifest.json",
                )

    def test_ambiguous_relative_path_starts_are_redacted_in_free_text(self) -> None:
        root = r"D:\Google\KAIST\_CCM\SERS"
        leaks = (
            r"C:Private\Alice\secret.asc",
            r"..\Private\Alice\secret.asc",
            "../Private/Alice/secret.asc",
            r"\Private\Alice\secret.asc",
            "/Private/Alice/secret.asc",
        )
        for leak in leaks:
            with self.subTest(leak=leak):
                original = f"Failure near {leak} while exporting"
                sanitized = sanitize_free_text(original, root)
                self.assertEqual(sanitized, f"Failure near {REDACTION_SENTINEL}")
                for fragment in ("private", "alice", "secret", "while exporting"):
                    self.assertNotIn(fragment, sanitized.casefold())
                self.assertTrue(recording._has_path_token(original, root))
                self.assertFalse(recording._has_path_token(sanitized, root))
                with self.assertRaises(RecordingError):
                    recording._validate_structure_privacy(
                        {"message": original},
                        root,
                        "summary_manifest.json",
                    )
                recording._validate_structure_privacy(
                    {"message": sanitized},
                    root,
                    "summary_manifest.json",
                )

    def test_validator_accepts_urls_relative_obsidian_links_sentinel_and_benign_text(self) -> None:
        stage = self.unique("validator")
        (stage / "assets").mkdir(parents=True)
        (stage / "note.md").write_text("note", encoding="utf-8")
        (stage / "assets" / "figure.png").write_bytes(png_bytes())
        markdown = "\n".join((
            "---",
            'type: "test"',
            "---",
            "",
            "See https://example.test/docs/path",
            REDACTION_SENTINEL,
            "[relative](note.md)",
            "[external](https://example.test/docs/path)",
            "[[note.md]]",
            "![[assets/figure.png]]",
            "![relative figure](./assets/figure.png)",
        ))
        recording._validate_markdown(markdown, stage, self.context(environment={}))

        root = r"D:\Google\KAIST\_CCM\SERS"
        leaks = (
            r"C:\Users\alice\secret",
            r"\\server\share\secret",
            "file:///C:/Users/alice/secret",
            "/home/alice/secret",
        )
        for leak in leaks:
            with self.subTest(leak=leak):
                with self.assertRaises(RecordingError) as raised:
                    recording._validate_markdown(
                        f'---\ntype: "test"\n---\n\nFailure near {leak}\n',
                        stage,
                        self.context(environment={}, privacy_root=root),
                    )
                self.assertEqual(raised.exception.code, "absolute_path_in_text")
                self.assertEqual(raised.exception.location, "index.md")
                self.assertNotIn("alice", str(raised.exception).casefold())
                self.assertNotIn("secret", str(raised.exception).casefold())

        with self.assertRaises(RecordingError) as raised:
            recording._validate_structure_privacy(
                {"diagnostics": {"message": r"failed at C:\Users\alice\secret\input.asc"}},
                root,
                "summary_manifest.json",
            )
        self.assertEqual(
            raised.exception.location,
            "summary_manifest.json/diagnostics/message",
        )
        self.assertNotIn("alice", str(raised.exception).casefold())

    def test_png_text_ztxt_and_itxt_accept_benign_metadata_and_reject_all_leaks(self) -> None:
        benign = (
            ("tEXt", "plain calibration note"),
            ("zTXt", "compressed calibration note"),
            ("iTXt", "국제화된 안전한 메모"),
        )
        for kind, text in benign:
            with self.subTest(kind=kind, case="benign"):
                png = self.unique("benign-" + kind).with_suffix(".png")
                png.write_bytes(png_bytes(((kind, "Comment", text),)))
                before = sha256(png)
                inspect_png_text_privacy(
                    png,
                    privacy_root=r"D:\Google\KAIST\_CCM\SERS",
                    location="fixture/" + kind,
                )
                self.assertEqual(sha256(png), before)

        leaks = (
            ("windows", r"C:\Users\alice\secret"),
            ("unc", r"\\server\share\secret"),
            ("file", "file:///C:/Users/alice/secret"),
            ("posix", "/home/alice/secret"),
            ("drive-relative", r"C:Private\alice\secret"),
            ("traversal-windows", r"..\Private\alice\secret"),
            ("traversal-posix", "../Private/alice/secret"),
            ("root-relative-windows", r"\Private\alice\secret"),
            ("apostrophe", r"C:\Users\O'Brien Smith\secret"),
            ("escaped-delimiter", r'/home/alice/\"Quoted Folder/secret'),
            ("newline", "/home/alice/line\nbreak/secret"),
        )
        for kind in ("tEXt", "zTXt", "iTXt"):
            for name, leak in leaks:
                with self.subTest(kind=kind, leak=name):
                    png = self.unique(f"leak-{kind}-{name}").with_suffix(".png")
                    png.write_bytes(png_bytes(((kind, "Comment", f"failed near {leak}"),)))
                    before = sha256(png)
                    with self.assertRaises(RecordingError) as raised:
                        inspect_png_text_privacy(
                            png,
                            privacy_root=r"D:\Google\KAIST\_CCM\SERS",
                            location=f"fixture/{kind}/{name}",
                        )
                    self.assertEqual(raised.exception.code, "absolute_path_in_png_text")
                    self.assertEqual(raised.exception.location, f"fixture/{kind}/{name}/text[0]")
                    self.assertNotIn("alice", str(raised.exception).casefold())
                    self.assertEqual(sha256(png), before)

    def test_malformed_png_text_chunks_report_only_chunk_location(self) -> None:
        malformed = (
            ("tEXt", b"missing-separator"),
            ("zTXt", b"Comment\0\x01not-deflate"),
            ("iTXt", b"Comment\0\x02\0en\0Description\0text"),
        )
        for kind, payload in malformed:
            with self.subTest(kind):
                png = self.unique("malformed-" + kind).with_suffix(".png")
                png.write_bytes(
                    PNG_SIGNATURE
                    + png_chunk(b"IHDR", struct.pack(">IIBBBBB", 1, 1, 8, 6, 0, 0, 0))
                    + png_chunk(kind.encode("ascii"), payload)
                    + png_chunk(b"IEND", b"")
                )
                with self.assertRaises(RecordingError) as raised:
                    inspect_png_text_privacy(png, location="fixture")
                self.assertEqual(raised.exception.code, "malformed_png_text")
                self.assertEqual(raised.exception.location, f"fixture/{kind}")





















    def write_v2_report(
        self,
        name: str,
        *,
        provider_version: str = "1.2.1",
        component_center: float = 2230.0,
        provenance_variant: str = "primary",
        asset_payload: bytes | None = None,
        generated_at: str = "2026-08-28T12:00:00Z",
        diagnostics: dict[str, object] | None = None,
    ) -> tuple[Path, dict[str, object], AnalysisResult]:
        report = self.unique(name)
        source_asset = self.unique(f"{name}-asset").with_suffix(".png")
        source_asset.write_bytes(
            asset_payload
            if asset_payload is not None
            else png_bytes((("tEXt", "Comment", "generic region component plot"),))
        )
        result = staged_recording_result(
            str(self.base_dir / "input-a.asc"),
            provider_version=provider_version,
            component_center=component_center,
            provenance_variant=provenance_variant,
        )
        if diagnostics is not None:
            result.diagnostics = copy.deepcopy(diagnostics)
        manifest = write_report_manifest(
            result,
            report,
            assets={"region_components": (source_asset,)},
            generated_at=generated_at,
        )
        return report, manifest, result

    def test_v2_constants_writer_readers_and_validators_round_trip_semantics(self) -> None:
        self.assertEqual(CONTENT_SCHEMA_VERSION, "sers-recording-content/v2")
        self.assertEqual(BUNDLE_SCHEMA_VERSION, "sers-recording-bundle/v2")
        self.assertEqual(RECORD_SCHEMA_VERSION, "sers-analysis-record/v2")
        vault = self.vault("v2-roundtrip")
        report, manifest, result = self.write_v2_report("v2-roundtrip-report")

        published = publish_completed_export(
            manifest,
            report,
            self.target(vault),
            context=self.context(vault=vault),
        )
        content = load_recording_content(published.final_path / "recording_content.json")
        bundle = load_recording_bundle(published.final_path / "bundle_manifest.json")
        record = load_analysis_record(published.final_path / "index.md")

        self.assertEqual(content["schema_version"], CONTENT_SCHEMA_VERSION)
        self.assertEqual(bundle["schema_version"], BUNDLE_SCHEMA_VERSION)
        self.assertEqual(record["schema_version"], RECORD_SCHEMA_VERSION)
        self.assertTrue(content.publishable)
        self.assertEqual(content["plan_content_sha256"], result.plan.content_sha256)
        self.assertEqual(
            content["baseline_provenance"]["primary"]["provider_version"],
            "1.2.1",
        )
        self.assertEqual(
            content["region_results"][0]["fits"][0]["components"][0]["component_id"],
            "component-a",
        )
        self.assertEqual(
            content["recommendations"][0]["assessments"][0]["residuals"][0]["flags"],
            ("white_residuals",),
        )
        self.assertEqual(
            content["final_decisions"][0]["origin"],
            "cli_auto_unambiguous",
        )
        self.assertEqual(
            {asset["kind"] for asset in content["assets"]},
            {"analysis_report", "region_components"},
        )
        index_markdown = (published.final_path / "index.md").read_text(encoding="utf-8")
        notebook = nbformat.read(published.final_path / "analysis.ipynb", as_version=4)
        notebook_markdown = "\n".join(
            str(cell["source"])
            for cell in notebook.cells
            if cell["cell_type"] == "markdown"
        )
        self.assertIn("[Methodology report](analysis_report.md)", index_markdown)
        self.assertNotIn("![[analysis_report.md]]", index_markdown)
        self.assertIn("[Methodology report](analysis_report.md)", notebook_markdown)
        self.assertNotIn("![analysis_report.md](analysis_report.md)", notebook_markdown)
        self.assertEqual(bundle["content_id"], published.content_id)
        self.assertEqual(record["content_id"], published.content_id)
        self.assertIs(validate_recording_content_v2(content), content)
        self.assertIs(validate_recording_bundle_v2(bundle), bundle)
        self.assertIs(validate_analysis_record_v2(record), record)

    def test_v2_publication_sanitizes_paths_and_manages_asset_integrity(self) -> None:
        vault = self.vault("v2-privacy")
        report, manifest, _ = self.write_v2_report("v2-privacy-report")
        published = publish_completed_export(
            manifest,
            report,
            self.target(vault),
            context=self.context(vault=vault),
        )

        content = load_recording_content(published.final_path / "recording_content.json")
        self.assertEqual(len(content["source_identity"]), 1)
        self.assertRegex(content["source_identity"][0], r"^[0-9a-f]{64}$")
        self.assertEqual(
            content["preprocessing_provenance"]["operator_note"],
            REDACTION_SENTINEL,
        )
        copied_asset = published.final_path / content["assets"][0]["path"]
        self.assertTrue(copied_asset.is_file())
        self.assertEqual(sha256(copied_asset), content["assets"][0]["sha256"])
        for artifact in published.final_path.rglob("*"):
            if artifact.is_file() and artifact.suffix.lower() != ".png":
                text = artifact.read_text(encoding="utf-8")
                self.assertNotIn("D:/outside", text)
                self.assertNotIn(str(self.root), text)

    def test_v2_publication_rejects_invalid_asset_descriptors_before_staging(self) -> None:
        report, manifest, _ = self.write_v2_report("v2-invalid-assets-report")
        manifest_path = report / "summary_manifest.json"
        invalid_cases = (
            ("path", "", "unsafe"),
            ("path", ".", "unsafe"),
            ("path", "..", "unsafe"),
            ("path", "assets/region_components", "file"),
            ("byte_size", True, "byte_size"),
            ("byte_size", 1.5, "byte_size"),
            ("byte_size", -1, "byte_size"),
            ("sha256", "g" * 64, "sha256"),
        )

        for index, (field, value, _message) in enumerate(invalid_cases):
            with self.subTest(field=field, value=value):
                payload = json.loads(json.dumps(manifest))
                payload["assets"][0][field] = value
                manifest_path.write_text(json.dumps(payload), encoding="utf-8")
                vault = self.vault(f"v2-invalid-assets-{index}")
                with self.assertRaises(RecordingError) as raised:
                    publish_completed_export(
                        payload,
                        report,
                        self.target(vault),
                        context=self.context(vault=vault),
                    )
                self.assertEqual(raised.exception.code, "invalid_report_manifest")
                self.assert_no_publication(vault)

    def test_v2_content_identity_is_scientific_and_ignores_event_metadata(self) -> None:
        vault = self.vault("v2-identity")
        target = self.target(vault)
        first_report, first_manifest, _ = self.write_v2_report(
            "v2-identity-a",
            generated_at="2026-08-28T12:00:00Z",
            diagnostics={
                "message": "first execution",
                "elapsed_ms": 10,
                "generated_at": "2026-08-28T12:00:00Z",
                "output_path": "D:/outside/first.json",
            },
        )
        replay_report, replay_manifest, _ = self.write_v2_report(
            "v2-identity-b",
            generated_at="2030-01-01T00:00:00Z",
            diagnostics={
                "message": "replayed execution",
                "elapsed_ms": 999,
                "generated_at": "2030-01-01T00:00:00Z",
                "output_path": "D:/outside/replay.json",
                "worker": {"attempt": 7, "duration_ms": 1234},
            },
        )
        first = publish_completed_export(
            first_manifest,
            first_report,
            target,
            context=self.context(vault=vault, clock=FIXED_TIME, token=TOKEN_A),
        )
        replay = publish_completed_export(
            replay_manifest,
            replay_report,
            target,
            context=self.context(
                vault=vault,
                clock=FIXED_TIME + timedelta(seconds=1),
                token=TOKEN_B,
            ),
        )
        self.assertEqual(first.content_id, replay.content_id)
        self.assertNotEqual(first.run_id, replay.run_id)
        first_content = load_recording_content(first.final_path / "recording_content.json")
        replay_content = load_recording_content(replay.final_path / "recording_content.json")
        self.assertNotEqual(first_content["diagnostics"], replay_content["diagnostics"])

        variants = (
            {"provenance_variant": "changed-plan"},
            {"provider_version": "project-endpoint/v1"},
            {"component_center": 2231.0},
            {"asset_payload": png_bytes((("tEXt", "Comment", "changed asset"),))},
        )
        for index, options in enumerate(variants):
            with self.subTest(options=options):
                report, manifest, _ = self.write_v2_report(
                    f"v2-identity-variant-{index}",
                    **options,
                )
                variant = publish_completed_export(
                    manifest,
                    report,
                    target,
                    context=self.context(
                        vault=vault,
                        clock=FIXED_TIME + timedelta(seconds=index + 2),
                        token=f"{index + 1:016x}",
                    ),
                )
                self.assertNotEqual(variant.content_id, first.content_id)

    def test_static_v1_artifacts_are_read_only_byte_immutable_and_not_republishable(self) -> None:
        fixture_dir = self.unique("static-v1")
        fixture_dir.mkdir()
        report_bytes = b'{"base_dir":"D:/legacy","output_dir":"D:/legacy/report"}\n'
        content_bytes = b'{"schema_version":"sers-recording-content/v1","legacy":true}\n'
        bundle_bytes = (
            b'{"schema_version":"sers-recording-bundle/v1",'
            b'"type":"sers-analysis-record-bundle","inventory":[]}\n'
        )
        record_bytes = (
            b'---\nschema_version: "sers-analysis-record/v1"\n'
            b'type: "sers-analysis-record"\n---\n\n# Static legacy record\n'
        )
        paths = {
            "report": fixture_dir / "summary_manifest.json",
            "content": fixture_dir / "recording_content.json",
            "bundle": fixture_dir / "bundle_manifest.json",
            "record": fixture_dir / "index.md",
        }
        for key, payload in (
            ("report", report_bytes),
            ("content", content_bytes),
            ("bundle", bundle_bytes),
            ("record", record_bytes),
        ):
            paths[key].write_bytes(payload)
        before = {key: path.read_bytes() for key, path in paths.items()}

        report_view = load_report_manifest(paths["report"])
        content_view = load_recording_content(paths["content"])
        bundle_view = load_recording_bundle(paths["bundle"])
        record_view = load_analysis_record(paths["record"])

        self.assertTrue(report_view.is_legacy)
        for view in (content_view, bundle_view, record_view):
            self.assertIsInstance(view, LegacyRecordingArtifactView)
            self.assertFalse(view.publishable)
        with self.assertRaises(RecordingError) as raised:
            publish_completed_export(
                report_view,
                fixture_dir,
                self.target(self.vault("legacy-republish")),
                context=self.context(environment={}),
            )
        self.assertEqual(raised.exception.code, "unsupported_report_version")
        self.assertEqual(
            {key: path.read_bytes() for key, path in paths.items()},
            before,
        )

    def test_v2_future_content_version_is_rejected(self) -> None:
        path = self.unique("future-content").with_suffix(".json")
        path.write_text(
            json.dumps(
                {
                    "schema_version": "sers-recording-content/v3",
                    "type": "sers-recording-content",
                }
            ),
            encoding="utf-8",
        )
        with self.assertRaisesRegex(RecordingError, "unsupported_content_version"):
            load_recording_content(path)

    def test_v2_marker_check_is_distinct_from_the_v1_default_marker(self) -> None:
        marker_dir = self.unique("marker-v2")
        marker_dir.mkdir()
        (marker_dir / "bundle_manifest.json").write_text(
            json.dumps(
                {
                    "schema_version": BUNDLE_SCHEMA_VERSION,
                    "type": BUNDLE_TYPE,
                    "run_id": "run",
                    "content_id": "0" * 64,
                    "recorded_at": "2026-08-28T00:00:00Z",
                    "inventory": [],
                }
            ),
            encoding="utf-8",
        )
        self.assertTrue(_has_supported_marker(marker_dir))
        self.assertTrue(recording._has_supported_marker(marker_dir))

        (marker_dir / "bundle_manifest.json").write_text(
            json.dumps(
                {
                    "schema_version": BUNDLE_SCHEMA_VERSION,
                    "type": BUNDLE_TYPE,
                    "inventory": [],
                }
            ),
            encoding="utf-8",
        )
        self.assertFalse(_has_supported_marker(marker_dir))
        self.assertFalse(recording._has_supported_marker(marker_dir))

    def test_v2_unknown_bundle_field_is_rejected(self) -> None:
        report, manifest, _ = self.write_v2_report("unknown-bundle-report")
        vault = self.vault("unknown-bundle")
        published = publish_completed_export(
            manifest,
            report,
            self.target(vault),
            context=self.context(vault=vault),
        )
        bundle_path = published.final_path / "bundle_manifest.json"
        payload = json.loads(bundle_path.read_text(encoding="utf-8"))
        payload["unknown"] = True
        with self.assertRaisesRegex(RecordingError, "unknown_field"):
            validate_recording_bundle_v2(payload)

    def test_cancelled_v2_publication_leaves_no_partial_bundle(self) -> None:
        vault = self.vault("v2-cancel")
        report, manifest, _ = self.write_v2_report("v2-cancel-report")
        calls = 0

        def cancel_after_stage() -> bool:
            nonlocal calls
            calls += 1
            return calls >= 2

        with self.assertRaises(RecordingError) as raised:
            publish_completed_export(
                manifest,
                report,
                self.target(vault),
                context=self.context(vault=vault),
                cancel_check=cancel_after_stage,
            )
        self.assertEqual(raised.exception.code, "cancelled")
        self.assertEqual(list(vault.rglob("bundle_manifest.json")), [])
        self.assertEqual(
            [path for path in vault.rglob("*") if path.name.endswith(".staging")],
            [],
        )


def test_global_plot_manifest_uses_unique_collision_safe_assets() -> None:
    RecordingTests(
        "test_global_plot_manifest_uses_unique_collision_safe_assets"
    ).debug()


def test_repeated_global_export_returns_collision_without_overwrite(
    tmp_path: Path,
) -> None:
    artifact_dir = tmp_path / "artifacts"
    artifact_dir.mkdir()
    with tempfile.TemporaryDirectory(dir=artifact_dir) as tmpdir:
        root = Path(tmpdir)
        privacy_root = artifact_dir / "task-13-recording-private"
        source = privacy_root / "input.asc"
        source.parent.mkdir(parents=True, exist_ok=True)
        if source.exists():
            assert source.read_text(encoding="utf-8") == "fixture\n"
        else:
            source.write_text("fixture\n", encoding="utf-8")
        report_dir = root / "report"
        asset = root / "global.png"
        asset.write_bytes(png_bytes())
        manifest = write_report_manifest(
            staged_recording_result(str(source)),
            report_dir,
            assets={"global_plot": (asset,)},
            generated_at="2026-09-04T00:00:00.000000Z",
        )
        vault = root / "vault"
        (vault / ".obsidian").mkdir(parents=True)
        target = RecordingTarget(
            vault,
            vault / DEFAULT_RUNS_FOLDER,
            PurePosixPath(DEFAULT_RUNS_FOLDER),
        )
        context = RecordingContext(
            environment={"SERS_OBSIDIAN_VAULT": str(vault)},
            privacy_root=privacy_root,
            clock=lambda: FIXED_TIME,
            event_token_factory=lambda: TOKEN_A,
            volume_identity=lambda _path: "volume-a",
        )
        first = publish_completed_export(manifest, report_dir, target, context=context)
        before = {
            path.relative_to(first.final_path).as_posix(): path.read_bytes()
            for path in first.final_path.rglob("*")
            if path.is_file()
        }
        try:
            publish_completed_export(manifest, report_dir, target, context=context)
        except RecordingError as error:
            collision = error
        else:
            raise AssertionError("a repeated export must not replace the existing run")
        assert collision.code == "run_collision"
        assert collision.location == "recording_target"
        after = {
            path.relative_to(first.final_path).as_posix(): path.read_bytes()
            for path in first.final_path.rglob("*")
            if path.is_file()
        }
        assert after == before
        projection = {
            "schema_version": "task-13-recording-collision/v1",
            "first_publication": {
                "run_id": first.run_id,
                "relative_path": first.vault_relative_path,
                "files": [
                    {
                        "path": relative,
                        "byte_size": len(contents),
                        "sha256": hashlib.sha256(contents).hexdigest(),
                    }
                    for relative, contents in sorted(before.items())
                ],
            },
            "second_publication": {
                "error": {"code": collision.code, "location": collision.location},
                "first_publication_byte_for_byte_unchanged": after == before,
            },
        }
        evidence_path = artifact_dir / "task-13-export-manifest.json"
        encoded = (json.dumps(projection, allow_nan=False, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")
        if evidence_path.exists():
            existing = json.loads(evidence_path.read_text(encoding="utf-8"))
            assert existing["second_publication"] == projection["second_publication"]
            assert existing["first_publication"]["files"]
        else:
            evidence_path.write_bytes(encoded)
            assert json.loads(evidence_path.read_text(encoding="utf-8")) == projection


if __name__ == "__main__":
    unittest.main()
