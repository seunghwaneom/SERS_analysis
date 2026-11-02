"""Transactional SIF fallback for folders with no ASC spectra."""

from __future__ import annotations

import json
import hashlib
import os
import re
import shutil
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, Callable

if TYPE_CHECKING:
    from .sif_to_asc import Options as SIFOptions


def represented_sif_sources(
    base_dir: str,
    sources: list[str],
    asc_paths: list[str],
    *,
    cancel_check: Callable[[], None] | None = None,
) -> set[str]:
    """Recognize complete converted frame sets using source/output byte evidence.

    Legacy manifests without output hashes cannot prove this correspondence.
    Missing, altered or unsafe evidence leaves the source explicitly pending.
    """
    from .io import P0_OUTPUT_MARKER

    root = Path(base_dir).resolve()
    candidates = {os.path.normcase(str(Path(path).resolve())): path for path in sources}
    known_asc = {os.path.normcase(str(Path(path).resolve())) for path in asc_paths}
    represented: set[str] = set()

    def relative_file(parent: Path, value: object) -> Path:
        if not isinstance(value, str):
            raise ValueError("Missing relative path")
        relative = Path(value)
        if relative.is_absolute() or relative.drive or ".." in relative.parts:
            raise ValueError("Unsafe relative path")
        path = parent / relative
        if not path.resolve().is_relative_to(root):
            raise ValueError("Path leaves input root")
        return path

    def digest(path: Path) -> str:
        if cancel_check:
            cancel_check()
        with path.open("rb") as stream:
            return hashlib.file_digest(stream, "sha256").hexdigest()

    for current, dirs, files in os.walk(root):
        if cancel_check:
            cancel_check()
        dirs[:] = [d for d in dirs if not (Path(current) / d / P0_OUTPUT_MARKER).exists()]
        for name in files:
            if not re.fullmatch(r"sif_to_asc_manifest(?:_\d{4,})?\.json", name):
                continue
            manifest_path = Path(current) / name
            try:
                if not manifest_path.resolve().is_relative_to(root):
                    continue
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                if manifest["schema_version"] != "SERS_SIF_to_ASC/1.1":
                    continue
                mode = manifest["settings"]["frames"]
                if manifest["settings"]["dry_run"] is not False:
                    continue
                for entry in manifest["files"]:
                    source = relative_file(manifest_path.parent, entry["relative_source"])
                    key = os.path.normcase(str(source.resolve()))
                    if key not in candidates or entry["status"] != "processed":
                        continue
                    frames = entry["number_of_frames"]
                    if type(frames) is not int or frames < 1:
                        continue
                    if frames == 1:
                        suffixes = [""]
                    elif mode == "separate":
                        suffixes = [f"_frame{i:04d}" for i in range(1, frames + 1)]
                    elif mode == "first":
                        suffixes = ["_frame0001"]
                    elif mode in {"mean", "sum"}:
                        suffixes = [f"_{mode}{frames}"]
                    else:
                        continue
                    expected = {source.with_name(source.stem + suffix + ".asc") for suffix in suffixes}
                    outputs = entry["outputs"]
                    if len(outputs) != len(expected):
                        continue
                    paths = [relative_file(manifest_path.parent, item["relative_output"]) for item in outputs]
                    if set(paths) != expected or any(
                        os.path.normcase(str(path.resolve())) not in known_asc for path in paths
                    ):
                        continue
                    if digest(source) != entry["source_sha256"]:
                        continue
                    if all(
                        item["status"] == "written"
                        and item["validation"] == "existing_ASC_loader_roundtrip_passed"
                        and digest(path) == item["output_sha256"]
                        for path, item in zip(paths, outputs)
                    ):
                        represented.add(candidates[key])
            except (OSError, ValueError, KeyError, TypeError):
                # A manifest is optional evidence, never permission to hide a
                # raw source when the declared conversion cannot be verified.
                continue
    return represented


def convert_missing_asc(
    base_dir: str,
    *,
    cancel_check: Callable[[], None] | None = None,
    options: SIFOptions | None = None,
) -> None:
    """Convert only if no ASC was discovered, publishing all files together.

    Conversion uses a temporary output directory. A single bad input aborts
    the whole cohort, leaving no successful but incomplete ASC cohort behind.
    Existing files are never overwritten.
    """
    from .io import InputAdmissionError, P0_OUTPUT_MARKER
    from .sif_to_asc import MANIFEST_NAME, Options, convert_tree

    root = Path(base_dir).resolve()
    sources = []
    for current, dirs, files in os.walk(root):
        if cancel_check:
            cancel_check()
        dirs[:] = [
            d for d in dirs
            if not (Path(current) / d / P0_OUTPUT_MARKER).exists()
            and not (Path(current) / d).is_symlink()
        ]
        for name in files:
            path = Path(current) / name
            if path.suffix.lower() == ".sif":
                sources.append(path)
    if not sources:
        return

    options = options or Options()
    if options.dry_run or not options.recursive:
        raise InputAdmissionError("Folder intake requires recursive conversion with dry_run=False")
    with tempfile.TemporaryDirectory(prefix="sers_sif_") as tmp:
        staged = Path(tmp)
        def progress(_line: str) -> None:
            if cancel_check:
                cancel_check()

        result = convert_tree(root, staged, options, progress=progress)
        if cancel_check:
            cancel_check()
        failures = [item for item in result["files"] if item["status"] == "error"]
        if failures or not result["summary"]["asc_written"]:
            details = "\n".join(f"{item['relative_source']}: {item['error']}" for item in failures)
            raise InputAdmissionError(
                "SIF 자동 변환이 중단되어 분석하지 않았습니다.\n"
                + (details or "ASC 출력이 없습니다.") + "\n"
                "Panel의 SIF 변환 설정에서 보정축(nm/Raman shift)을 선택하거나 "
                "같은 파일의 원본 Solis ASC 폴더를 지정할 수 있습니다. "
                "CLI에서는 다음 예시의 nm를 실제 단위에 맞게 "
                "nm 또는 raman으로 지정하세요.\n"
                f'python -m sers_core.sif_to_asc "{root}" -o "{root}" --sif-axis nm\n'
                "메타데이터에 여기광이 없을 때만 확인된 값을 "
                "--laser-nm 633.3처럼 추가하세요. 변환 결과와 오류를 확인한 후 분석하세요."
            )
        # Rebase paths in the audit manifest before publication.
        result["output_root"] = str(root)
        for item in result["files"]:
            for out in item.get("outputs", []):
                out["output"] = str(root / out["relative_output"])
        (staged / MANIFEST_NAME).write_text(
            json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        files = sorted(p for p in staged.rglob("*") if p.is_file())
        created = []
        try:
            for source in files:
                if cancel_check:
                    cancel_check()
                target = root / source.relative_to(staged)
                if source == staged / MANIFEST_NAME:
                    serial = 1
                    while target.exists():
                        target = root / f"sif_to_asc_manifest_{serial:04d}.json"
                        serial += 1
                target.parent.mkdir(parents=True, exist_ok=True)
                # O_EXCL also prevents clobbering a file created concurrently.
                with source.open("rb") as src, target.open("xb") as dst:
                    created.append(target)
                    shutil.copyfileobj(src, dst)
        except BaseException:
            for target in reversed(created):
                target.unlink(missing_ok=True)
            raise
