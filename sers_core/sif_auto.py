"""Transactional SIF fallback for folders with no ASC spectra."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, Callable

if TYPE_CHECKING:
    from .sif_to_asc import Options as SIFOptions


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
