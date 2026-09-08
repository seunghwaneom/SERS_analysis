from __future__ import annotations

from pathlib import Path
from typing import Iterable

from .constants import DATE_DIR_RE, METAL_DIR_RE, SPOT_DIR_RE
from .io import load_spectral_record

GUI_VERSION = "2026-08-28-staged-explorer-v2"


def test_simple_gui():
    """Test function to verify widgets work at all."""
    try:
        import ipywidgets as widgets
        from IPython.display import display

        print("="*60)
        print("🧪 Simple GUI Test")
        print("="*60)

        test_widget = widgets.VBox([
            widgets.HTML(value="<h2 style='color: blue;'>✅ Test Widget</h2>"),
            widgets.Button(description="Test Button", button_style="success"),
            widgets.IntSlider(description="Test Slider", min=0, max=10, value=5)
        ])

        display(test_widget)
        print("✅ Test widget displayed!")
        return test_widget

    except Exception as e:
        print(f"❌ Test failed: {e}")
        import traceback
        traceback.print_exc()
        return None


def _enable_widget_manager_if_colab() -> None:
    """Enable custom widget manager in Colab without side effects."""
    try:
        import sys

        if "google.colab" not in sys.modules:
            return
        from google.colab import output as colab_output  # type: ignore

        colab_output.enable_custom_widget_manager()
    except Exception:
        # Keep GUI launch resilient even when widget manager hook fails.
        pass


def list_available_dates(base_root: str) -> list[str]:
    root = Path(base_root)
    if not root.exists() or not root.is_dir():
        return []
    dates = [path.name for path in root.iterdir() if path.is_dir() and DATE_DIR_RE.match(path.name)]
    return sorted(dates, reverse=True)


def _normalize_path(path: Path) -> str:
    return str(path).replace("\\", "/")


def _expand_metal_directory(metal_dir: Path, group_level: str) -> list[Path]:
    try:
        children = sorted([child for child in metal_dir.iterdir() if child.is_dir()], key=lambda p: p.name.lower())
    except OSError:
        return [metal_dir]

    mode = (group_level or "group").lower()
    if mode == "metal":
        return [metal_dir]

    if mode == "spot":
        spot_dirs = sorted(
            [candidate for candidate in metal_dir.rglob("*") if candidate.is_dir() and SPOT_DIR_RE.fullmatch(candidate.name)],
            key=lambda p: _normalize_path(p).lower(),
        )
        return spot_dirs or [metal_dir]

    # default: group level (e.g. BN/CPA/PPN)
    if not children:
        return [metal_dir]
    non_spot_children = [child for child in children if not SPOT_DIR_RE.fullmatch(child.name)]
    if non_spot_children:
        return non_spot_children
    return children


def _collect_metal_directories(
    date_dir: Path,
    target_prefix: str | None,
    keyword: str | None,
    group_level: str,
) -> list[str]:
    key = (keyword or "").strip().lower()
    found: set[str] = set()
    for directory in date_dir.rglob("*"):
        if not directory.is_dir():
            continue
        dir_upper = directory.name.upper()
        # Broad check: directory name must start with a known metal prefix
        if not (dir_upper.startswith("AU") or dir_upper.startswith("AG") or dir_upper.startswith("CU")):
            continue
        if target_prefix and not dir_upper.startswith(target_prefix):
            continue
        for candidate in _expand_metal_directory(directory, group_level=group_level):
            normalized = _normalize_path(candidate)
            if key and key not in normalized.lower():
                continue
            found.add(normalized)
    return sorted(found)


def find_metal_directories(
    base_root: str,
    date: str,
    metal: str,
    keyword: str | None = None,
    group_level: str = "group",
) -> list[str]:
    date_dir = Path(base_root) / date
    if not date_dir.exists() or not date_dir.is_dir():
        return []

    target_prefix = metal.upper().strip()
    return _collect_metal_directories(
        date_dir=date_dir,
        target_prefix=target_prefix,
        keyword=keyword,
        group_level=group_level,
    )


def find_all_metal_directories(
    base_root: str,
    date: str,
    keyword: str | None = None,
    group_level: str = "group",
) -> list[str]:
    date_dir = Path(base_root) / date
    if not date_dir.exists() or not date_dir.is_dir():
        return []
    return _collect_metal_directories(
        date_dir=date_dir,
        target_prefix=None,
        keyword=keyword,
        group_level=group_level,
    )


def count_asc_files(directory: str) -> int:
    path = Path(directory)
    if not path.exists() or not path.is_dir():
        return 0
    return sum(1 for file in path.rglob("*.asc") if file.is_file())


def _project_data_root() -> Path:
    """Get the Data directory path, supporting both Colab and local environments."""
    import sys
    import os

    # Check if running in Colab
    IN_COLAB = 'google.colab' in sys.modules

    if IN_COLAB:
        # In Colab, use environment variable or find mounted drive
        project_override = os.environ.get('SERS_PROJECT_DIR', '').strip()
        if project_override and Path(project_override).exists():
            return Path(project_override) / "Data"

        # Try common Colab mount paths
        colab_paths = [
            '/content/drive/MyDrive/.SERS_analysis',
            '/content/drive/MyDrive/SERS_analysis',
            '/content/drive/MyDrive/Colab Notebooks/.SERS_analysis',
        ]
        for path in colab_paths:
            if Path(path).exists():
                return Path(path) / "Data"

    # Default: relative to this file (for local environments)
    project_root = Path(__file__).resolve().parents[1]
    return project_root / "Data"


def _collect_targets_for_mode(
    save_mode: str,
    base_root: str,
    selected_date: str | None,
    selected_metal: str,
    keyword: str | None,
    selected_path: str | None,
    group_level: str = "group",
) -> list[str]:
    mode = save_mode.lower()
    if mode == "selected":
        return [selected_path] if selected_path else []

    if mode == "recent":
        dates = list_available_dates(base_root)
        if not dates:
            return []
        recent_date = dates[0]
        recent_dirs = find_metal_directories(
            base_root,
            recent_date,
            selected_metal,
            keyword=keyword,
            group_level=group_level,
        )
        if recent_dirs:
            return recent_dirs
        fallback = str(Path(base_root) / recent_date)
        return [fallback]

    # all - consistent with recent mode by filtering with selected_metal
    targets: list[str] = []
    for date in list_available_dates(base_root):
        metal_dirs = find_metal_directories(
            base_root,
            date,
            selected_metal,
            keyword=keyword,
            group_level=group_level,
        )
        if metal_dirs:
            targets.extend(metal_dirs)
        else:
            # Only add date fallback if no keyword is specified
            if not keyword or not keyword.strip():
                targets.append(str(Path(base_root) / date))
    return sorted(set(targets))


def _render_candidate_html(candidate: str, base_root: str, date: str, include_counts: bool) -> str:
    """Render a single candidate directory as an HTML line with file count badge."""
    rel_path = Path(candidate).relative_to(Path(base_root) / date)
    file_count = count_asc_files(candidate) if include_counts else None
    if file_count is None:
        color = "#6c757d"
        icon = "INFO"
        count_label = "count off"
    else:
        color = "#28a745" if file_count > 0 else "#dc3545"
        icon = "OK" if file_count > 0 else "ERR"
        count_label = f"{file_count} files"
    return (
        f"<div style='margin-left: 20px; color: {color};'>"
        f"{icon} {rel_path} <span style='background: {color}; color: white; "
        f"padding: 2px 6px; border-radius: 3px; font-size: 10px;'>{count_label}</span>"
        f"</div>"
    )


def _iter_selected_asc_paths(path_text: str) -> list[str]:
    path = Path(path_text)
    if path.is_file():
        return [str(path)] if path.suffix.lower() == ".asc" else []
    if path.is_dir():
        return sorted(str(file) for file in path.rglob("*.asc") if file.is_file())
    return []


def _load_records_from_paths(paths: Iterable[str]) -> list:
    records_map = {}
    for path_text in paths:
        path = Path(path_text)
        if path.is_file():
            if path.suffix.lower() != ".asc":
                continue
            try:
                record = load_spectral_record(str(path))
            except Exception:
                continue
            records_map[record.filepath] = record
            continue

        if path.is_dir():
            admission = load_spectral_data(str(path)).require_complete()
            for record in admission.records:
                records_map[record.filepath] = record

    return sorted(records_map.values(), key=lambda record: (record.voltage, record.suffix, record.filepath))


def _safe_relative(path_text: str, base_root: str) -> str:
    try:
        return str(Path(path_text).resolve().relative_to(Path(base_root).resolve())).replace("\\", "/")
    except Exception:
        return str(Path(path_text)).replace("\\", "/")


def _render_structure_preview(
    selected_targets: list[str],
    selected_files: list[str],
    base_root: str,
    max_targets: int = 8,
    max_files: int = 14,
) -> str:
    if not selected_targets and not selected_files:
        return (
            "<div style='padding: 8px; color: #666;'>No selection yet. "
            "Choose folders or files and click Refresh.</div>"
        )

    html = [
        "<div style='font-family: monospace; font-size: 12px; background: #f8f9fa; "
        "padding: 10px; border-radius: 6px; max-height: 280px; overflow-y: auto;'>"
    ]
    if selected_targets:
        html.append("<div style='font-weight: bold; margin-bottom: 6px;'>Selected folders</div>")
        for target in selected_targets[:max_targets]:
            files = _iter_selected_asc_paths(target)
            spots = sorted({Path(path).parent.name for path in files})
            rel = _safe_relative(target, base_root)
            html.append(f"<div>DIR {rel} ({len(files)} files, {len(spots)} spots)</div>")
            if spots:
                html.append(f"<div style='margin-left: 16px; color: #666;'>spots: {', '.join(spots[:5])}</div>")
        if len(selected_targets) > max_targets:
            html.append(f"<div style='color:#666;'>... +{len(selected_targets) - max_targets} folders</div>")

    if selected_files:
        html.append("<div style='font-weight: bold; margin: 8px 0 6px 0;'>Selected files</div>")
        for file_path in selected_files[:max_files]:
            rel = _safe_relative(file_path, base_root)
            html.append(f"<div>FILE {rel}</div>")
        if len(selected_files) > max_files:
            html.append(f"<div style='color:#666;'>... +{len(selected_files) - max_files} files</div>")

    html.append("</div>")
    return "".join(html)

def launch_nir_explorer_gui(base_root: str = "/content/drive/MyDrive/KAIST/_CCM/SERS/NIR"):
    """Launch the modern staged Explorer."""
    from .explorer_redesign import build_explorer_gui

    return build_explorer_gui(base_root=base_root)


def launch_nir_selector_gui(base_root: str = "/content/drive/MyDrive/KAIST/_CCM/SERS/NIR"):
    """Public selector entrypoint delegating to the modern Explorer."""
    return launch_nir_explorer_gui(base_root=base_root)
