#!/usr/bin/env python3
"""Convert Andor Solis SIF (FVB) spectra into SERS_analysis-compatible ASC.

Requires: numpy, sif_parser (pip install numpy sif_parser)
No baseline correction, despiking, interpolation, or intensity normalization.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
from concurrent.futures import CancelledError
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np


KST = timezone(timedelta(hours=9))
MANIFEST_NAME = "sif_to_asc_manifest.json"


class ConversionError(ValueError):
    """A spectrum cannot be exported without risking misinterpretation."""


class UnknownAxisUnitError(ConversionError):
    """Calibration exists but its physical unit needs additional evidence."""


@dataclass(frozen=True)
class Options:
    laser_nm: float | None = None    # None: use SIF RamanExWavelength
    sif_axis: str = "auto"           # auto | nm | raman
    frames: str = "separate"         # separate | first | mean | sum
    vertical: str = "error"          # error | mean | sum
    recursive: bool = True
    dry_run: bool = False
    include_date_header: bool = True
    reference_dir: Path | None = None


def safe_json(value: Any) -> Any:
    """Turn selected SIF metadata into JSON-compatible values."""
    if isinstance(value, np.ndarray):
        return safe_json(value.tolist())
    if isinstance(value, np.generic):
        return safe_json(value.item())
    if isinstance(value, bytes):
        return value.decode("utf-8", "replace")
    if isinstance(value, (str, int, float, bool)) or value is None:
        if isinstance(value, float) and not math.isfinite(value):
            return None
        return value
    if isinstance(value, dict):
        return {str(k): safe_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [safe_json(x) for x in value]
    return str(value)


def _finite_positive(value: Any) -> float | None:
    try:
        f = float(value)
    except (ValueError, TypeError):
        return None
    return f if math.isfinite(f) and f > 0 else None


def excitation_nm(
    info: dict[str, Any], chosen_nm: float | None,
) -> tuple[float, list[str], str]:
    """Prefer the SIF's saved laser wavelength to reproduce Solis Raman shifts.

    An explicit --laser-nm still overrides the SIF setting. The former hard-coded
    633.3 nm default caused a ~0.997 cm^-1 error on the 2026-08-28 633.26 nm
    reference SIF/ASC pair; do not silently replace a measured SIF wavelength.
    """
    reported = _finite_positive(info.get("RamanExWavelength"))
    if chosen_nm is None:
        if reported is not None:
            return reported, [], "sif_RamanExWavelength"
        raise ConversionError(
            "SIF has no valid RamanExWavelength. The laser wavelength cannot "
            "be inferred reliably; specify --laser-nm (e.g. 633.26) after "
            "checking your Solis measurement settings."
        )

    if not math.isfinite(chosen_nm) or chosen_nm <= 0:
        raise ConversionError("--laser-nm must be a finite, positive number")
    notes: list[str] = []
    if reported is not None:
        shift_offset = 1e7 * (1.0 / chosen_nm - 1.0 / reported)
        if abs(shift_offset) >= 0.1:
            notes.append(
                f"Explicit laser {chosen_nm:g} nm differs from SIF {reported:g} nm; "
                f"this changes Raman shift by {shift_offset:+.4f} cm^-1. "
                "Use SIF auto (omit --laser-nm) to reproduce the original Solis ASC."
            )
    return chosen_nm, notes, "explicit_user_setting"


def axis_unit(
    calibration: np.ndarray, info: dict[str, Any], requested: str,
    laser_nm: float | None = None,
) -> tuple[str, str]:
    """Identify the *raw polynomial* unit; display-axis labels are not enough.

    In particular FrameAxis can say Raman shift while the polynomial is in nm.
    Never decide the unit from numerical range.
    """
    if requested in ("nm", "raman"):
        return requested, "explicit_user_setting"
    if requested != "auto":
        raise ConversionError(f"Unknown SIF axis setting: {requested}")
    # Only keys explicitly documenting the calibration polynomial qualify.
    label = str(safe_json(info.get("CalibrationUnits", ""))).strip().lower()
    if label in ("nm", "nanometer", "nanometers", "nanometre", "nanometres"):
        return "nm", "metadata:CalibrationUnits"
    if label in ("cm-1", "cm^-1", "cm⁻¹", "raman shift"):
        return "raman", "metadata:CalibrationUnits"
    raise UnknownAxisUnitError(
        "Raw SIF calibration unit is not labelled. Select the verified unit "
        "with --sif-axis nm/raman, or supply the corresponding original Solis "
        "ASC with --reference-dir for automatic comparison. A display-axis "
        "label or numeric range alone does not establish the calibration unit."
    )


def _axis_from_reference(
    calibrated: np.ndarray,
    signals: np.ndarray,
    info: dict[str, Any],
    options: Options,
    relative_source: Path,
) -> tuple[str, str, dict[str, Any]]:
    """Resolve an unlabelled unit by a unique match to a paired Solis ASC.

    Match all native coordinates AND intensities, not just peak locations or
    numerical ranges. No wavelength/axis fitting or interpolation is allowed.
    The evidence applies to this one source, never to an entire folder.
    """
    if options.reference_dir is None:
        raise UnknownAxisUnitError("A paired Solis reference ASC is required")
    if signals.shape[0] != 1:
        raise UnknownAxisUnitError(
            "Reference-based unit detection currently requires a single-frame "
            "SIF; specify the verified unit for multi-frame inputs."
        )
    reference = options.reference_dir / relative_source.with_suffix(".asc")
    if not reference.is_file():
        reference = options.reference_dir / relative_source.parent / (relative_source.stem + "_sig.asc")
    if not reference.is_file():
        raise UnknownAxisUnitError(f"Paired Solis reference ASC not found: {reference}")
    from sers_core.io import load_spectral_record

    record = load_spectral_record(str(reference))
    rx, ry = _sorted_xy(record.wavenumbers, record.intensities)
    if rx.size != signals.shape[1]:
        raise UnknownAxisUnitError("Solis reference and SIF have different point counts")
    candidates = {"raman": calibrated[0]}
    try:
        laser, _, _ = excitation_nm(info, options.laser_nm)
        candidates["nm"] = raman_shift(calibrated[0], "nm", laser)
    except ConversionError:
        # Already-calibrated Raman coordinates need no excitation wavelength.
        pass
    matches: dict[str, dict[str, Any]] = {}
    for unit, candidate in candidates.items():
        x, y = _sorted_xy(candidate, signals[0])
        dx = float(np.max(np.abs(rx - x)))
        dy = float(np.max(np.abs(ry - y)))
        if dx <= 0.005 and np.allclose(ry, y, rtol=1e-6, atol=1e-6):
            matches[unit] = {"max_abs_raman_cm1": dx, "max_abs_counts": dy}
    if len(matches) != 1:
        raise UnknownAxisUnitError(
            "Solis reference does not uniquely establish the raw calibration "
            f"unit ({len(matches)} matching interpretations). Check the paired "
            "file, excitation wavelength and calibration; no ASC was generated."
        )
    unit = next(iter(matches))
    evidence = {
        "reference_path": str(reference),
        "reference_sha256": _digest(reference),
        "points": int(rx.size),
        "axis_tolerance_cm1": 0.005,
        "intensity_rtol": 1e-6,
        "intensity_atol": 1e-6,
        **matches[unit],
    }
    return unit, "paired_solis_ASC_unique_match", evidence


def raman_shift(raw_x: np.ndarray, unit: str, laser_nm: float | None) -> np.ndarray:
    if unit == "raman":
        return np.asarray(raw_x, dtype=np.float64).copy()
    if unit == "nm":
        if laser_nm is None:
            raise ConversionError("Excitation wavelength required for nm calibration")
        if np.any(raw_x <= 0):
            raise ConversionError("Nonpositive wavelength in SIF calibration")
        return 1.0e7 * (1.0 / laser_nm - 1.0 / raw_x)
    raise ConversionError(f"Unknown unit: {unit}")


def _uncalibrated_pixel_axis(x: np.ndarray) -> bool:
    """Detect common SIF identity calibration: x = 1, 2, ... N."""
    pixel = np.arange(1, x.shape[-1] + 1, dtype=np.float64)
    return bool(np.allclose(x, pixel, rtol=0.0, atol=1e-5) or
                np.allclose(x, pixel - 1, rtol=0.0, atol=1e-5))


def _extract_x_for_frames(
    info: dict[str, Any],
    nframe: int,
    width: int,
    parser: Any,
) -> np.ndarray:
    try:
        calibrated = parser.utils.extract_calibration(info)
    except (ValueError, TypeError, KeyError, AttributeError) as exc:
        raise ConversionError(f"Could not read SIF calibration polynomial: {exc}") from exc
    if calibrated is None:
        raise ConversionError("SIF has no x-axis calibration; cannot create a Raman-shift ASC")
    x = np.asarray(calibrated, dtype=np.float64)
    if x.ndim == 1 and x.shape == (width,):
        x = np.broadcast_to(x, (nframe, width)).copy()
    elif x.ndim == 2 and x.shape == (nframe, width):
        x = x.copy()
    else:
        raise ConversionError(
            f"Calibration shape {x.shape} is incompatible with SIF "
            f"({nframe} frames x {width} pixels)."
        )
    if not np.all(np.isfinite(x)):
        raise ConversionError("SIF calibration contains NaN/inf")
    if any(_uncalibrated_pixel_axis(row) for row in x):
        raise ConversionError(
            "SIF contains an uncalibrated pixel axis (1..N); "
            "recalibrate in Solis rather than labeling pixels as cm^-1."
        )
    return x


def _collapse_vertical(image: np.ndarray, mode: str) -> np.ndarray:
    if image.ndim == 1:
        image = image.reshape(1, 1, -1)
    elif image.ndim == 2:
        image = image[np.newaxis, :, :]
    if image.ndim != 3:
        raise ConversionError(f"Unexpected SIF data shape {image.shape}; expected (frames, rows, pixels)")
    nframes, height, width = image.shape
    if nframes < 1 or width < 2:
        raise ConversionError(f"Invalid SIF array shape {image.shape}")
    if height == 1:
        return np.asarray(image[:, 0, :], dtype=np.float64)
    if mode == "error":
        raise ConversionError(
            f"SIF has {height} vertical rows, not FVB. "
            "Use --vertical sum/mean only if combining CCD rows is intended."
        )
    if mode == "sum":
        return np.sum(image, axis=1, dtype=np.float64)
    if mode == "mean":
        return np.mean(image, axis=1, dtype=np.float64)
    raise ConversionError(f"Invalid --vertical mode: {mode}")


def _datetime_header(info: dict[str, Any]) -> str | None:
    """Map SIF ExperimentTime (Unix seconds) to a tagged KST local time."""
    epoch = _finite_positive(info.get("ExperimentTime"))
    if epoch is None or not (631152000 <= epoch < 4102444800):
        return None
    dt = datetime.fromtimestamp(epoch, tz=timezone.utc).astimezone(KST)
    return "Date and Time: " + dt.strftime("%a %b %d %H:%M:%S.%f %Y")


def _prepare_frames(
    signals: np.ndarray,
    shifts: np.ndarray,
    mode: str,
) -> list[tuple[str, np.ndarray, np.ndarray]]:
    nframe = int(signals.shape[0])
    if shifts.shape != signals.shape:
        raise ConversionError("Different number of calibrated x points and detector data points")
    if not np.all(np.isfinite(signals)):
        raise ConversionError("SIF intensity contains NaN/inf; refusing silent row deletion")

    if mode == "separate":
        names = ["" if nframe == 1 else f"_frame{i+1:04d}" for i in range(nframe)]
        return [(names[i], shifts[i], signals[i]) for i in range(nframe)]
    if mode == "first":
        return [("" if nframe == 1 else "_frame0001", shifts[0], signals[0])]
    if mode not in ("mean", "sum"):
        raise ConversionError(f"Unknown frame mode: {mode}")
    # Mean/sum must not combine spectra on different native wavelength grids.
    if not np.allclose(shifts, shifts[0][None, :], atol=1e-7, rtol=0.0):
        raise ConversionError(
            "Frames have different calibration axes; cannot mean/sum without "
            "interpolation. Use --frames separate."
        )
    val = np.mean(signals, axis=0) if mode == "mean" else np.sum(signals, axis=0)
    suffix = "" if nframe == 1 else f"_{mode}{nframe}"
    return [(suffix, shifts[0], val)]


def _sorted_xy(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if x.ndim != 1 or y.ndim != 1 or x.size != y.size or x.size < 2:
        raise ConversionError("An ASC spectrum must have at least two x/y pairs")
    if not np.all(np.isfinite(x)) or not np.all(np.isfinite(y)):
        raise ConversionError("Spectrum has NaN/inf")
    order = np.argsort(x, kind="stable")
    x, y = x[order], y[order]
    if np.any(np.diff(x) <= 1e-9):
        raise ConversionError("Duplicated/indistinguishable Raman shift coordinates")
    return x, y


def _write_asc(path: Path, x: np.ndarray, y: np.ndarray, header: str | None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="ascii", newline="\n") as file:
        try:
            if header:
                file.write(header + "\n")
                file.write("# Timezone: Asia/Seoul; ExperimentTime assumed to be Unix UTC seconds\n")
            for xx, yy in zip(x, y):
                file.write(f"{xx:.12f}\t{yy:.9g}\n")
        except BaseException:
            file.close()
            path.unlink(missing_ok=True)
            raise


def _load_reference_asc(path: Path) -> tuple[np.ndarray, np.ndarray]:
    xx: list[float] = []
    yy: list[float] = []
    for line in path.read_text(encoding="latin-1").splitlines():
        chunks = line.split()
        if len(chunks) < 2:
            continue
        try:
            x, y = float(chunks[0]), float(chunks[1])
        except ValueError:
            continue
        if np.isfinite(x) and np.isfinite(y):
            xx.append(x)
            yy.append(y)
    return _sorted_xy(np.asarray(xx), np.asarray(yy))


def compare_reference(
    reference_dir: Path,
    relative_path: Path,
    x: np.ndarray,
    y: np.ndarray,
) -> dict[str, Any]:
    """Compare to an independently Solis-exported ASC, if it exists."""
    reference = reference_dir / relative_path.with_suffix(".asc")
    if not reference.is_file():
        alt = reference_dir / relative_path.parent / (relative_path.stem + "_sig.asc")
        if alt.is_file():
            reference = alt
        else:
            return {"status": "reference_not_found", "expected_path": str(reference)}
    try:
        rx, ry = _load_reference_asc(reference)
    except Exception as exc:
        return {"status": "reference_invalid", "path": str(reference), "error": str(exc)}
    if rx.size != x.size:
        return {"status": "different_length", "path": str(reference),
                "reference_points": int(rx.size), "converted_points": int(x.size)}
    max_dx = float(np.max(np.abs(rx - x)))
    max_dy = float(np.max(np.abs(ry - y)))
    mean_dy = float(np.mean(np.abs(ry - y)))
    rmse_dx = float(np.sqrt(np.mean((rx - x) ** 2)))
    exact_counts = int(np.count_nonzero(ry == y))
    # Reporting thresholds are QA hints, not guaranteed instrument precision.
    tolerance_y = 0.5 + 1e-4 * float(max(np.max(np.abs(ry)), np.max(np.abs(y))))
    match = max_dx <= 0.15 and max_dy <= tolerance_y
    return {"status": "match" if match else "review_difference", "path": str(reference),
            "max_abs_raman_cm1": max_dx, "rms_raman_cm1": rmse_dx,
            "max_abs_counts": max_dy, "mean_abs_counts": mean_dy,
            "exact_count_pairs": exact_counts,
            "total_count_pairs": int(rx.size),
            "review_threshold_cm1": 0.15, "review_threshold_counts": tolerance_y}


def _digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while block := fh.read(1024 * 1024):
            h.update(block)
    return h.hexdigest()


def convert_one(
    source: Path,
    source_root: Path,
    target_root: Path,
    options: Options,
) -> dict[str, Any]:
    """Convert one file. Caller records failures and continues other inputs."""
    try:
        import sif_parser
    except ImportError as exc:
        raise ConversionError("Install dependency: py -m pip install numpy sif_parser") from exc

    rel = source.relative_to(source_root)
    entry: dict[str, Any] = {
        "source": str(source),
        "relative_source": str(rel),
        "source_sha256": _digest(source),
        "status": "processed",
        "outputs": [],
    }
    try:
        data, info = sif_parser.np_open(str(source))
    except CancelledError:
        raise
    except Exception as exc:
        raise ConversionError(f"sif_parser could not read SIF: {exc}") from exc
    info = dict(info)
    signal = _collapse_vertical(np.asarray(data), options.vertical)
    nframe, width = signal.shape
    calibrated = _extract_x_for_frames(info, nframe, width, sif_parser)
    axis_evidence = None
    try:
        raw_unit, origin = axis_unit(calibrated, info, options.sif_axis)
    except UnknownAxisUnitError:
        if options.reference_dir is None:
            raise
        raw_unit, origin, axis_evidence = _axis_from_reference(
            calibrated, signal, info, options, rel,
        )
    if raw_unit == "nm":
        laser, notes, laser_source = excitation_nm(info, options.laser_nm)
    else:
        laser, notes, laser_source = None, [], "not_required_for_raman_axis"
    shifts = raman_shift(calibrated, raw_unit, laser)
    if not np.all(np.isfinite(shifts)):
        raise ConversionError("Nonfinite Raman shift derived from SIF calibration")

    entry.update({
        "shape_frames_rows_pixels": list(np.asarray(data).shape),
        "number_of_frames": nframe,
        "sif_axis_unit": raw_unit,
        "axis_unit_decision": origin,
        "axis_unit_evidence": axis_evidence,
        "laser_nm_used": laser,
        "laser_nm_source": laser_source,
        "sif_laser_nm": _finite_positive(info.get("RamanExWavelength")),
        "sif_metadata": safe_json(info),
        "warnings": notes,
    })
    header = _datetime_header(info) if options.include_date_header else None
    pieces = _prepare_frames(signal, shifts, options.frames)
    # Check every frame before publishing any, so a bad later frame cannot
    # leave an apparently complete partial acquisition behind.
    prepared = []
    for suffix, x_raw, intensity in pieces:
        x, y = _sorted_xy(x_raw, intensity)
        rel_out = rel.parent / (rel.stem + suffix + ".asc")
        out = target_root / rel_out
        if not out.resolve().is_relative_to(target_root.resolve()):
            raise ConversionError(f"Output path leaves destination root: {out}")
        prepared.append((x, y, rel_out, out))
    created = []
    try:
        for x, y, rel_out, out in prepared:
            item: dict[str, Any] = {
                "output": str(out), "relative_output": str(rel_out),
                "points": int(len(x)),
                "shift_min_cm1": float(x[0]), "shift_max_cm1": float(x[-1]),
                "min_counts": float(np.min(y)), "max_counts": float(np.max(y)),
            }
            if options.reference_dir is not None:
                item["solis_reference_check"] = (
                    compare_reference(options.reference_dir, rel, x, y)
                    if nframe == 1 else {"status": "multi_frame_not_compared"}
                )
            if options.dry_run:
                item["status"] = "dry_run"
            elif out.exists():
                item["status"] = "skipped_existing"
            else:
                _write_asc(out, x, y, header)
                created.append(out)
                from sers_core.io import load_spectral_record
                record = load_spectral_record(str(out))
                if (record.wavenumbers.shape != x.shape or
                    not np.allclose(record.wavenumbers, x, rtol=0, atol=1e-9) or
                    not np.allclose(record.intensities, y, rtol=6e-9, atol=1e-12)):
                    raise ConversionError(f"ASC round-trip validation failed: {out}")
                item["status"] = "written"
                item["validation"] = "existing_ASC_loader_roundtrip_passed"
                item["output_sha256"] = _digest(out)
            entry["outputs"].append(item)
    except BaseException:
        for out in created:
            out.unlink(missing_ok=True)
        raise

    return entry


def convert_tree(
    source_path: Path,
    target_root: Path | None,
    options: Options,
    progress: Callable[[str], None] = print,
) -> dict[str, Any]:
    source_path = source_path.expanduser().resolve()
    if not source_path.exists():
        raise ConversionError(f"Input does not exist: {source_path}")
    if not source_path.is_file() and not source_path.is_dir():
        raise ConversionError(f"Not a file or folder: {source_path}")
    if source_path.is_file():
        if source_path.suffix.lower() != ".sif":
            raise ConversionError("Input file must have the .sif extension")
        root = source_path.parent
        files = [source_path]
    else:
        root = source_path
        if (root / ".sers_run_output").exists():
            raise ConversionError("Selected folder is a previous analysis output")
        files = []
        for directory, subdirs, names in os.walk(root, followlinks=False):
            subdirs[:] = [d for d in subdirs
                          if not (Path(directory) / d / ".sers_run_output").exists()
                          and not (Path(directory) / d).is_symlink()]
            files.extend(Path(directory) / n for n in names if Path(n).suffix.lower() == ".sif")
            if not options.recursive:
                break
        files.sort()

    if not files:
        raise ConversionError(f"No .sif files found in {source_path}")
    if target_root is None:
        base = source_path if source_path.is_dir() else source_path.parent
        target_root = base.parent / (base.name + "_ASC")
    target_root = target_root.expanduser().resolve()
    if options.reference_dir is not None:
        ref = options.reference_dir.expanduser().resolve()
        if not ref.is_dir():
            raise ConversionError(f"Reference folder not found: {ref}")
        if ref == target_root:
            raise ConversionError(
                "Reference directory must contain the original Solis ASC, "
                "not the destination for generated ASC."
            )
        options = Options(**{**asdict(options), "reference_dir": ref})

    # Never modify source SIF. If target overlaps its directory, only .asc files
    # are created; existing .asc files are always protected.
    progress(f"Input: {root} | SIF files: {len(files)} | ASC output: {target_root}")
    entries: list[dict[str, Any]] = []
    for number, source in enumerate(files, start=1):
        try:
            if not source.resolve().is_relative_to(root):
                raise ConversionError(f"SIF link points outside input root: {source}")
            item = convert_one(source, root, target_root, options)
            entries.append(item)
            written = sum(x["status"] == "written" for x in item["outputs"])
            skipped = sum(x["status"] == "skipped_existing" for x in item["outputs"])
            rmin = min(z["shift_min_cm1"] for z in item["outputs"])
            rmax = max(z["shift_max_cm1"] for z in item["outputs"])
            progress(f"[{number}/{len(files)}] OK {source.relative_to(root)} "
                     f"[{item['sif_axis_unit']} -> cm^-1; {rmin:.2f}..{rmax:.2f}; "
                     f"{written} written, {skipped} skipped]")
            for note in item.get("warnings", []):
                progress(f"   WARNING: {note}")
            for out in item["outputs"]:
                check = out.get("solis_reference_check", {})
                if check.get("status") == "review_difference":
                    progress(f"   REVIEW: Solis ASC differs: {check}")
        except CancelledError:
            raise
        except Exception as exc:
            entries.append({"source": str(source), "relative_source": str(source.relative_to(root)),
                            "status": "error", "error": str(exc), "outputs": []})
            progress(f"[{number}/{len(files)}] ERROR {source.relative_to(root)}: {exc}")

    counts = {
        "sources": len(entries),
        "errors": sum(x["status"] == "error" for x in entries),
        "asc_written": sum(y["status"] == "written" for x in entries for y in x["outputs"]),
        "asc_existing": sum(y["status"] == "skipped_existing" for x in entries for y in x["outputs"]),
        "asc_dry_run": sum(y["status"] == "dry_run" for x in entries for y in x["outputs"]),
        "reference_differences": sum(
            y.get("solis_reference_check", {}).get("status") == "review_difference"
            for x in entries for y in x["outputs"]
        ),
    }
    manifest: dict[str, Any] = {
        "schema_version": "SERS_SIF_to_ASC/1.1",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "input": str(source_path),
        "output_root": str(target_root),
        "settings": {k: str(v) if isinstance(v, Path) else v for k, v in asdict(options).items()},
        "summary": counts,
        "files": entries,
    }
    if not options.dry_run:
        target_root.mkdir(parents=True, exist_ok=True)
        manifest_path = target_root / MANIFEST_NAME
        serial = 1
        while True:
            try:
                with manifest_path.open("x", encoding="utf-8") as fh:
                    fh.write(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
                break
            except FileExistsError:
                manifest_path = target_root / f"sif_to_asc_manifest_{serial:04d}.json"
                serial += 1
        progress(f"Manifest: {manifest_path}")
    progress(f"Summary: {counts}")
    return manifest


def launch_gui() -> int:
    from sers_core.folder_defaults import default_data_root

    try:
        import tkinter as tk
        from tkinter import filedialog, messagebox, ttk
    except ImportError as exc:
        raise ConversionError("Tkinter is unavailable; use the command-line interface") from exc

    root = tk.Tk()
    root.title("Andor SIF → SERS ASC")
    root.geometry("720x420")
    root.minsize(570, 350)
    inp = tk.StringVar()
    out = tk.StringVar()
    refs = tk.StringVar()
    axis = tk.StringVar(value="auto")
    frame = tk.StringVar(value="separate")
    laser = tk.StringVar(value="auto")

    body = ttk.Frame(root, padding=14)
    body.pack(fill="both", expand=True)
    body.columnconfigure(1, weight=1)

    def browse_input() -> None:
        value = filedialog.askdirectory(
            title="SIF 파일이 있는 폴더 선택", initialdir=inp.get() or str(default_data_root()),
        )
        if value:
            inp.set(value)
            p = Path(value)
            out.set(str(p.parent / (p.name + "_ASC")))

    def browse_output() -> None:
        value = filedialog.askdirectory(
            title="ASC 저장 폴더 선택 (필요하면 새 폴더 생성)",
            initialdir=inp.get() or str(default_data_root()),
        )
        if value:
            out.set(value)

    def browse_reference() -> None:
        value = filedialog.askdirectory(
            title="기존 Solis ASC 폴더 선택 (선택 사항)",
            initialdir=refs.get() or inp.get() or str(default_data_root()),
        )
        if value:
            refs.set(value)

    for i, (title, variable, command) in enumerate([
        ("SIF 폴더", inp, browse_input),
        ("ASC 저장 폴더", out, browse_output),
        ("기존 Solis ASC 폴더 (검증용, 선택)", refs, browse_reference),
    ]):
        ttk.Label(body, text=title).grid(row=i, column=0, sticky="w", pady=5)
        ttk.Entry(body, textvariable=variable).grid(row=i, column=1, sticky="ew", padx=(8, 6))
        ttk.Button(body, text="찾아보기", command=command).grid(row=i, column=2)

    ttk.Label(body, text="SIF x축 단위").grid(row=3, column=0, sticky="w", pady=(14, 4))
    ttk.Combobox(body, textvariable=axis, values=["auto", "nm", "raman"], state="readonly", width=15).grid(row=3, column=1, sticky="w", padx=8)
    ttk.Label(body, text="auto: 불명확하면 변환 중단").grid(row=3, column=2, sticky="w")

    ttk.Label(body, text="Laser (nm; auto = SIF)").grid(row=4, column=0, sticky="w", pady=4)
    ttk.Entry(body, textvariable=laser, width=15).grid(row=4, column=1, sticky="w", padx=8)
    ttk.Label(body, text="다중 프레임").grid(row=5, column=0, sticky="w", pady=4)
    ttk.Combobox(body, textvariable=frame, values=["separate", "first", "mean", "sum"], state="readonly", width=15).grid(row=5, column=1, sticky="w", padx=8)
    ttk.Label(body, text="기본 separate: 프레임별 별도 저장").grid(row=5, column=2, sticky="w")

    log = tk.Text(body, height=9, state="disabled", wrap="word")
    log.grid(row=7, column=0, columnspan=3, sticky="nsew", pady=8)
    body.rowconfigure(7, weight=1)
    def emit(msg: str) -> None:
        log.configure(state="normal")
        log.insert("end", msg + "\n")
        log.see("end")
        log.configure(state="disabled")
        root.update_idletasks()

    def run() -> None:
        if not inp.get().strip():
            messagebox.showerror("입력 필요", "SIF 폴더를 선택해 주세요")
            return
        try:
            options = Options(
                laser_nm=(None if laser.get().strip().lower() in ("auto", "")
                          else float(laser.get())),
                sif_axis=axis.get(), frames=frame.get(),
                reference_dir=Path(refs.get()) if refs.get().strip() else None,
            )
            target = Path(out.get()) if out.get().strip() else None
            result = convert_tree(Path(inp.get()), target, options, progress=emit)
            summary = result["summary"]
            messagebox.showinfo("변환 결과", f"ASC 생성: {summary['asc_written']}개\n"
                                f"기존 파일 건너뜀: {summary['asc_existing']}개\n"
                                f"오류: {summary['errors']}개\n"
                                f"원본 비교 검토: {summary['reference_differences']}개\n\n"
                                f"출력: {result['output_root']}")
        except (ConversionError, ValueError, OSError) as exc:
            emit(f"ERROR: {exc}")
            messagebox.showerror("변환 실패", str(exc))

    ttk.Button(body, text="폴더 일괄 변환", command=run).grid(row=6, column=0, columnspan=3, pady=(12, 2))
    root.mainloop()
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Andor SIF -> SERS_analysis-compatible Raman shift/counts ASC. "
                    "Without arguments, opens a folder-selection GUI."
    )
    parser.add_argument("input", nargs="?", type=Path, help=".sif file or folder (recursive)")
    parser.add_argument("-o", "--output", type=Path, help="output folder (default: input_folder_ASC)")
    parser.add_argument("--laser-nm", type=float, default=None,
                        help="explicit laser wavelength override; default: use SIF RamanExWavelength (required if SIF lacks it)")
    parser.add_argument("--sif-axis", choices=["auto", "nm", "raman"], default="auto",
                        help="calibration unit stored in SIF; Raman means already cm-1")
    parser.add_argument("--frames", choices=["separate", "first", "mean", "sum"], default="separate")
    parser.add_argument("--vertical", choices=["error", "sum", "mean"], default="error",
                        help="handling of non-FVB 2D images (default: reject)")
    parser.add_argument("--reference-dir", type=Path,
                        help="original Solis ASC folder for per-file auto unit detection and QC")
    parser.add_argument("--no-recursive", action="store_true", help="do not scan subfolders")
    parser.add_argument("--dry-run", action="store_true", help="parse and report, but do not write")
    parser.add_argument("--no-date-header", action="store_true", help="do not write SIF acquisition time")
    parser.add_argument("--gui", action="store_true", help="open folder-selection GUI")
    args = parser.parse_args(argv)
    if args.gui or args.input is None:
        return launch_gui()
    options = Options(
        laser_nm=args.laser_nm,
        sif_axis=args.sif_axis,
        frames=args.frames,
        vertical=args.vertical,
        recursive=not args.no_recursive,
        dry_run=args.dry_run,
        include_date_header=not args.no_date_header,
        reference_dir=args.reference_dir,
    )
    try:
        result = convert_tree(args.input, args.output, options)
    except (ConversionError, ValueError, OSError) as exc:
        print(f"FATAL: {exc}", file=sys.stderr)
        return 2
    return 2 if result["summary"]["errors"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
