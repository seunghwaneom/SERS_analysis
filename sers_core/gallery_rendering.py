from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, replace
from io import BytesIO
from threading import Condition, Thread
from time import perf_counter

from matplotlib.backends.backend_agg import FigureCanvasAgg

from . import plotting
from .types import AnalysisResult, GalleryManifestEntry, MANDATORY_GALLERY_FIGURE_NAMES

MATPLOTLIB_LOCK = plotting.MATPLOTLIB_LOCK
GALLERY_CATEGORIES = (("quality", "Fit quality"), ("voltage", "Voltage changes"),
                      ("evidence", "Model & preprocessing"),
                      ("publication", "Publication figures"))
INTERACTIVE_ONLY_FIGURE_NAMES = (
    "spot-mean-slope", "residual-atlas", "spot-mean-voltage-fit", "protocol-observables", "shape-summary",
    "spot-mean-selection", "peak-vs-potential", "peak-vs-potential-exclude-outlier",
    "voltage-set-mean",
    "component-trajectories",
    "named-peak-relative-shift",
    "reference-fit-residual",
)
_CATEGORY_CHOICES = {
    "quality": (("representative-fit-residual", "Observed, fit & residual"),
                ("residual-atlas", "Residual map")),
    "voltage": (("spot-mean-voltage-fit", "Fits by potential · SPOT mean"),
                ("spot-mean-selection", "Checked SPOTs vs all SPOTs · mean"),
                ("global-fit-voltage-set", "Voltage overview"),
                ("voltage-set-mean", "Fits by potential · overall mean"),
                ("component-trajectories", "Component trajectories · mean and SD"),
                ("named-peak-relative-shift", "Named peaks · shift vs applied 0 V"),
                ("peak-vs-potential", "Peak centre vs potential"),
                ("peak-vs-potential-exclude-outlier", "Peak centre vs potential · outlier SPOT excluded"),
                ("spot-slope-small-multiples", "Spot center trends"),
                ("aggregate-slope-forest", "Combined slopes"),
                ("spot-mean-slope", "Mean spot slope"),
                ("protocol-observables", "C(V) and A(V) observables")),
    "evidence": (("global-model-evidence", "Model comparison"),
                 ("voltage-matrix-qc", "Voltage & preprocessing quality"),
                 ("shape-summary", "Shape summary")),
}


@dataclass(frozen=True, slots=True)
class GallerySelection:
    region_id: str
    category: str = "quality"
    figure_name: str | None = None
    spot_id: str | None = None
    voltage: float | None = None
    representative: str = "default"
    highlight_low_r2_spots: bool = False
    # Checked SPOTs for "spot-mean-selection" (sorted tuple); None means every SPOT.
    spot_ids: tuple[str, ...] | None = None
    # Shared colour domain in V for spectra compared across figures; part of the render cache key.
    voltage_domain: tuple[float, float] | None = None


@dataclass(frozen=True, slots=True)
class RenderedGalleryImage:
    generation: int
    selection: GallerySelection
    state: str
    png_bytes: bytes = b""
    error: str | None = None
    render_seconds: float = 0.0
    caption: str = ""


class AnalysisGalleryRegistry:
    def __init__(self, result: AnalysisResult, *, publication_context=None, shared_y_scales=None):
        self.result = result
        self._shared_y_scales = shared_y_scales
        self._publication_context = publication_context
        self._publication_unavailable_reason: str | None = None
        self._captions: dict[GallerySelection, str] = {}
        self._regions = {region.region.region_id: region
                         for region in plotting._gallery_region_results(result)}
        self.region_ids = tuple(self._regions) or ("gallery",)
        self.region_labels = {
            key: f"Region {index + 1} · {region.region.bounds_cm1[0]:g}–{region.region.bounds_cm1[1]:g} cm⁻¹"
            for index, (key, region) in enumerate(self._regions.items())
        } or {"gallery": "Gallery"}
        # Preserve the real-region inventory for existing consumers; joint views
        # are selector entries, not fabricated RegionAnalysisResult instances.
        self._joint_names = plotting._available_joint_figure_names(result)
        self.selectable_region_ids = self.region_ids + (("all-regions",) if self._joint_names else ())
        if self._joint_names:
            self.region_labels["all-regions"] = "All regions"
        self._representative_rows = {key: plotting._display_representative_rows(region)
                                     for key, region in self._regions.items()}
        from .reference_records import is_reference_fit

        self._reference_fits = {
            key: tuple(sorted((fit for fit in region.fits if is_reference_fit(fit)
                               and fit.success and plotting._fit_curve_xy(fit) is not None),
                              key=lambda fit: (plotting._fit_spot_identity(fit), fit.filepath)))
            for key, region in self._regions.items()
        }
        self._voltage_groups = plotting.group_voltage_fits(result, global_only=True)
        self.ordered_manifest = tuple(
            GalleryManifestEntry(region_id, figure_name,
                                 figure_name in MANDATORY_GALLERY_FIGURE_NAMES, False)
            for region_id in self.selectable_region_ids
            for category in _CATEGORY_CHOICES
            for figure_name, _label in self.choices(category, region_id)
            if figure_name not in INTERACTIVE_ONLY_FIGURE_NAMES
        )

    def choices(self, category: str, region_id: str) -> tuple[tuple[str, str], ...]:
        if region_id not in self.selectable_region_ids:
            raise ValueError("Unknown analysis region.")
        if region_id == "all-regions":
            return tuple(choice for choice in {
                "quality": (("joint-component-overlay", "Joint component overlay"),),
                "voltage": (("joint-center-voltage", "Joint absolute centers"),),
            }.get(category, ()) if choice[0] in self._joint_names)
        if category == "publication":
            from .stark_inference_figures import stark_inference_panel_choices

            primary = (("P0", "P0 · Full-range preprocessing"),
                       ("M1", "M1 · Spectra and selected region"),
                       ("M2", "M2 · Fits and residuals"),
                       ("M2-shape", "M2 · Shape across voltage"))
            # Inference provenance is an optional gallery lane. A rejected
            # binding must not prevent the retained fit/residual views (or the
            # primary publication fit panels) from being selected.
            if self._publication_unavailable_reason is not None:
                return primary
            try:
                inference = stark_inference_panel_choices(
                    self.publication_context, region_id=region_id)
            except ValueError as error:
                self._publication_unavailable_reason = str(error)
                return primary
            selected = [item for item in inference if item["panel_id"] in {"M3", "M4"}]
            labels = [item["label"] for item in selected]
            return primary + tuple(
                (item["asset_key"], item["label"] if labels.count(item["label"]) == 1
                 else f"{item['label']} · {index + 1}")
                for index, item in enumerate(selected)
            )
        choices = _CATEGORY_CHOICES[category]
        region = self._regions.get(region_id)
        if region is None:
            return choices
        if category == "quality" and self._reference_fits[region_id]:
            if not self._representative_rows[region_id]:
                choices = tuple(choice for choice in choices if choice[0] != "representative-fit-residual")
            choices = (("reference-fit-residual", "Individual reference: observed, fit & residual"),) + choices
        if category == "voltage" and not any(
                fit.is_voltage_applied for fit in region.fits):
            choices = tuple(choice for choice in choices if choice[0] == "protocol-observables")
        return choices

    @property
    def publication_unavailable_reason(self) -> str | None:
        """Validation failure for inference choices; never evidence approval."""
        return self._publication_unavailable_reason

    @property
    def publication_context(self):
        if self._publication_unavailable_reason is not None:
            raise ValueError(self._publication_unavailable_reason)
        if self._publication_context is None:
            from .stark_publication_run import build_stark_publication_context

            self._publication_context = build_stark_publication_context(self.result)
        return self._publication_context

    def diagnostics_not_run(self, region_id: str, asset_key: str) -> bool:
        """True for an M4 choice whose measured diagnostics were never computed."""
        if not asset_key.startswith("M4:"):
            return False
        from .stark_inference_figures import stark_inference_panel_choices

        return any(item["asset_key"] == asset_key and not item["group"]
                   for item in stark_inference_panel_choices(self.publication_context, region_id=region_id))

    def caption(self, selection: GallerySelection) -> str:
        return self._captions.get(selection, "")

    def spots(self, region_id: str) -> tuple[str, ...]:
        if region_id == "all-regions":
            return tuple(sorted({plotting._fit_spot_identity(fit)
                                 for fits in plotting._joint_eligible_fits(self.result).values()
                                 for fit in fits}))
        return tuple(sorted({plotting._fit_spot_identity(row[-1])
                             for row in self._representative_rows.get(region_id, ())}
                            | {plotting._fit_spot_identity(fit)
                               for fit in self._reference_fits.get(region_id, ())}))

    def voltages(self, region_id: str, spot_id: str | None = None) -> tuple[float, ...]:
        if region_id == "all-regions":
            eligible = tuple(tuple(fit for fit in fits
                                   if spot_id is None or plotting._fit_spot_identity(fit) == spot_id)
                             for fits in plotting._joint_eligible_fits(self.result).values())
            common = set.intersection(*({fit.filepath for fit in fits} for fits in eligible)) if eligible else set()
            return tuple(sorted({fit.voltage for fits in eligible for fit in fits if fit.filepath in common}))
        return tuple(sorted({row[2] for row in self._representative_rows.get(region_id, ())
                             if spot_id is None or plotting._fit_spot_identity(row[-1]) == spot_id}))

    def build(self, selection: GallerySelection):
        with MATPLOTLIB_LOCK, plotting.headless_figures():
            figure = self._build_selection(selection)
            if self._shared_y_scales is not None:
                try:
                    self._shared_y_scales.apply(self, selection, figure)
                except BaseException:
                    figure.clear()
                    raise
            if selection.category == "voltage":
                from .center_permissions import region_center_permissions
                from .center_permission_plotting import annotate_center_permissions

                regions = (
                    tuple(self._regions.values()) if selection.region_id == "all-regions"
                    else tuple(region for region_id, region in self._regions.items()
                               if region_id == selection.region_id)
                )
                permissions = tuple(
                    item for region in regions for item in region_center_permissions(region)
                )
                annotate_center_permissions(figure, permissions)
            return figure

    def _build_selection(self, selection: GallerySelection):
        choices = dict(self.choices(selection.category, selection.region_id))
        if not choices:
            return plotting._build_empty_gallery_status_figure(selection.category)
        name = selection.figure_name or next(iter(choices))
        if name not in choices:
            raise ValueError("Figure does not belong to the selected category.")
        if selection.category == "publication":
            if name in {"P0", "M1", "M2", "M2-shape"}:
                from .stark_fit_figures import build_stark_fit_figures

                assets = build_stark_fit_figures(
                    self.result, region_id=selection.region_id, include_atlas=False,
                    panel_ids=(name,))
            else:
                from .stark_inference_figures import build_stark_inference_figures

                assets = build_stark_inference_figures(
                    self.publication_context, region_id=selection.region_id,
                    include_supplement=False, asset_keys=(name,))
            if len(assets) != 1:
                for asset in assets:
                    asset.figure.clear()
                raise ValueError("The selected publication figure is unavailable or ambiguous.")
            self._captions[selection] = assets[0].caption
            return assets[0].figure
        if name == "joint-component-overlay":
            return plotting.build_joint_component_overlay_figure(
                self.result, spot_id=selection.spot_id, voltage=selection.voltage)
        if name == "joint-center-voltage":
            return plotting.build_joint_center_voltage_figure(self.result, spot_id=selection.spot_id)
        region = self._regions.get(selection.region_id)
        if region is None:
            return plotting._build_empty_gallery_status_figure(name)
        if region.recommendation.status in {"fit_failed", "no_eligible_model"}:
            return plotting._build_fit_status_figure(region.recommendation.status)
        if name == "reference-fit-residual":
            fits = tuple(fit for fit in self._reference_fits[selection.region_id]
                         if selection.spot_id is None or plotting._fit_spot_identity(fit) == selection.spot_id)
            if selection.representative == "worst_residual" and fits:
                fit = max(fits, key=lambda item: item.rmse if item.rmse is not None else float("-inf"))
            else:
                fit = next(iter(fits), None)
            return plotting.build_representative_fit_residual_figure(
                region, fit, intensity_units=plotting._result_intensity_units(self.result))
        if name == "representative-fit-residual":
            fit = plotting._select_representative_rows(
                self._representative_rows[selection.region_id], spot_id=selection.spot_id,
                voltage=selection.voltage, mode=selection.representative,
            )
            return plotting.build_representative_fit_residual_figure(
                region, fit, intensity_units=plotting._result_intensity_units(self.result))
        if name == "protocol-observables":
            return plotting.build_protocol_observables_figure(self.result, selection.region_id)
        if name == "shape-summary":
            return plotting.build_shape_summary_figure(self.result, selection.region_id)
        if name == "residual-atlas":
            return plotting.build_residual_atlas_figure(self.result, selection.region_id)
        if name == "spot-mean-voltage-fit":
            return plotting.build_spot_mean_voltage_fit_figure(
                self.result, selection.region_id, voltage_domain=selection.voltage_domain)
        if name == "spot-mean-selection":
            return plotting.build_spot_mean_selection_figure(
                self.result, selection.region_id, selection.spot_ids, voltage_domain=selection.voltage_domain)
        if name == "voltage-set-mean":
            from .voltage_mean_plotting import build_voltage_mean_summary

            return build_voltage_mean_summary(
                self.result, selection.region_id, voltage_domain=selection.voltage_domain)
        if name == "component-trajectories":
            from .component_trajectory_plotting import build_component_trajectories

            return build_component_trajectories(self.result, selection.region_id)
        if name == "global-fit-voltage-set" and selection.spot_id is None and sum(
                key[0] == selection.region_id for key in self._voltage_groups) > 1:
            from .voltage_mean_plotting import build_voltage_mean_summary

            return build_voltage_mean_summary(
                self.result, selection.region_id, voltage_domain=selection.voltage_domain)
        if name == "global-fit-voltage-set":
            groups = {key: tuple(fit for fit in fits if selection.spot_id is None
                                or plotting._fit_spot_identity(fit) == selection.spot_id)
                      for key, fits in self._voltage_groups.items() if key[0] == selection.region_id}
            figures = plotting.build_staged_voltage_set_summary_figures(
                self.result, region_ids=(selection.region_id,), global_only=True,
                max_figures=1, _grouped_fits=groups, voltage_domain=selection.voltage_domain,
            )
            if figures:
                return next(iter(figures.values()))
            figure, axis = plotting._subplots(figsize=(8.0, 4.5))
            axis.set_axis_off()
            axis.text(0.5, 0.5, "선택한 기록에 유한한 피팅 결과가 없습니다.",
                      ha="center", va="center", transform=axis.transAxes)
            return figure
        if name == "peak-vs-potential-exclude-outlier":
            return plotting.build_peak_vs_potential_exclude_outlier_figure(region)
        if name == "peak-vs-potential":
            return plotting.build_peak_vs_potential_figure(region, result=self.result)
        if name == "named-peak-relative-shift":
            from .named_peak_shift_plotting import build_named_peak_relative_shift_figure

            return build_named_peak_relative_shift_figure(region, result=self.result)
        if name == "spot-mean-slope":
            return plotting.build_spot_mean_slope_figure(
                region, highlight_low_r2_spots=selection.highlight_low_r2_spots)
        if name == "spot-slope-small-multiples" and selection.spot_id is not None:
            region = replace(region, spot_slopes=tuple(
                slope for slope in region.spot_slopes if slope.spot_id == selection.spot_id))
        builders = {
            "voltage-matrix-qc": plotting.build_voltage_matrix_qc_figure,
            "global-model-evidence": plotting.build_global_model_evidence_figure,
            "spot-slope-small-multiples": plotting.build_spot_slope_small_multiples_figure,
            "aggregate-slope-forest": plotting.build_aggregate_slope_forest_figure,
        }
        return builders[name](region)


class GalleryRenderWorker:
    def __init__(self, registry: AnalysisGalleryRegistry, *, max_cache_bytes: int = 32 * 1024 * 1024):
        self.registry = registry
        self._max_cache_bytes = max(0, int(max_cache_bytes))
        self._condition = Condition()
        self._generation = 0
        self._pending = None
        self._completed: list[RenderedGalleryImage] = []
        self._cache: OrderedDict[GallerySelection, tuple[bytes, str]] = OrderedDict()
        self._cache_bytes = 0
        self._closed = False
        self._state = "idle"
        self._active_figures = 0
        self._thread = Thread(target=self._run, name="SERS-gallery-Agg", daemon=True)
        self._thread.start()

    @property
    def state(self) -> str:
        with self._condition:
            return self._state

    @property
    def alive(self) -> bool:
        return self._thread.is_alive()

    @property
    def active_figures(self) -> int:
        with self._condition:
            return self._active_figures

    @property
    def cache_bytes(self) -> int:
        with self._condition:
            return self._cache_bytes

    def request(self, selection: GallerySelection) -> int:
        with self._condition:
            if self._closed:
                raise RuntimeError("Gallery renderer is closed.")
            self._generation += 1
            generation = self._generation
            self._completed.clear()
            self._pending = None
            if selection in self._cache:
                png, caption = self._cache[selection]
                self._cache.move_to_end(selection)
                self._completed.append(RenderedGalleryImage(generation, selection, "ready", png,
                                                            caption=caption))
                self._state = "ready"
            else:
                self._pending = (generation, selection)
                self._state = "pending"
                self._condition.notify()
            return generation

    def poll(self) -> tuple[RenderedGalleryImage, ...]:
        with self._condition:
            results = tuple(item for item in self._completed if item.generation == self._generation)
            self._completed.clear()
            return results

    def invalidate(self) -> None:
        with self._condition:
            self._generation += 1
            self._pending = None
            self._completed.clear()
            self._state = "idle"

    def close(self, *, wait: bool = False) -> None:
        with self._condition:
            self._closed = True
            self._generation += 1
            self._pending = None
            self._completed.clear()
            self._cache.clear()
            self._cache_bytes = 0
            self._state = "closed"
            self._condition.notify()
        if wait:
            self._thread.join(timeout=5.0)

    def _is_current(self, generation: int) -> bool:
        with self._condition:
            return not self._closed and generation == self._generation

    def _run(self) -> None:
        while True:
            with self._condition:
                self._condition.wait_for(lambda: self._closed or self._pending is not None)
                if self._closed:
                    return
                generation, selection = self._pending
                self._pending = None
            figure = None
            started = perf_counter()
            try:
                with MATPLOTLIB_LOCK, plotting.headless_figures():
                    if not self._is_current(generation):
                        continue
                    started = perf_counter()
                    try:
                        with self._condition:
                            self._active_figures = 1
                        figure = self.registry.build(selection)
                        if not self._is_current(generation):
                            continue
                        stream = BytesIO()
                        FigureCanvasAgg(figure).print_png(stream)
                        png = stream.getvalue()
                    finally:
                        if figure is not None:
                            figure.clear()
                            figure = None
                        with self._condition:
                            self._active_figures = 0
                caption_reader = getattr(self.registry, "caption", None)
                caption = caption_reader(selection) if caption_reader is not None else ""
                completed = RenderedGalleryImage(generation, selection, "ready", png,
                                                render_seconds=perf_counter() - started,
                                                caption=caption)
            except Exception as exc:
                completed = RenderedGalleryImage(generation, selection, "error", error=str(exc),
                                                render_seconds=perf_counter() - started)
            with self._condition:
                if self._closed or generation != self._generation:
                    continue
                if completed.state == "ready" and len(completed.png_bytes) <= self._max_cache_bytes:
                    self._cache_bytes -= len(self._cache.pop(selection, (b"", ""))[0])
                    self._cache[selection] = (completed.png_bytes, completed.caption)
                    self._cache_bytes += len(completed.png_bytes)
                    while self._cache_bytes > self._max_cache_bytes:
                        _old_selection, (old_png, _old_caption) = self._cache.popitem(last=False)
                        self._cache_bytes -= len(old_png)
                self._state = completed.state
                self._completed.append(completed)
