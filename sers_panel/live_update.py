"""Per-window presentation updates, without replacing scientific workflows.

Only the explicitly listed view modules are loaded from disk. Each update owns
its module namespace, including lazy imports: neither running workers nor other
browser windows see a partially reloaded Python module. A failed build leaves
the existing view and its subscriptions in place.
"""
from __future__ import annotations

import builtins
import importlib
import importlib.util
import sys
from datetime import datetime
from html import escape
from pathlib import Path
from types import ModuleType
from typing import Any, cast
from uuid import uuid4

import panel as pn

from sers_core.plotting import MATPLOTLIB_LOCK
from sers_core.ui_text import tr

from .presentation_controls import _controls, _restore_controls
from .state import SessionState

# Controllers, numerical policy, evidence contracts and exporters stay loaded.
# Intake owns confirmed membership and cohort reviews, so it stays intact too.
# Keep deployed CN module paths and their compatibility aliases: retained
# servers compile their original allowlist before they can build a new view.
VIEW_MODULES = frozenset(
    f"sers_panel.{name}" for name in (
        "app", "theme", "widgets", "display", "permission_display", "refit_audit", "plot_cache",
        "console_advanced", "console_comparison", "console_header", "console_joint",
        "console_navigation", "console_progress", "console_rail", "console_shell", "console_status",
        "sections.comparison_details", "sections.comparison_overview",
        "sections.comparison_overview_markup", "sections.comparison_response",
        "sections.comparison_response_notes", "sections.comparison_response_table",
        "sections.comparison_responsive", "sections.comparison_run", "sections.comparison_selection",
        "sections.comparison_tables", "sections.comparison_widgets", "sections.potential_actions",
        "sections.potential_audit", "sections.potential_bootstrap", "sections.potential_controls",
        "sections.potential_figure_options", "sections.potential_figure_scope",
        "sections.potential_figure_submission", "sections.potential_gates",
        "sections.potential_input_widgets", "sections.potential_joint", "sections.potential_labels",
        "sections.potential_layout", "sections.potential_output_widgets",
        "sections.potential_result", "sections.potential_result_figures",
        "sections.potential_review", "sections.potential_roles", "sections.potential_save",
        "sections.potential_settings", "sections.potential_summary",
        "sections.potential_summary_plots",
        "convergence_view", "cn_local_view", "cn_local_plot_view",
        "potential_views", "random_refit", "adaptive_peak_search_view",
        "sections.source", "sections.candidates",
        "sections.models", "sections.results", "sections.summary",
        "sections.potential", "sections.comparison", "sections.folder_gallery", "sections.saved_fits",
    )
) | frozenset(
    f"sers_core.{name}" for name in (
        "plotting", "visuals", "display_formatting", "preview_views",
        "chart_theme", "staged_views",
        "gallery_rendering", "gallery_scales", "center_permission_plotting",
        "comparison_plotting", "comparison_response_plotting", "cn_local_wavenumber",
        "cn_local_correction", "cn_local_correction_plotting",
        "component_trajectory_plotting", "named_peak_shift_plotting",
        "voltage_mean_plotting", "potential_response_plotting",
    )
)


class PresentationCode:
    """Load fresh source without changing canonical imports in sys.modules."""

    def __init__(self, root: Path | None = None) -> None:
        self.root = root or Path(__file__).resolve().parent.parent
        self.prefix = f"_sers_view_{uuid4().hex}"
        self.modules: dict[str, ModuleType] = {}
        self.sources = {
            name: compile((self.root / (name.replace(".", "/") + ".py")).read_bytes(),
                          str(self.root / (name.replace(".", "/") + ".py")), "exec")
            for name in VIEW_MODULES
        }

    def load(self, name: str) -> ModuleType:
        if name in self.modules:
            return self.modules[name]
        if name not in VIEW_MODULES:
            original = importlib.import_module(name)
            if not any(item.startswith(name + ".") for item in VIEW_MODULES):
                return original
            # Package proxies keep original exports, except versioned children.
            module = ModuleType(name)
            module.__dict__.update(original.__dict__)
            self.modules[name] = module
            return module
        alias = f"{self.prefix}.{name}"
        module = ModuleType(alias)
        module.__package__ = name.rpartition(".")[0]
        module.__file__ = str(self.root / (name.replace(".", "/") + ".py"))
        setattr(module, "__builtins__", dict(vars(builtins), __import__=self._import))
        self.modules[name] = module
        sys.modules[alias] = module  # dataclasses/Param resolve their defining module
        parent, _, child = name.rpartition(".")
        setattr(self.load(parent), child, module)
        exec(self.sources[name], module.__dict__)
        if name == "sers_core.plotting":
            # Every generation and the engine must serialize on the SAME lock.
            setattr(module, "MATPLOTLIB_LOCK", MATPLOTLIB_LOCK)
        return module

    def _import(self, name, globals=None, locals=None, fromlist=(), level=0):
        absolute = (importlib.util.resolve_name("." * level + name, cast(dict[str, str], globals)["__package__"])
                    if level else name)
        if absolute in VIEW_MODULES or any(item.startswith(absolute + ".") for item in VIEW_MODULES):
            module = self.load(absolute)
            for child in fromlist or ():
                full = f"{absolute}.{child}"
                if full in VIEW_MODULES:
                    setattr(module, child, self.load(full))
            return module if fromlist else self.load(absolute.split(".")[0])
        return builtins.__import__(absolute, globals, locals, fromlist, 0)

    def close(self) -> None:
        for name in self.modules:
            sys.modules.pop(f"{self.prefix}.{name}", None)


class ViewBindings:
    """Own only callbacks/panes added by one build, preserving intake listeners."""

    def __init__(self, session: SessionState, intake: Any) -> None:
        self.lists = [session._subscribers, session._discard_notices,
                      intake._subscribers, intake.loader._subscribers,
                      intake.comparison._subscribers]
        self.before = [{id(item) for item in items} for items in self.lists]
        self.added: list[list[Any]] = []

    def capture(self) -> None:
        self.added = [[item for item in items if id(item) not in before]
                      for items, before in zip(self.lists, self.before)]

    def detach(self) -> None:
        for items, added in zip(self.lists, self.added):
            identities = {id(item) for item in added}
            items[:] = [item for item in items if id(item) not in identities]


class LiveUpdate:
    """One retained outer layout, one current presentation generation."""

    def __init__(self, view: Any) -> None:
        self.host = self.view = view
        self.code: PresentationCode | None = None
        self.updating = False
        self._bind()
        document = pn.state.curdoc
        if document is not None and document.session_context is not None:
            pn.state.on_session_destroyed(lambda _context: self.close())

    @property
    def busy(self) -> bool:
        intake = self.view.comparison_intake
        return bool(self.view.session.busy or intake.intake_busy or intake.comparison.busy
                    or any(review.state.busy for review in intake.reviews.values()))

    def _bind(self) -> None:
        self.view.shell.update_button.on_click(self.apply)
        callback = self.render
        self.view.session.subscribe(callback)
        self.view.comparison_intake.subscribe(callback)
        self.view.comparison_intake.loader.subscribe(callback)
        for index in (0, 2, 3):
            self.view.view_bindings.added[index].append(callback)
        self.render()

    def render(self) -> None:
        button = self.view.shell.update_button
        button.disabled = self.updating or self.busy
        button.description = tr(
            "Wait for the current operation to finish." if self.busy else
            "Apply screen and plot patches while keeping this analysis.",
            "진행 중인 작업이 끝난 뒤 업데이트하세요." if self.busy else
            "현재 분석 결과를 유지하며 화면·그래프 패치를 적용합니다.",
        )

    def _notice(self, message: str, *, error: bool = False) -> None:
        pane = self.view.shell.update_notice
        pane.visible = True
        pane.object = ('<div class="sers-error" role="alert">' if error else
                       '<p class="sers-muted-note">') + escape(message) + ("</div>" if error else "</p>")

    def apply(self, _event: Any = None) -> bool:
        if self.updating or self.busy:
            self._notice(tr("Wait for the current operation to finish.",
                            "진행 중인 작업이 끝난 뒤 업데이트하세요."))
            return False
        self.updating = True
        self.render()
        code, fresh = None, None
        old_css = list(pn.config.raw_css)
        try:
            code = PresentationCode()
            with MATPLOTLIB_LOCK:
                fresh = code.load("sers_panel.app").build_app(
                    self.view.session, comparison_intake=self.view.comparison_intake,
                    live_update=False,
                )
                _restore_controls(self.view, fresh)
                for section in fresh.sections.values():
                    section.render()
                fresh.comparison.render()
                _restore_controls(self.view, fresh)
                # Render again for dependent graph choices populated above,
                # then resync gallery options and force preview re-render.
                for section in fresh.sections.values():
                    section.render()
                    if hasattr(section, "_sync_gallery_options"):
                        section._sync_gallery_options()
                _restore_controls(self.view, fresh)
                for section in fresh.sections.values():
                    if hasattr(section, "_preview_key"):
                        section._preview_key = None
                    if hasattr(section, "render_preview"):
                        section.render_preview()
                fresh.comparison.render()
                self.host.objects = list(fresh.objects)
        except Exception as error:
            if fresh is not None:
                fresh.view_bindings.detach()
            if code is not None:
                code.close()
            pn.config.raw_css = old_css
            self._notice(tr(
                f"Update failed; the existing analysis and screen are retained. {type(error).__name__}: {error}",
                f"업데이트 실패 · 기존 분석과 화면을 유지합니다. {type(error).__name__}: {error}",
            ), error=True)
            return False
        else:
            self.view.view_bindings.detach()
            if self.code is not None:
                self.code.close()
            self.view, self.code = fresh, code
            # Keep the app's documented inspection handles on the served root.
            for name in ("shell", "session", "sections", "steps", "progress", "review_progress",
                         "save_lanes", "navigator", "advanced_rows", "advanced", "comparison",
                         "comparison_intake", "review_tabs", "comparison_host", "view_bindings"):
                setattr(self.host, name, getattr(fresh, name))
            # The old confirmation pane is gone: never carry invisible consent
            # for discarding unsaved results into the replacement screen.
            self.view.session.clear_discard()
            self._bind()
            self._notice(tr(
                f"Updated at {datetime.now():%H:%M:%S} · analysis results retained · screen and plots refreshed.",
                f"{datetime.now():%H:%M:%S} 업데이트 완료 · 분석 결과 유지 · 화면·그래프 새로고침.",
            ))
            return True
        finally:
            self.updating = False
            self.render()

    def close(self) -> None:
        self.view.view_bindings.detach()
        if self.code is not None:
            self.code.close()
