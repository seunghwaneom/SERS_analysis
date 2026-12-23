"""Move comparison views between single-dataset tabs and multi-dataset steps."""
from __future__ import annotations

from collections.abc import Callable
from typing import Any

import panel as pn

from .console_header import ComparisonHeader
from .console_navigation import StepNavigator
from .console_shell import ConsoleShell


def bind_comparison_views(
    navigator: StepNavigator, shell: ConsoleShell, saved_fits: Any,
    review_tabs: pn.Tabs, current_review: pn.Column, review_context: Callable[[], None],
    advanced: dict[str, Any], css: list[str],
) -> pn.Column:
    """Wire the retained intake, keeping one parent for each widget."""
    session = navigator.state
    steps = navigator.steps
    comparison_intake = navigator.comparison_intake
    comparison = navigator.comparison

    def open_saved_comparison() -> None:
        comparison_intake.mode.value = "multiple"
        review_tabs.active = 1
        navigator.show("potential")

    saved_fits.open_comparison = open_saved_comparison
    comparison_host = pn.Column(sizing_mode="stretch_width", visible=False, stylesheets=css)

    def place_comparison(_event: Any = None) -> None:
        # Replay is independent of the current-cohort prerequisite. Keep every
        # gated step hidden, and move the one tab widget into the locked-step
        # notice area rather than duplicating it or opening a workflow gate.
        locked_review = (not comparison_intake.multiple and navigator.current == "review"
                         and not navigator.is_open("review"))
        if locked_review:
            steps["review"].objects = [item for item in steps["review"] if item is not review_tabs]
            comparison_host.objects = [review_tabs]
        else:
            comparison_host.clear()
            if review_tabs not in steps["review"].objects:
                steps["review"].append(review_tabs)
        current_review.visible = not locked_review
        comparison_host.visible = locked_review

    navigator.selector.param.watch(place_comparison, "value")
    session.subscribe(place_comparison)
    place_comparison()

    header = ComparisonHeader(shell, comparison_intake, comparison)
    # Folder loads publish on the intake's own loader, so the header shows them
    # as busy and cancellable as they start and finish.
    comparison_intake.loader.subscribe(shell.render)
    potential_summary = steps["potential"].objects[0]
    run_layout, results_layout = comparison.run_layout(), comparison.results_layout()
    placed = {"multiple": False}

    def place_comparison_parts(multiple: bool) -> None:
        # One parent per widget. Multi-dataset mode moves the saved-comparison
        # loader to step 1, the run controls to step 4 and the results to
        # step 5; single-dataset mode keeps them together in the compare tab.
        if multiple == placed["multiple"]:
            return
        placed["multiple"] = multiple
        source, combined = steps["source"], comparison.layout()
        loaders = [comparison.load_path, comparison.load_button]
        if multiple:
            combined.clear()
            anchor = source.objects.index(comparison_intake.layout()) + 1
            source.objects = [*source.objects[:anchor], *loaders, *source.objects[anchor:]]
            steps["review"].append(run_layout)
            steps["potential"].insert(0, results_layout)
        else:
            source.objects = [item for item in source.objects if item not in loaders]
            steps["review"].remove(run_layout)
            steps["potential"].remove(results_layout)
            combined.objects = [*loaders, run_layout, results_layout]

    def comparison_context() -> None:
        with pn.io.hold():
            multiple = comparison_intake.multiple
            shell.delegate = header if multiple else None
            shell.reset_button.visible = not multiple
            shell.render()
            steps["source"].objects[1].visible = not multiple
            comparison_intake.layout().visible = multiple
            steps["background"].objects[0].visible = not multiple
            comparison_intake.background.visible = multiple
            for item in steps["discovery"].objects[:2]:
                item.visible = not multiple
            comparison_intake.discovery.visible = multiple
            advanced["source"].visible = not multiple
            advanced["background"].visible = not multiple
            advanced["potential"].visible = not multiple
            potential_summary.visible = not multiple
            review_tabs.visible = not multiple
            leaving = placed["multiple"] and not multiple
            place_comparison_parts(multiple)
            if multiple:
                review_tabs.active = 1
            elif leaving:
                # Back in single-dataset mode, step 4 opens on this cohort's review.
                review_tabs.active = 0
            review_context()
            comparison.render()
            navigator.render()
            place_comparison()

    comparison_intake.subscribe(comparison_context)
    comparison_context()
    return comparison_host
