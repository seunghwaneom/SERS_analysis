"""Panel comparison fixtures."""

from __future__ import annotations

from dataclasses import replace
from html.parser import HTMLParser
import panel as pn
import pytest
from sers_core import multicohort_workflow as lifecycle
from sers_core.multicohort_store import ComparisonStore
from sers_core.multicohort_types import ItemStatus
from sers_panel.comparison_state import ComparisonState
from sers_panel.sections import comparison as comparison_module
from sers_panel.sections.comparison import ComparisonSection
from test_comparison_plotting import _overview_fixture
from test_multicohort_types import _projection, _reference_row, _request_fixture


@pytest.fixture
def state():
    state = ComparisonState()
    yield state
    state.close()


@pytest.fixture
def saved(tmp_path):
    request = _request_fixture()
    projection = _projection()
    request = replace(request, cohorts=(
        replace(request.cohorts[0], member_paths=projection.source_record_ids),
        request.cohorts[1],
    ), references=(
        replace(request.references[0], member_paths=("r3",)),
        request.references[1],
    ))
    store = ComparisonStore(tmp_path / "saved", request)
    store.write_cohort(projection)
    store.write_status(ItemStatus(
        request.cohorts[1].cohort_id, "cohort", "needs_analyst_decision", ("ambiguous",),
    ), draft={"saved_decision": None})
    store.write_references(request.references[0].reference_id, (_reference_row(record_id="r3"),))
    store.write_references(request.references[1].reference_id, ())
    return store.root


def _figures(column):
    return [pane for pane in column.select(pn.pane.HTML)
            if 'data-comparison-figure="1"' in str(pane.object)]


class _WindowAttributes(HTMLParser):
    def __init__(self, html):
        super().__init__()
        self.items = {}
        self.policy = None
        self.feed(html)

    def handle_starttag(self, tag, attrs):
        values = dict(attrs)
        if "data-window-policy" in values:
            self.policy = values["data-window-policy"]
        if "data-window-item-id" in values:
            self.items[values["data-window-item-id"]] = values


class _TableText(HTMLParser):
    """Text a reader sees inside tables, and the title attributes kept for tracing."""

    def __init__(self, html):
        super().__init__()
        self.depth, self.text, self.titles = 0, [], []
        self.feed(html)

    def handle_starttag(self, tag, attrs):
        self.depth += tag == "table"
        title = dict(attrs).get("title")
        if title is not None:
            self.titles.append(title)

    def handle_endtag(self, tag):
        self.depth -= tag == "table"

    def handle_data(self, data):
        if self.depth:
            self.text.append(data)

    @property
    def visible(self):
        return " ".join(self.text)


class _Attributes(HTMLParser):
    """Start-tag attributes of every element carrying ``key``, in document order."""

    def __init__(self, html, key):
        super().__init__()
        self.key, self.found = key, []
        self.feed(html)

    def handle_starttag(self, tag, attrs):
        values = dict(attrs)
        if self.key in values:
            self.found.append(values)


def _caption(column):
    """The scope caption shown with a rendered figure."""
    panes = [pane for pane in column.select(pn.pane.HTML) if "data-figure-scope" in str(pane.object)]
    assert len(panes) == 1
    return _Attributes(panes[0].object, "data-figure-scope").found[0]


def _overview_section(state, count=3):
    """A section over synthetic stored fits only: no runner, no refit, no disk."""
    comparison, results = _overview_fixture(count)
    state.request, state.stored = comparison.request, comparison
    return ComparisonSection(state), comparison, results


def _overview_pane(section, marker):
    """The one overview pane carrying ``marker``."""
    panes = [pane for pane in section.overview.select()
        if isinstance(pane, (pn.pane.HTML, comparison_module.ResponsiveOverview))
             and marker in str(pane.object)]
    assert len(panes) == 1, marker
    return panes[0].object


def _overview_caption(section):
    return _Attributes(_overview_pane(section, "data-overview-caption"), "data-overview-caption").found[0]


def _overview_spy(monkeypatch):
    """Record every overview draw while still drawing it for real; forbid any worker."""
    calls = []
    real = comparison_module.build_dataset_comparison_panel

    def spy(comparison, folder_results, panel, **kwargs):
        assert kwargs["caption"] == "brief" and kwargs["tick_pt"] == 10.8
        # One completed redraw consists of the three currently displayed panels.
        if panel == "spectrum":
            calls.append((comparison, dict(folder_results),
                          {k: v for k, v in kwargs.items()
                           if k not in ("width_in", "height_in", "caption", "tick_pt")}))
        return real(comparison, folder_results, panel, **kwargs)

    monkeypatch.setattr(comparison_module, "build_dataset_comparison_panel", spy)
    monkeypatch.setattr(lifecycle, "run_comparison",
                        lambda *args, **kwargs: pytest.fail("display choices must never start a worker"))
    return calls


@pytest.fixture
def markup_renderer(monkeypatch):
    """Cheap images for markup/cache tests only; scientific tests above draw real panels."""
    from matplotlib.figure import Figure

    calls = []

    def draw(_stored, _results, panel, **options):
        calls.append((panel, options))
        return Figure(figsize=(options["width_in"], 0.1)), []

    monkeypatch.setattr(comparison_module, "build_dataset_comparison_panel", draw)
    return calls
