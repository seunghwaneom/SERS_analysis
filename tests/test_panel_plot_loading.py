"""Lazy display rendering retains pixels and invalidates cached evidence."""

import json
import shutil
import subprocess
from dataclasses import replace
from html import unescape

from bokeh.document import Document
from bokeh.model import DataModel
from panel.models.reactive_html import DOMEvent
import pytest

from sers_panel.plot_cache import PlotCache
from sers_panel.live_update import PresentationCode
from sers_panel.sections.comparison import ResponsiveOverview, OVERVIEW_PROFILE_WIDTHS
from sers_panel.sections.folder_gallery import FolderPlotGallery
from test_plot_quality_rendering import scientific_result


def test_live_overview_rebuild_uses_types_known_to_an_open_browser():
    # Bokeh sends DataModel definitions with the initial document, not PATCH-DOC.
    # Each update must also work in a tab opened before the new view was loaded.
    client_types = {item["name"] for item in Document().to_json(deferred=False)["defs"]}
    for _ in range(2):
        code = PresentationCode()
        try:
            pane_type = code.load("sers_panel.sections.comparison").ResponsiveOverview
            model = pane_type(object="<p>Retained result</p>").get_root(Document())
            unknown = {type(item).__qualified_model__ for item in model.references()
                       if isinstance(item, DataModel)
                       and type(item).__qualified_model__ not in client_types}
            assert not unknown, f"Live plot introduces unregistered browser types: {unknown}"
        finally:
            code.close()


def test_plot_cache_bounds_bytes_and_entries_and_reuses_recent_items():
    cache = PlotCache(max_bytes=10, max_entries=2)
    cache.put("a", b"aaaa", 4)
    cache.put("b", b"bbbb", 4)
    assert cache.get("a") == b"aaaa"
    cache.put("c", b"cccc", 4)
    assert cache.get("b") is None and cache.get("a") == b"aaaa"
    cache.put("large", b"x" * 11, 11)
    assert cache.get("large") is None
    cache.put("a", b"1234567", 7)
    assert cache.get("c") is None and cache._bytes == 7
    cache.clear()
    assert cache.get("a") is None and cache._bytes == 0


def test_folder_cache_revisit_and_changed_evidence(monkeypatch):
    import sers_core.preview_views as previews

    calls = []

    def draw(registry, selection):
        calls.append((registry, selection))
        return f"image-{len(calls)}".encode(), "retained evidence"

    monkeypatch.setattr(previews, "gallery_preview", draw)
    result = scientific_result()
    gallery = FolderPlotGallery()
    gallery.update({"first": result}, {}, saved=False, defer_preview=True)
    assert not calls and not gallery._registries
    gallery.update({"first": result}, {}, saved=False)
    original = gallery.preview.object
    assert len(calls) == 1
    gallery.render_preview()
    gallery.update({"first": result}, {}, saved=False)
    assert len(calls) == 1 and gallery.preview.object == original
    gallery.figure_select.value = "voltage|spot-mean-selection"
    assert len(calls) == 2
    gallery.figure_select.value = "voltage|spot-mean-voltage-fit"
    assert len(calls) == 2 and gallery.preview.object == original
    region = result.region_results[0]
    region.final_decision = replace(
        region.final_decision,
        peak_names=tuple(f"Renamed {index}" for index in range(region.final_decision.choice.component_count)),
    )
    gallery.render_preview()
    assert len(calls) == 3 and gallery.preview.object != original
    gallery.update({}, {}, saved=False)
    assert gallery.preview.object == "" and gallery._preview_cache._bytes == 0
    gallery.update({"first": result}, {}, saved=False)
    assert len(calls) == 4


def test_responsive_overview_retains_preview_images_layout_and_width_updates():
    markup = ('<section class="sers-overview-card" data-overview-panel="shift">'
              '<img alt="Relative position" src="data:image/png;base64,aGVsbG8=">'
              '</section>')
    pane = ResponsiveOverview(object=markup, stylesheets=[".sers-overview-card {width:100%}"])
    doc = Document()
    model = pane.get_root(doc)
    doc.add_root(model)
    child, = model.children["host"]
    assert unescape(child.text) == markup
    assert pane.content.stylesheets == pane.stylesheets
    pane._process_event(DOMEvent(model, node="host", data={
        "type": "overview-widths", "detail": {"shift": 844},
    }))
    assert pane.widths == {"shift": 844}
    changed = markup.replace("aGVsbG8=", "bmV3")
    pane.object = changed
    assert pane.object == changed and unescape(child.text) == changed
    # The browser needs the concrete data model's initial-document definition.
    definitions = doc.to_json(deferred=False)["defs"]
    assert model.data.__qualified_model__ in {item["name"] for item in definitions}


def test_responsive_width_script_bins_debounces_and_disconnects():
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node is required to exercise the resize script without a browser")
    source = r"""
        const fs = require('fs'), assert = require('assert');
        const {scripts, profiles} = JSON.parse(fs.readFileSync(0, 'utf8'));
        const state = {};
        let actual = 300, pending = null, writes = 0, observed = false, disconnected = false;
        let widths = {};
        const host = {firstElementChild: {shadowRoot: {
            querySelectorAll: () => [{dataset: {overviewPanel: 'shift'},
                getBoundingClientRect: () => ({width: actual})}]
        }}, dispatchEvent: event => {
            assert.strictEqual(event.type, 'overview-widths');
            widths = event.detail; writes++;
        }};
        const api = [state, host, class {
            constructor(callback) { this.callback = callback; }
            observe(value) { assert.strictEqual(value, host); observed = true; }
            disconnect() { disconnected = true; }
        }, (callback) => { pending = callback; return 1; }, () => { pending = null; },
        class { constructor(type, options) { this.type = type; this.detail = options.detail; } }];
        function run(name) {
            new Function('state', 'host', 'ResizeObserver', 'setTimeout',
                'clearTimeout', 'CustomEvent', scripts[name])(...api);
        }
        run('render'); assert(observed); assert.strictEqual(writes, 0);
        pending(); assert.strictEqual(widths.shift, 300);
        for (const lower of profiles) {
            for (const delta of [-1, 0, 1]) {
                actual = lower + delta; state.schedule(); pending();
                assert.strictEqual(widths.shift,
                    Math.max(profiles[0], ...profiles.filter(value => value <= actual)));
            }
        }
        const previousWrites = writes;
        run('after_layout'); pending();
        assert.strictEqual(writes, previousWrites);
        actual = 0; state.schedule(); pending();
        assert.strictEqual(writes, previousWrites);
        state.schedule(); run('remove'); assert(disconnected); assert.strictEqual(pending, null);
        console.log('width bins, debounce, hidden cards and cleanup passed');
    """
    result = subprocess.run(
        [node, "-e", source], input=json.dumps({"scripts": ResponsiveOverview._scripts,
                                              "profiles": OVERVIEW_PROFILE_WIDTHS}),
        text=True, capture_output=True, check=False, timeout=10,
    )
    assert result.returncode == 0, result.stdout + result.stderr
