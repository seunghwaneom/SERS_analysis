from unittest.mock import Mock

import pytest

from sers_core import stark_publication_run
from sers_core.gallery_rendering import AnalysisGalleryRegistry, GallerySelection
from sers_core.preview_views import gallery_preview
from sers_core.session_workflow import SessionWorkflow
from sers_panel.sections.results import ResultSection
from sers_panel.state import SessionState
from test_plot_quality_rendering import scientific_result
from test_stark_fit_figures import measured_scale_fixture


BINDING_ERROR = "Collected map and covariance do not reproduce the reported slope and SE."


def test_invalid_optional_binding_preserves_fit_gallery_and_strict_context(monkeypatch):
    builder = Mock(side_effect=ValueError(BINDING_ERROR))
    monkeypatch.setattr(stark_publication_run, "build_stark_publication_context", builder)
    result = measured_scale_fixture()
    registry = AnalysisGalleryRegistry(result)
    region = registry.region_ids[0]

    assert registry.publication_unavailable_reason is None
    assert {name for name, _ in registry.choices("publication", region)} == {
        "P0", "M1", "M2", "M2-shape",
    }
    assert registry.publication_unavailable_reason == BINDING_ERROR
    for selection in (
        GallerySelection(region, "quality", "representative-fit-residual"),
        GallerySelection(region, "voltage", "spot-mean-voltage-fit"),
        GallerySelection(region, "publication", "M2"),
    ):
        png, _caption = gallery_preview(registry, selection)
        assert png.startswith(b"\x89PNG\r\n\x1a\n")
    builder.assert_called_once_with(result)
    with pytest.raises(ValueError, match=BINDING_ERROR):
        _ = registry.publication_context
    with pytest.raises(ValueError, match=BINDING_ERROR):
        stark_publication_run.build_stark_publication_context(result)


def test_unexpected_publication_programming_error_is_not_silenced(monkeypatch):
    monkeypatch.setattr(
        stark_publication_run, "build_stark_publication_context",
        Mock(side_effect=RuntimeError("unexpected context failure")),
    )
    registry = AnalysisGalleryRegistry(scientific_result())
    with pytest.raises(RuntimeError, match="unexpected context failure"):
        registry.choices("publication", registry.region_ids[0])
    assert registry.publication_unavailable_reason is None


def test_panel_keeps_completed_result_and_discloses_optional_failure(monkeypatch):
    cause = BINDING_ERROR + " <covariance>"
    builder = Mock(side_effect=ValueError(cause))
    monkeypatch.setattr(stark_publication_run, "build_stark_publication_context", builder)
    session = SessionState(SessionWorkflow())
    result = measured_scale_fixture()
    session.workflow._state.result = result
    try:
        section = ResultSection(session)
        assert section.preview.object.startswith("<img")
        assert not section.per_record_table.value.empty
        assert section.category_select.options
        assert section.figure_select.options
        assert "data-publication-unavailable" in section.publication_status.object
        assert BINDING_ERROR in section.publication_status.object
        assert "&lt;covariance&gt;" in section.publication_status.object
        assert "<covariance>" not in section.publication_status.object
        assert section.download_pdf.visible and section.download_svg.visible

        section.render()
        assert section.preview.object.startswith("<img")
        assert section.download_pdf.visible and section.download_svg.visible
        section.category_select.value = "report"
        assert "publication|M2" in section.figure_select.options.values()
        assert not any(value.startswith(("publication|M3", "publication|M4"))
                       for value in section.figure_select.options.values())
        section.figure_select.value = "publication|M2"
        assert section.preview.object.startswith("<img")
        builder.assert_called_once_with(result)

        session.workflow._state.result = None
        section.render()
        assert not section.publication_status.object
        assert not section.preview.object
        assert not section.download_pdf.visible and not section.download_svg.visible
    finally:
        session.workflow.close()
