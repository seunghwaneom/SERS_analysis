from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from sers_core.spot_combination import (
    spot_cohort_id, spot_record_id, combine_spot_records,
    build_spot_combination_spec, SpotCombinationSpec,
)
from tests.test_spot_combination import spot_records
from tests.test_spot_gui_controls import make_app


def nested_records(parent):
    return [replace(record, filepath=str(parent / f'SPOT{record.spot_letter}1' / Path(record.filepath).name))
            for record in spot_records()]


def test_nested_spots_combine_and_keep_persisted_identities(tmp_path):
    records = nested_records(tmp_path)
    ids = sorted({spot_record_id(record) for record in records})
    assert len(ids) == 2
    assert len({spot_cohort_id(record) for record in records}) == 1
    assert ids[0] == (tmp_path / 'SPOTA1').resolve().as_posix().casefold() + '::A'
    combined = combine_spot_records(records, ids)
    assert len(combined) == 3
    for record in combined:
        np.testing.assert_array_equal(record.intensities, [5, 7, 9])
    spec = build_spot_combination_spec(records, ids)
    assert SpotCombinationSpec.model_validate(spec.model_dump(mode='json')) == spec


def test_nested_spots_do_not_pool_distinct_experiments(tmp_path):
    records = nested_records(tmp_path / 'CPA')
    records.extend(nested_records(tmp_path / 'Other'))
    ids = sorted({spot_record_id(record) for record in records})
    with pytest.raises(ValueError, match='Mixed canonical parents'):
        combine_spot_records(records, ids)


def test_non_spot_folders_remain_distinct(tmp_path):
    a = replace(spot_records()[0], filepath=str(tmp_path / 'region-a' / 'a.asc'))
    b = replace(spot_records()[1], filepath=str(tmp_path / 'region-b' / 'b.asc'))
    assert spot_cohort_id(a) != spot_cohort_id(b)


def test_gui_catalogue_and_recovery_select_sibling_spots(tmp_path):
    records = nested_records(tmp_path)
    app = make_app(tmp_path)
    app._publish_spot_catalogue(records)
    assert len(app._spot_list_ids) == 2
    assert len(app._raw_spot_cohort()) == 6
    app.state.workflow.pending_spot_ids = set(app._spot_list_ids)
    app.combine_selected_spots()
    spec = app.state.workflow.spot_combination
    assert len(spec.spot_ids) == 2
    app.state.workflow.spot_cohort_var.set('')
    app._publish_spot_catalogue(records + nested_records(tmp_path / 'other'))
    assert app.state.workflow.spot_cohort_var.get() == spot_cohort_id(records[0])
    assert app.state.workflow.spot_combination == spec
