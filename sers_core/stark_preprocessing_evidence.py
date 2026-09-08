"""Native preprocessing evidence reconstructed from raw records and retained audits.

No baseline or spectral model is estimated here. Baseline context is retained fit
output; deterministic full-range preprocessing replay validates the audit.
"""
from __future__ import annotations

from collections.abc import Mapping
from hashlib import sha256

import numpy as np


def array_sha256(values):
    return sha256(np.asarray(values, dtype='<f8').tobytes()).hexdigest()


def _finite(value):
    return float(value) if np.isfinite(value) else None


def preprocessing_source_tables(result, *, region_id=None):
    """Return every original record, every native row, and retained fit context."""
    from .preprocess import replay_full_range_preprocessing
    working = {record.filepath: record for record in result.records}
    tables = {name: [] for name in ('preprocessing_audit', 'preprocessing_native',
                                   'preprocessing_baseline_context')}
    for raw in sorted(result.raw_records, key=lambda item: item.filepath):
        current = working.get(raw.filepath)
        if current is None:
            raise ValueError('Preprocessing evidence requires the actual working record.')
        audit = current.metadata.get('endpoint_leveling')
        available = isinstance(audit, Mapping)
        stages = replay_full_range_preprocessing(raw, current.metadata) if available else None
        order = np.argsort(raw.wavenumbers)
        x = np.asarray(raw.wavenumbers, dtype=float)[order] if stages is None else stages['x']
        y = np.asarray(raw.intensities, dtype=float)[order] if stages is None else stages['raw']
        working_x = np.asarray(current.wavenumbers, dtype=float)
        if not np.array_equal(x, working_x):
            raise ValueError('Preprocessing working grid differs from the full native source grid.')
        correction = current.metadata.get('despike', {})
        corrected = set(correction.get('corrected_indices', ())) if available else set()
        support = {side: set(audit.get(side + '_support', {}).get('indices', ()))
                   if available else set() for side in ('left', 'right')}
        normalization = str(current.metadata.get('normalization', 'not_declared'))
        status = 'replayed_from_original_raw' if available else 'unavailable'
        tables['preprocessing_audit'].append({
            'record_id': raw.filepath, 'row_kind': 'preprocessing_audit',
            'status': status, 'unavailable_reason': None if available else 'full_range_stage_audit_unavailable',
            'source_sample_count': len(x), 'source_range_cm1': [float(x.min()), float(x.max())],
            'despike_corrected_count': len(corrected) if available else None,
            'endpoint_slope_intensity_per_cm1': audit.get('slope_intensity_per_cm1') if available else None,
            'despike': dict(correction) if available else None,
            'endpoint_leveling': dict(audit) if available else None,
            'normalization': normalization, 'working_grid_sha256': array_sha256(working_x),
            'working_intensity_sha256': array_sha256(current.intensities),
            'preprocessing_units': 'original raw intensity units; no rescaling',
            'working_units': 'original intensity units' if normalization == 'none_native_intensity'
                             else 'analysis scale; normalization=' + normalization,
        })
        for index, (xx, yy, wy) in enumerate(zip(x, y, current.intensities, strict=True)):
            tables['preprocessing_native'].append({
                'record_id': raw.filepath, 'row_kind': 'preprocessing_native',
                'point_index': index, 'native_index': int(order[index]), 'x': _finite(xx),
                'raw_intensity': _finite(yy),
                'despiked_intensity': None if stages is None else _finite(stages['despiked'][index]),
                'leveled_intensity': None if stages is None else _finite(stages['leveled'][index]),
                'working_intensity': _finite(wy), 'spike_corrected': index in corrected,
                'left_endpoint_support': index in support['left'],
                'right_endpoint_support': index in support['right'],
                'status': status,
            })
    raw_by_id = {record.filepath: record for record in result.raw_records}
    for region in result.region_results:
        if region_id is not None and region.region.region_id != region_id:
            continue
        for fit in region.fits:
            if fit.x_corrected is None or fit.y_corrected is None or fit.baseline is None:
                continue
            raw, current = raw_by_id[fit.filepath], working[fit.filepath]
            x, baseline, corrected = map(np.asarray, (fit.x_corrected, fit.baseline, fit.y_corrected))
            if x.shape != baseline.shape or x.shape != corrected.shape:
                raise ValueError('Preprocessing baseline context arrays have different shapes.')
            positions = np.searchsorted(current.wavenumbers, x)
            if np.any(positions >= len(current.wavenumbers)) or not np.array_equal(current.wavenumbers[positions], x):
                raise ValueError('Preprocessing baseline context is not on the working native grid.')
            fit_id = fit.filepath + '|' + (fit.global_fit_id or 'individual')
            original_indices = np.argsort(raw.wavenumbers)[positions]
            for i, (xx, bb, yy, index, pos) in enumerate(zip(x, baseline, corrected, original_indices, positions, strict=True)):
                tables['preprocessing_baseline_context'].append({
                    'record_id': fit.filepath, 'fit_id': fit_id, 'region_id': region.region.region_id,
                    'row_kind': 'preprocessing_baseline_context', 'point_index': i,
                    'native_index': int(index), 'x': _finite(xx), 'baseline_intensity': _finite(bb),
                    'baseline_corrected_intensity': _finite(yy),
                    'working_intensity': _finite(current.intensities[pos]),
                    'status': 'retained_fit_context',
                })
    return {name: tuple(rows) for name, rows in tables.items()}


def select_preprocessing_records(audits):
    eligible = [row for row in audits if row['status'] == 'replayed_from_original_raw']
    if not eligible:
        return tuple(row['record_id'] for row in audits[:2])
    spikes = sorted(eligible, key=lambda row: (-row['despike_corrected_count'], row['record_id']))[0]
    tilt = sorted(eligible, key=lambda row: (-abs(row['endpoint_slope_intensity_per_cm1'] or 0.), row['record_id']))[0]
    return tuple(dict.fromkeys((spikes['record_id'], tilt['record_id'])))


def preprocessing_panel_rows(tables, region_id):
    selected = select_preprocessing_records(tables['preprocessing_audit'])
    return tuple(row for name, rows in tables.items() for row in rows
                 if row['record_id'] in selected and
                 (name != 'preprocessing_baseline_context' or row['region_id'] == region_id))


def build_preprocessing_asset(result, region, profile, *, tables=None):
    from .stark_fit_figures import StarkFigureAsset, _display, _figure, _finish
    tables = tables or preprocessing_source_tables(result, region_id=region.region.region_id)
    rows = preprocessing_panel_rows(tables, region.region.region_id)
    selected = select_preprocessing_records(tables['preprocessing_audit'])
    fig = _figure(profile, f'P0 | Full native-range preprocessing | {region.region.region_id}',
                  height_mm=max(profile.height_mm, 150))
    axes = np.asarray(fig.subplots(len(selected), 3, squeeze=False))
    audits = {row['record_id']: row for row in tables['preprocessing_audit']}
    for number, record_id in enumerate(selected):
        audit = audits[record_id]
        native = [row for row in rows if row['record_id'] == record_id and row['row_kind'] == 'preprocessing_native']
        x = np.asarray([row['x'] for row in native])
        first, second, third = axes[number]
        def line(axis, field, label, color, *, source=native, **style):
            axis.plot([row['x'] for row in source], [row[field] for row in source],
                      label=label, color=color, lw=.8, gid=f'{record_id}:{field}', **style)
        line(first, 'raw_intensity', 'Original raw', '#777777')
        if audit['status'] == 'replayed_from_original_raw':
            line(first, 'despiked_intensity', 'After spike removal', '#0072B2')
            marks = [row for row in native if row['spike_corrected']]
            first.scatter([row['x'] for row in marks], [row['raw_intensity'] for row in marks],
                          marker='x', s=16, color='#D55E00', label=f'Repaired samples ({len(marks)})', zorder=5)
            line(second, 'despiked_intensity', 'Before leveling', '#0072B2', alpha=.55)
            line(second, 'leveled_intensity', 'After full-range leveling', '#009E73')
            endpoint = audit['endpoint_leveling']
            for side in ('left', 'right'):
                support = endpoint.get(side + '_support', {})
                bounds = support.get('range_cm1')
                if bounds:
                    second.axvspan(*bounds, color='#E69F00', alpha=.25)
            anchor_x = [float(np.median(x[endpoint[side + '_support']['indices']]))
                        for side in ('left', 'right')]
            second.scatter(anchor_x, endpoint['input_endpoint_levels'], s=15, marker='o',
                           facecolors='none', edgecolors='#0072B2', zorder=6)
            second.scatter(anchor_x, endpoint['output_endpoint_levels'], s=15, marker='o',
                           color='#009E73', zorder=6)
            second.text(.03, .97, f"Slope removed: {audit['endpoint_slope_intensity_per_cm1']:.4g}\nraw units / cm⁻¹",
                        transform=second.transAxes, va='top', fontsize=profile.font_size - 1)
        else:
            second.text(.5, .5, 'Preprocessing stage audit unavailable', transform=second.transAxes,
                        ha='center', va='center', wrap=True, fontsize=profile.font_size)
        context = [row for row in rows if row['record_id'] == record_id and row['row_kind'] == 'preprocessing_baseline_context']
        context_ids = sorted({row['fit_id'] for row in context})
        if context_ids:
            context = [row for row in context if row['fit_id'] == context_ids[0]]
            line(third, 'working_intensity', 'Working signal', '#777777', source=context)
            line(third, 'baseline_intensity', 'Estimated baseline', '#CC79A7', source=context)
            line(third, 'baseline_corrected_intensity', 'Baseline corrected', '#3B528B', source=context)
        else:
            third.text(.5, .5, 'Retained baseline context unavailable', transform=third.transAxes,
                       ha='center', va='center', wrap=True, fontsize=profile.font_size)
        first.set(title=f'A{number+1}  Spike repair | {_display(record_id.split(chr(92))[-1].split("/")[-1], 20)}',
                  ylabel='Original intensity units')
        second.set(title=f'B{number+1}  Full-range endpoint leveling', ylabel='Original intensity units')
        third.set(title=f'C{number+1}  Baseline context', ylabel='Working signal (analysis scale)')
        for axis in (first, second):
            axis.set_xlim(float(x.min()), float(x.max()))
        for axis in axes[number]:
            axis.set_xlabel('Raman shift (cm⁻¹)')
            if axis.lines:
                axis.legend(fontsize=profile.font_size - 2, loc='best', frameon=False)
    _finish(fig, profile)
    caption = ('P0 shows spike repair followed by robust endpoint leveling on each complete native raw range, '
        'before normalization, background matching, regional baseline estimation and fitting. Orange bands mark '
        'the full-range endpoint support; open/filled circles mark before/after support medians, and crosses mark '
        'repaired original samples. Panels A/B retain original '
        'intensity units; C uses the separately labeled working scale and retained baseline context. '
        'Stress examples are selected deterministically by maximum repaired sample count and maximum absolute '
        'removed slope, ties by record path, duplicates omitted. This selection is not representative sampling. '
        'If multiple fits exist, C shows the lexicographically first fit ID; all retained contexts and every '
        'observed record are in the preprocessing source tables. No physical species or independence is inferred.')
    return StarkFigureAsset('P0', region.region.region_id, fig, rows, caption, {
        'record_ids': list(selected), 'all_record_count': len(audits),
        'selection_rule': 'maximum corrected sample count; maximum absolute endpoint slope; path tie break; deduplicate',
        'baseline_context_selection': 'lexicographically first fit_id per selected record',
        'all_record_tables': list(tables), 'grid': 'full native raw range',
        'preprocessing_estimation_uncertainty_propagated': False,
    })
