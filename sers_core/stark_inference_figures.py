"""Exact publication inference views; no fitting or slope regression occurs here."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import re
import textwrap

import numpy as np
from matplotlib.figure import Figure
from matplotlib.ticker import FixedLocator, MaxNLocator, NullLocator, ScalarFormatter

from .plotting import MATPLOTLIB_LOCK
from .stark_fit_figures import StarkFigureAsset, StarkFigureProfile

_IDENTITY = ('region_id', 'matrix_id', 'selected_choice_id', 'candidate_id', 'component_id', 'spot_id')
_PACKAGE_FILES = {'analysis_result': 'analysis-result.json', 'slope_bindings': 'slope-bindings.json',
    'trend_diagnostics': 'trend-diagnostics.json', 'hierarchy_summaries': 'hierarchy-summaries.json',
    'measured_diagnostics': 'measured-diagnostics.json', 'coverage_evidence': 'coverage-evidence.json',
    'parsed_native_basis': 'parsed-native-basis.json'}
_COLORS = ('#1B6CA8', '#C34A36', '#21856B', '#804C97', '#B17613', '#4F5968')
_WEIGHT_STYLES = {'native_weight_gls': ('Native GLS weights', _COLORS[0]),
    'native_weight_gls_covariance_subset': ('GLS weights, covariance-available SPOTs only', _COLORS[3])}


def _json(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(',', ':'))


def _digest(value):
    return sha256(_json(value).encode('utf-8')).hexdigest()


def _parse_json(raw):
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError(f'Duplicate JSON key: {key}')
            result[key] = value
        return result
    return json.loads(raw, object_pairs_hook=pairs,
        parse_constant=lambda value: (_ for _ in ()).throw(ValueError(f'Nonfinite JSON: {value}')))


def load_stark_figure_package(directory: str | Path) -> dict:
    """Read portable package data after checking every listed artifact hash."""
    directory = Path(directory).resolve(strict=True)
    manifest = _parse_json((directory / 'package-manifest.json').read_bytes())
    if manifest.get('schema_version') != 'sers-stark-publication-run/v1':
        raise ValueError('Unsupported scientific package schema.')
    if _digest({k: v for k, v in manifest.items() if k != 'package_content_id'}) != manifest.get('package_content_id'):
        raise ValueError('Scientific package manifest content mismatch.')
    assets = manifest.get('assets', {})
    if not isinstance(assets, dict):
        raise ValueError('Scientific package requires an exact artifact map.')
    verified = {}
    for name, expected in assets.items():
        path = (directory / name).resolve(strict=True)
        if not path.is_relative_to(directory):
            raise ValueError(f'Scientific package artifact path escapes package: {name}')
        raw = path.read_bytes()
        if sha256(raw).hexdigest() != expected:
            raise ValueError(f'Scientific package artifact mismatch: {name}')
        if name in _PACKAGE_FILES.values():
            verified[name] = raw
    if not set(_PACKAGE_FILES.values()) <= set(assets):
        raise ValueError('Scientific package is missing inference source artifacts.')
    return {**{key: _parse_json(verified[name]) for key, name in _PACKAGE_FILES.items()}, 'package_manifest': manifest}


def _finite(value):
    return bool(value is not None and isinstance(value, (int, float, np.number)) and not isinstance(value, (bool, np.bool_)) and np.isfinite(value))


def _identity(row):
    return tuple(row.get(key) for key in _IDENTITY)


def _short(value):
    name = str(value).replace(chr(92), '/').rstrip('/').rsplit('/', 1)[-1]
    return name if len(name) <= 22 else name[:12] + '…' + _digest(str(value))[:6]


def _variant_label(value):
    match = re.fullmatch(r'(matrix_shared|voltage_linear|record_free)_baseline_(\d+)_roi_(.+)', value)
    if not match:
        return _short(value)
    scope, baseline, roi = match.groups()
    scope = {'matrix_shared': 'Shared', 'voltage_linear': 'U-linear', 'record_free': 'Unshared'}[scope]
    return f'{scope}; B{baseline}; ROI {roi}'


def _group(row):
    return (row.get('selected_choice_id'), row.get('candidate_id'), row.get('component_id'),
            (row.get('inference') or {}).get('target_id'))


def _regions(package, region_id=None):
    result = package.get('analysis_result')
    if not isinstance(result, Mapping):
        raise ValueError('Figure context requires the primitive analysis_result.')
    regions = result.get('region_results', [])
    if region_id is not None:
        regions = [region for region in regions if region['region']['region_id'] == region_id]
        if not regions:
            raise ValueError(f'Unknown region: {region_id}')
    return regions


def _bindings(package, region_id):
    return [row for row in package.get('slope_bindings', []) if row['row_identity'][0] == region_id]


def _measured(package, table, region_id, group=None):
    rows = (package.get('measured_diagnostics') or {}).get('tables', {}).get(table, [])
    return [row for row in rows if row.get('region_id') == region_id and
        (group is None or (row.get('matrix_id'), row.get('component_id'), row.get('spot_id')) == tuple(group))]


def _choice(panel, region, group, label):
    group_id = _digest(group)
    return {'asset_key': f'{panel}:{region}:{group_id}', 'panel_id': panel, 'region_id': region,
            'group_id': group_id, 'group': group, 'label': f'{label} | {group_id[:8]}'}


def _coverage_scenarios(evidence):
    receipt = evidence.get('receipt') or {}
    return receipt.get('summaries', receipt.get('scenarios', []))


def _coverage_region(evidence):
    return evidence.get('region_id') or (evidence.get('receipt') or {}).get('region_id')


def stark_inference_panel_choices(package: Mapping, *, region_id: str | None = None) -> tuple[dict, ...]:
    """Enumerate selectable groups without constructing figures."""
    choices = []
    for region in _regions(package, region_id):
        rid = region['region']['region_id']
        groups = list(dict.fromkeys(_group(row) for row in region.get('spot_slopes', []))) or [()]
        for group in groups:
            label = 'M3 | centers and slopes' if not group else f'M3 | {group[2]} | target {str(group[3] or "unknown")[:8]}'
            choices.append(_choice('M3', rid, group, label))
        diagnostic_groups = list(dict.fromkeys((row.get('matrix_id'), row.get('component_id'), row.get('spot_id'))
            for row in _measured(package, 'slopes', rid))) or [()]
        for group in diagnostic_groups:
            label = 'M4 | diagnostics not computed' if not group else f'M4 | {group[1]} | {_short(group[2])}'
            choices.append(_choice('M4', rid, group, label))
        matrices = {}
        for binding in _bindings(package, rid):
            key = binding.get('full_center_covariance_id') or _digest(binding['basis']['center_axis_order'])
            matrices.setdefault(key, binding)
        for key, binding in matrices.items():
            choices.append(_choice('S2', rid, (key,), f'S2 | center covariance | {binding["row_identity"][1][:10]}'))
        shape_groups = list(dict.fromkeys((row.get('matrix_id'), row.get('component_id'))
            for row in _measured(package, 'shapes', rid)))
        if not shape_groups:
            shape_groups = [(row['matrix_id'], None) for row in _measured(package, 'variants', rid)]
        for group in dict.fromkeys(shape_groups):
            choices.append(_choice('S3', rid, group, f'S3 | shape and variant evidence | {group[1] or "unavailable"}'))
        for index, evidence in enumerate(package.get('coverage_evidence', [])):
            scope_region = _coverage_region(evidence)
            if scope_region is not None and scope_region != rid:
                continue
            if scope_region is None and rid != _regions(package)[0]['region']['region_id']:
                continue
            scenarios = _coverage_scenarios(evidence)
            for start in range(0, max(len(scenarios), 1), 8):
                scope_label = 'package-level' if scope_region is None else scope_region
                choices.append(_choice('S4', rid, (index, start), f'S4 | {scope_label} | {evidence.get("scope", "unknown")} | receipt {index + 1}, page {start // 8 + 1}'))
        choices.append(_choice('S5', rid, (), 'S5 | experimental metadata and omissions'))
        if any((row.get('experimental_metadata') or {}).get('acquisition_time') is not None
               for row in package.get('parsed_native_basis', {}).values()):
            choices.append(_choice('S6', rid, (), 'S6 | recorded acquisition times'))
    return tuple(choices)


def reference_center_table(binding: Mapping, reference_record_id: str | None = None) -> dict:
    """Return exact D c and D Sigma D.T using the complete six-field axis basis."""
    basis = binding['basis']
    axes = tuple(tuple(axis) for axis in basis['center_axis_order'])
    if not axes or any(len(axis) != 6 for axis in axes) or len(set(axes)) != len(axes):
        raise ValueError('Center covariance requires a unique complete six-field axis order.')
    n = len(axes)
    indices = tuple(basis['member_axis_indices'])
    if not indices or any(type(i) is not int or i < 0 or i >= n for i in indices) or len(set(indices)) != len(indices):
        raise ValueError('Member indices must identify unique full center axes.')
    identity = tuple(binding['row_identity'])
    if len(identity) != 6 or any((axes[i][0], axes[i][1], axes[i][4], axes[i][5]) !=
        (identity[1], identity[5], identity[3], identity[4]) for i in indices):
        raise ValueError('Center member axes do not match the full slope row identity.')
    centers = basis['original_centers_cm1']
    mask = np.asarray(basis.get('identity_valid_mask'))
    if mask.shape != (n,) or mask.dtype.kind != 'b':
        raise ValueError('Identity validity requires an explicit boolean mask on the full axis order.')
    if len(centers) != n:
        raise ValueError('Center values must match the full axis order.')
    potentials = [float.fromhex(axes[i][2]) for i in indices]
    if not all(np.isfinite(potentials)):
        raise ValueError('Potential axis contains a nonfinite value.')
    refs = [i for i in indices if axes[i][3] == reference_record_id] if reference_record_id is not None else []
    if len(refs) > 1:
        raise ValueError('Reference record is ambiguous on the selected component basis.')
    ref = refs[0] if refs and _finite(centers[refs[0]]) else None
    mode = 'absolute_center' if ref is None else 'reference_subtracted_center'
    reference_reason = None if ref is not None else ('reference_not_declared' if reference_record_id is None else 'reference_record_not_observed_or_finite')
    transform = np.zeros((len(indices), n))
    for j, i in enumerate(indices):
        transform[j, i] = 1.
        if ref is not None:
            transform[j, ref] -= 1.
    covariance = basis.get('matrix_covariance_cm2')
    transformed = None
    reason = basis.get('uncertainty_unavailable_reason') or 'full_center_covariance_unavailable'
    if covariance is not None and basis.get('matrix_covariance_usable', True):
        matrix = np.asarray(covariance, dtype=float)
        if matrix.shape != (n, n) or not np.all(np.isfinite(matrix)) or not np.allclose(matrix, matrix.T, rtol=1e-10, atol=1e-12):
            raise ValueError('Full center covariance shape, finiteness or symmetry mismatch.')
        scale = max(float(np.max(np.abs(matrix))), np.finfo(float).tiny)
        if np.linalg.eigvalsh(matrix).min() < -1e-10 * scale:
            raise ValueError('Full center covariance is not positive semidefinite.')
        transformed = transform @ matrix @ transform.T
        reason = None
    rows = []
    for j, i in enumerate(indices):
        value = None if not _finite(centers[i]) else float(centers[i] if ref is None else centers[i] - centers[ref])
        variance = None if transformed is None else float(transformed[j, j])
        se = None if variance is None or variance < 0 else float(np.sqrt(variance))
        rows.append({'row_kind': 'center', 'row_identity': list(identity), 'axis_id': list(axes[i]), 'axis_index': i,
            'record_id': axes[i][3], 'potential_v': potentials[j], 'center_cm1': centers[i], 'display_value_cm1': value,
            'included': bool(mask[i]), 'standard_error_cm1': se, 'uncertainty_display': '1 SE conditional plug-in' if se is not None else 'unavailable',
            'uncertainty_unavailable_reason': ('transformed_covariance_negative_diagonal' if variance is not None and variance < 0 else reason) if se is None else None, 'display_mode': mode,
            'reference_record_id': None if ref is None else axes[ref][3], 'reference_unavailable_reason': reference_reason,
            'covariance_id': binding.get('full_center_covariance_id'), 'estimate_id': (binding.get('estimate') or {}).get('estimate_id')})
    return {'rows': rows, 'center_axis_order': [list(axis) for axis in axes], 'member_axis_indices': list(indices),
        'transform': transform.tolist(), 'transformed_covariance_cm2': None if transformed is None else transformed.tolist(),
        'display_mode': mode, 'reference_record_id': None if ref is None else axes[ref][3],
        'reference_unavailable_reason': reference_reason, 'covariance_id': binding.get('full_center_covariance_id')}


def _figure(profile, title):
    fig = Figure(figsize=(profile.width_mm / 25.4, profile.height_mm / 25.4), constrained_layout=True, facecolor='white')
    fig.set_dpi(profile.dpi)
    title = '\n'.join(textwrap.fill(line, width=max(24, int(profile.width_mm * .43))) for line in title.splitlines())
    title_height = (title.count('\n') + 1) * (profile.font_size + 2) * 1.3 / (profile.height_mm / 25.4 * 72)
    fig.set_layout_engine('constrained', rect=(.005, .005, .99, 1 - title_height - .025))
    fig.suptitle(title, fontsize=profile.font_size + 2, fontweight='bold', y=.99, va='top')
    return fig


def _finish(fig, profile):
    legends = {}
    for ax in fig.axes:
        ax.tick_params(labelsize=profile.font_size)
        ax.xaxis.label.set_size(profile.font_size)
        ax.yaxis.label.set_size(profile.font_size)
        ax.title.set_size(profile.font_size + .5)
        ax.spines[['top', 'right']].set_visible(False)
        for axis in (ax.xaxis, ax.yaxis):
            if isinstance(axis.get_major_formatter(), ScalarFormatter):
                axis.get_major_formatter().set_useOffset(False)
                axis.get_major_formatter().set_scientific(False)
                if not isinstance(axis.get_major_locator(), (FixedLocator, NullLocator)):
                    axis.set_major_locator(MaxNLocator(4))
                axis.get_offset_text().set_size(profile.font_size - 1)
        handles, labels = ax.get_legend_handles_labels()
        for handle, label in zip(handles, labels):
            legends.setdefault(label, handle)
        if ax.get_legend() is not None:
            ax.get_legend().remove()
    if legends:
        fig.legend(list(legends.values()), list(legends), loc='outside lower center',
            ncols=min(3, len(legends)), fontsize=profile.font_size - 1, frameon=False)


def _status(ax, message, profile):
    ax.text(.04, .94, message, transform=ax.transAxes, va='top', wrap=True, fontsize=profile.font_size)
    ax.set_xticks([])
    ax.set_yticks([])


def _forest(ax, rows, profile):
    for i, row in enumerate(rows):
        value, interval = row.get('value'), row.get('interval')
        if interval is not None:
            if len(interval) != 2 or not all(_finite(v) for v in interval) or interval[0] > interval[1]:
                raise ValueError('Figure interval requires finite ordered endpoints.')
            if not _finite(value):
                raise ValueError('Figure interval requires a finite point estimate.')
            ax.plot(interval, [i, i], color=row.get('color', _COLORS[0]), lw=1.1, gid=f'interval:{i}')
        if _finite(value):
            ax.plot(value, i, row.get('marker', 'o'), color=row.get('color', _COLORS[0]), ms=3.5, gid=f'estimate:{i}')
        if interval is None:
            ax.text(.99, i, row.get('interval_label', 'interval unavailable'), transform=ax.get_yaxis_transform(),
                ha='right', va='center', fontsize=profile.font_size - 1, color='#666666')
    ax.set_yticks(range(len(rows)), [row['label'] for row in rows])
    ax.invert_yaxis()
    if rows:
        ax.set_ylim(len(rows) - .5, -.5)
    ax.axvline(0, lw=.5, ls=':', color='#777777')
    ax.set_xlabel('Projection slope (cm⁻¹ V⁻¹)')


def _reference(binding, supplied):
    identity = tuple(binding['row_identity'])
    if supplied is not None and identity in supplied:
        return supplied[identity]
    potential = (binding.get('target') or {}).get('reference_potential_v')
    if potential is None:
        return None
    basis = binding['basis']
    matches = [basis['center_axis_order'][i][3] for i in basis['member_axis_indices']
        if float.fromhex(basis['center_axis_order'][i][2]) == potential]
    return matches[0] if len(matches) == 1 else None


def _covariance_subset(item, members, spot_rows):
    """The group's covariance-SPOT GLS receipt, checked against its group, or None.

    The receipt only stands beside a group summary that fell back for lack of
    slope covariance, must split that group into covered and omitted SPOTs,
    and must agree with each SPOT's own panel B row.
    """
    receipt = item.get('covariance_subset')
    if receipt is None:
        return None
    summary = item.get('summary') or {}
    if (summary.get('covariance_id') is not None
            or (summary.get('native_observed') or {}).get('aggregate_kind') != 'equal_observed_fallback'):
        raise ValueError('A covariance-SPOT summary only accompanies a group without slope covariance.')
    if receipt.get('scope') != 'covariance_bearing_spots':
        raise ValueError('A covariance-SPOT summary requires its declared scope.')
    covered = [tuple(row) for row in receipt.get('ordered_member_ids', [])]
    omitted = [tuple(row) for row in receipt.get('omitted_member_ids', [])]
    if (len(covered) < 2 or not omitted or len(set(covered)) != len(covered) or len(set(omitted)) != len(omitted)
            or set(covered) & set(omitted) or set(covered) | set(omitted) != members):
        raise ValueError('A covariance-SPOT summary must split its group into covered and omitted SPOTs.')
    receipt_input = receipt.get('input') or {}
    group_targets = dict(zip((tuple(row) for row in summary.get('ordered_member_ids', [])),
                             summary.get('target_ids') or []))
    if ([tuple(row) for row in receipt_input.get('ordered_member_ids', [])] != covered
            or list(receipt_input.get('target_ids', [])) != [group_targets.get(member) for member in covered]
            or receipt_input.get('covariance_id') is None
            or receipt.get('covariance_id') != receipt_input.get('covariance_id')):
        raise ValueError('A covariance-SPOT summary input must match its covered SPOTs.')
    reasons = receipt.get('omitted_reasons')
    if (not isinstance(reasons, list) or len(reasons) != len(omitted)
            or not all(isinstance(reason, str) and reason for reason in reasons)):
        raise ValueError('A covariance-SPOT summary must give a reason for each omitted SPOT.')
    rows = {_identity(row): row for row in spot_rows}
    slopes = receipt_input.get('slopes') or []
    if len(slopes) != len(covered) or any(rows[member].get('interval_95') is None or rows[member].get('slope') != slope
                                          for member, slope in zip(covered, slopes)):
        raise ValueError('A covariance-SPOT summary must match the covered SPOT slopes and intervals.')
    for member, reason in zip(omitted, reasons):
        row = rows[member]
        own_interval = row.get('interval_95') is not None
        expected = ('joint_slope_covariance_unusable' if own_interval
                    else row.get('uncertainty_unavailable_reason') or 'slope_covariance_unavailable')
        if reason != expected:
            raise ValueError('A covariance-SPOT summary reason must agree with the omitted SPOT row.')
    source = receipt.get('native_observed') or {}
    if (source.get('aggregate_kind') != 'native_weight_gls' or source.get('interval') is None
            or len(source.get('weights') or []) != len(covered)):
        raise ValueError('A covariance-SPOT summary requires its own native GLS interval and weights.')
    return receipt


_OMISSION_TEXT = {
    'correlated_center_covariance_unavailable': 'no usable center covariance for its slope (absent or numerically unusable)',
    'joint_slope_covariance_unusable': "its matrix's joint slope-covariance block was unusable, though its own interval remains in panel B",
}


def _m3(package, choice, profile, references):
    rid, group = choice['region_id'], tuple(choice['group'])
    region = _regions(package, rid)[0]
    slopes = [row for row in region.get('spot_slopes', []) if not group or _group(row) == group]
    identities = {_identity(row) for row in slopes}
    bindings = [row for row in _bindings(package, rid) if tuple(row['row_identity']) in identities]
    group_label = '' if not group else f' | {_short(group[2])}'
    fig = _figure(profile, f'M3 | Centers and projection slopes\n{_short(rid)}{group_label}')
    center_ax, spot_ax, summary_ax, weight_ax = fig.subplots(2, 2).ravel()
    rows, center_tables, spot_rows, summary_rows, weight_rows = [], [], [], [], []
    references_by_binding = [_reference(binding, references) for binding in bindings]
    preliminary = [reference_center_table(binding, ref) for binding, ref in zip(bindings, references_by_binding, strict=True)]
    # Keep a common origin convention if only some traces have observed references.
    mixed_reference = len({table['display_mode'] for table in preliminary}) > 1
    for j, (binding, table) in enumerate(zip(bindings, preliminary, strict=True)):
        if mixed_reference:
            table = reference_center_table(binding)
            table['reference_unavailable_reason'] = 'group_reference_availability_differs_absolute_display'
            for row in table['rows']:
                row['reference_unavailable_reason'] = table['reference_unavailable_reason']
        center_tables.append(table)
        color = _COLORS[j % len(_COLORS)]
        valid = [row for row in table['rows'] if row['display_value_cm1'] is not None]
        for included in (True, False):
            subset = [row for row in valid if row['included'] == included]
            if not subset:
                continue
            center_ax.plot([row['potential_v'] for row in subset], [row['display_value_cm1'] for row in subset],
                'o', ms=3, color=color, markerfacecolor=color if included else 'white',
                label=_short(binding['row_identity'][5]) + ('' if included else ' (excluded)'), gid=f'center:{j}:{included}')
            uncertain = [row for row in subset if row['standard_error_cm1'] is not None]
            if uncertain:
                center_ax.errorbar([row['potential_v'] for row in uncertain], [row['display_value_cm1'] for row in uncertain],
                    yerr=[row['standard_error_cm1'] for row in uncertain], fmt='none', ecolor=color, elinewidth=.7)
        rows.extend(table['rows'])
    if not bindings:
        _status(center_ax, 'Ordered full center covariance not supplied.\nCenter view unavailable.', profile)
    delta = center_tables and all(table['display_mode'] == 'reference_subtracted_center' for table in center_tables)
    center_ax.set(title='A  Component centers (bars: 1 SE)', xlabel='Potential (V)',
        ylabel='Δ center (cm⁻¹)' if delta else 'Absolute center (cm⁻¹)')
    if bindings:
        center_ax.legend(fontsize=profile.font_size - 1, frameon=False)
    for row in slopes:
        inf = row.get('inference') or {}
        interval = row.get('interval_95')
        level = inf.get('confidence_level')
        if interval is not None and level is not None and level != .95:
            raise ValueError('interval_95 cannot be relabeled with a different confidence level.')
        if interval is not None and inf and (inf.get('interval_status') != 'available' or inf.get('uncertainty_kind') != 'conditional_fit_covariance'):
            raise ValueError('Spot interval is not available as conditional fit covariance.')
        item = {'row_kind': 'spot_slope', 'row_identity': list(_identity(row)), 'label': _short(row['spot_id']),
            'value': row.get('slope'), 'interval': interval,
            'interval_label': '95% conditional plug-in interval' if interval is not None else 'interval unavailable',
            'interval_level': .95 if interval is not None else None,
            'uncertainty_unavailable_reason': row.get('uncertainty_unavailable_reason'),
            'observed_voltage_count': row['voltage_count'], 'independent_electrode_count': None,
            'status': row['status'], 'method': row['method'], 'inference': inf,
            'target_id': inf.get('target_id'), 'estimator_id': inf.get('estimator_id'), 'estimate_id': inf.get('estimate_id')}
        spot_rows.append(item)
    _forest(spot_ax, spot_rows, profile)
    spot_ax.set_title(f'B  Observed spot slopes (n = {len(spot_rows)})')
    rows.extend(spot_rows)
    for item in package.get('hierarchy_summaries', []):
        summary = item.get('summary') or {}
        members = {tuple(row) for row in summary.get('ordered_member_ids', [])}
        if item.get('region_id') != rid or not members or members != identities:
            continue
        receipt = _covariance_subset(item, members, slopes)
        group_entry = (summary['ordered_member_ids'], summary.get('covariance_id'), summary.get('target_ids'))
        entries = [(kind, summary[kind], *group_entry) for kind in ('native_observed', 'equal_observed', 'population')]
        if receipt is not None:
            # Last, after every whole-group row, so it is not read as the group's interval.
            entries.append(('covariance_subset', receipt['native_observed'], receipt['ordered_member_ids'],
                            receipt.get('covariance_id'), receipt['input']['target_ids']))
        for kind, source, member_ids, covariance_id, target_ids in entries:
            population = kind == 'population'
            interval = source.get('interval')
            if interval is not None and population and source.get('interval_status') != 'available_for_declared_hierarchy_model':
                raise ValueError('Unsupported population intervals cannot be rendered as available.')
            if interval is not None and not population and source.get('interval_status') != 'conditional_plugin':
                raise ValueError('Observed intervals require conditional_plugin status.')
            level = source.get('confidence_level') or (source.get('bootstrap') or {}).get('confidence_level')
            if interval is not None and (not _finite(level) or not 0 < level < 1):
                raise ValueError('Supplied hierarchy intervals require their actual confidence level.')
            member_count = len({tuple(row) for row in member_ids})
            label = {'native_observed': 'Native GLS', 'equal_observed': 'Equal observed', 'population': 'Population target',
                     'covariance_subset': f'GLS, covariance-available\nSPOTs only ({member_count} of {len(members)})'}[kind]
            actual_kind = source.get('aggregate_kind')
            if kind == 'native_observed' and actual_kind == 'equal_observed_fallback':
                label = ('Equal fallback (covariance absent)' if receipt is None
                         else 'Equal fallback\n(group covariance incomplete)')
            interval_label = (f'{100 * level:g}% ' + ('population interval' if population else 'conditional plug-in interval')) if interval is not None else ('unsupported' if population else 'interval unavailable')
            if kind == 'covariance_subset':
                interval_label = f'{100 * level:g}% conditional plug-in, subset only'
            summary_row = {'row_kind': 'summary', 'label': label, 'value': source.get('mean'), 'interval': interval,
                'interval_label': interval_label, 'interval_level': level if interval is not None else None,
                'interval_status': source.get('interval_status'),
                'target_kind': source.get('target_scope') if population else source.get('aggregate_target'),
                'aggregate_kind': actual_kind, 'source': source, 'ordered_member_ids': member_ids,
                'covariance_id': covariance_id, 'target_ids': target_ids,
                'observed_spot_count': member_count, 'independent_electrode_count': source.get('independent_electrode_count') if population else None,
                'color': '#A04A50' if population else _COLORS[{'native_observed': 0, 'covariance_subset': 3}.get(kind, 2)]}
            if kind == 'covariance_subset':
                summary_row.update(summary_scope=receipt['scope'], omitted_member_ids=receipt['omitted_member_ids'],
                                   omitted_reasons=receipt['omitted_reasons'], marker='D')
            summary_rows.append(summary_row)
            weights = source.get('weights', [])
            if weights and len(weights) != len(member_ids):
                raise ValueError('Aggregate weights require their complete ordered member basis.')
            weight_kind = 'native_weight_gls_covariance_subset' if kind == 'covariance_subset' else actual_kind
            for member, weight in zip(member_ids, weights):
                weight_rows.append({'row_kind': 'aggregate_weight', 'summary_kind': weight_kind, 'member_id': member,
                    'weight': weight, 'interpretation': 'signed_estimator_coefficient_not_sampling_fraction',
                    'covariance_id': covariance_id})
    if summary_rows:
        _forest(summary_ax, summary_rows, profile)
        for j, row in enumerate(summary_rows):
            if row['interval'] is not None:
                summary_ax.text(.02, j + .30, row['interval_label'], transform=summary_ax.get_yaxis_transform(), fontsize=profile.font_size - 1)
    else:
        _status(summary_ax, 'Target-compatible summaries not supplied.\nPopulation inference not established.', profile)
    summary_ax.set_title('C  Summaries and population status')
    rows.extend(summary_rows)
    if weight_rows:
        kinds = list(dict.fromkeys(row['summary_kind'] for row in weight_rows))
        labels = list(dict.fromkeys(tuple(row['member_id']) for row in weight_rows))
        for j, kind in enumerate(kinds):
            kind_rows = [row for row in weight_rows if row['summary_kind'] == kind]
            label, color = _WEIGHT_STYLES.get(kind, ('Equal observed weights', _COLORS[2]))
            weight_ax.plot([row['weight'] for row in kind_rows], [labels.index(tuple(row['member_id'])) + .12 * j for row in kind_rows],
                'D' if kind == 'native_weight_gls_covariance_subset' else 'o', ms=4, color=color, label=label)
        weight_ax.axvline(0, color='#777777', ls=':', lw=.7)
        weight_ax.set_yticks(range(len(labels)), [_short(row[-1]) for row in labels])
        weight_ax.set_ylim(len(labels) - .5, -.5)
        weight_ax.legend(fontsize=profile.font_size - 1, frameon=False)
    else:
        _status(weight_ax, 'Exact aggregate weights not supplied.', profile)
    weight_ax.set(title='D  Signed summary weights', xlabel='Estimator coefficient (sum = 1)')
    rows.extend(weight_rows)
    caption = (f'M3 displays {len(spot_rows)} observed spot-slope rows, including unavailable rows. '
        'Center bars are one conditional plug-in standard error; slope bars are the supplied 95% conditional plug-in intervals. '
        'Declared observed references use D c and D Σc Dᵀ on the complete ordered center basis; without a common declared observed reference convention, absolute centers are shown. '
        'Slopes are the saved native or fixed-target projections, without refitting the reference-subtracted data. '
        'Native estimated-weight target alignment remains as declared in each inference record. Observed native and equal summaries are distinct; '
        'signed weights are estimator coefficients and may be negative. Population intervals appear only when supplied as available by the hierarchy producer. '
        'Spot counts do not establish independent electrode counts; unknown reference electrodes and calibration remain unresolved.')
    for row in summary_rows:
        if row.get('summary_scope') != 'covariance_bearing_spots':
            continue
        by_reason = {}
        for member, reason in zip(row['omitted_member_ids'], row['omitted_reasons']):
            by_reason.setdefault(reason, []).append(_short(member[-1]))
        omitted = ', '.join(name for names in by_reason.values() for name in names)
        why = '; '.join(f'{", ".join(names)}: {_OMISSION_TEXT.get(reason, reason.replace("_", " "))}'
                        for reason, names in by_reason.items())
        total = row['observed_spot_count'] + len(row['omitted_member_ids'])
        caption += (f' The covariance-available GLS row pools {row["observed_spot_count"]} of {total} SPOTs and leaves out {omitted} ({why}). '
            'The interval treats this covariance-available set as fixed; that set is itself a fit outcome, so the interval does not '
            'account for how it was selected and is not an interval for the whole group. '
            'It differs from the group rows in both membership and weighting; the omitted SPOTs keep their slopes in panel B.')
    _finish(fig, profile)
    return StarkFigureAsset('M3', rid, fig, tuple(rows), caption,
        {'choice': choice, 'center_transformations': center_tables, 'center_error_bars': '1 SE conditional plug-in',
         'slope_error_bars': 'supplied 95% conditional plug-in', 'observed_spot_rows': len(spot_rows),
         'observed_available_slopes': sum(_finite(row['value']) for row in spot_rows),
         'independent_electrode_count': None, 'group': list(group)})


def _m4(package, choice, profile):
    rid, group = choice['region_id'], tuple(choice['group'])
    group_label = '' if not group else f' | {_short(group[1])} | {_short(group[2])}'
    fig = _figure(profile, f'M4 | Model and influence sensitivity\n{_short(rid)}{group_label}')
    variant_ax, lovo_ax, residual_ax, decomposition_ax = fig.subplots(2, 2).ravel()
    rows = []
    if not group:
        status = (package.get('measured_diagnostics') or {}).get('status', 'not_run')
        for ax, label in zip(fig.axes, ('A  Variant sensitivity', 'B  Leave-one-voltage-out', 'C  Trend residual', 'D  Algebraic decomposition')):
            ax.set_title(label)
            _status(ax, f'Measured diagnostics: {status}.\nRun the frozen diagnostic settings to populate this panel.', profile)
        rows.append({'row_kind': 'diagnostic_availability', 'status': status, 'reason': 'measured_refits_not_supplied'})
    else:
        slopes = _measured(package, 'slopes', rid, group)
        sensitivity = _measured(package, 'sensitivity', rid, group)
        variants = list(dict.fromkeys(row['variant_id'] for row in slopes))
        for j, row in enumerate(slopes):
            value = row.get('slope_cm1_v')
            if _finite(value):
                variant_ax.plot(value, j, 'o', ms=4, color=_COLORS[0], label='Native weights')
            else:
                variant_ax.text(.98, j, 'unavailable', transform=variant_ax.get_yaxis_transform(), ha='right', fontsize=profile.font_size - 1)
            rows.append({'row_kind': 'variant_native_projection', **row, 'interval': None,
                         'display_interpretation': 'sensitivity_points_not_confidence_intervals'})
        for row in sensitivity:
            value = row.get('comparison_slope_at_reference_weights')
            if _finite(value) and row['variant_id'] in variants:
                variant_ax.plot(value, variants.index(row['variant_id']), 's', ms=4, mfc='none', color=_COLORS[1])
            rows.append({'row_kind': 'observed_reference_sensitivity', **row, 'interval': None})
        if any(_finite(row.get('comparison_slope_at_reference_weights')) for row in sensitivity):
            variant_ax.plot([], [], 's', mfc='none', color=_COLORS[1], label='Observed reference weights')
        variant_ax.set_yticks(range(len(variants)), [_variant_label(value) for value in variants])
        variant_ax.invert_yaxis()
        variant_ax.set_ylim(len(variants) - .5, -.5)
        variant_ax.set(title='A  Sensitivity points (no CI)', xlabel='Projection slope (cm⁻¹ V⁻¹)')
        variant_ax.legend(fontsize=profile.font_size - 1, frameon=False)
        reference_variant = (package.get('measured_diagnostics') or {}).get('settings', {}).get('reference_variant')
        reference_reason = next((row.get('unavailable_reason') for row in slopes
            if row['variant_id'] == reference_variant and row.get('unavailable_reason')), None)
        lovo = [row for row in _measured(package, 'lovo', rid, group) if row['variant_id'] == reference_variant]
        scopes = list(dict.fromkeys(row['scope'] for row in lovo))
        for j, scope in enumerate(scopes):
            subset = [row for row in lovo if row['scope'] == scope and _finite(row.get('delta_slope_cm1_v'))]
            lovo_ax.plot([row['removed_potential_v'] for row in subset], [row['delta_slope_cm1_v'] for row in subset],
                'o' if j == 0 else 's', ms=4, mfc=_COLORS[j] if j == 0 else 'none', color=_COLORS[j], label='LOVO: conditional' if scope == 'conditional_centers' else 'LOVO: full refit')
        failures = sum(not _finite(row.get('delta_slope_cm1_v')) for row in lovo)
        if lovo:
            lovo_ax.axhline(0, lw=.6, ls=':', color='#777777')
            lovo_ax.legend(fontsize=profile.font_size - 1, frameon=False)
        else:
            _status(lovo_ax, 'LOVO results not supplied.', profile)
        lovo_ax.set(title='B  LOVO influence' + (f'\n{failures}/{len(lovo)} unavailable' if lovo else ''),
            xlabel='Removed potential (V)', ylabel='Δ slope (cm⁻¹ V⁻¹)')
        rows.extend({'row_kind': 'lovo', **row, 'interval': None} for row in lovo)
        maps = [row for row in _measured(package, 'maps', rid, group) if row['variant_id'] == reference_variant]
        valid = [row for row in maps if _finite(row.get('residual_cm1'))]
        if valid:
            residual_ax.plot([row['potential_v'] for row in valid], [row['residual_cm1'] for row in valid], 'o', color=_COLORS[0], ms=3.5)
            residual_ax.axhline(0, lw=.6, ls=':', color='#777777')
        else:
            reason = reference_reason or 'No finite reference residuals supplied.'
            _status(residual_ax, 'Reference residual unavailable.\n' + textwrap.fill(reason.replace('_', ' '), 38), profile)
        residual_ax.set(title='C  Reference trend residual', xlabel='Potential (V)', ylabel='Center residual (cm⁻¹)')
        rows.extend({'row_kind': 'trend_residual', **row} for row in maps)
        fields = ('center_at_reference_weights', 'weight_at_comparison_centers', 'center_at_comparison_weights', 'weight_at_reference_centers')
        legends = ('center | reference W', 'weight | comparison c', 'center | comparison W', 'weight | reference c')
        for j, (field, label) in enumerate(zip(fields, legends, strict=True)):
            valid = [(i, row[field]) for i, row in enumerate(sensitivity) if _finite(row.get(field))]
            if valid:
                decomposition_ax.plot([v for _, v in valid], [i + (j - 1.5) * .13 for i, _ in valid],
                    'o' if j < 2 else 's', mfc=_COLORS[j] if j < 2 else 'none', color=_COLORS[j], ms=3.5, label=label)
        if decomposition_ax.lines:
            decomposition_ax.axvline(0, lw=.6, ls=':', color='#777777')
            decomposition_ax.set_yticks(range(len(sensitivity)), [_variant_label(row['variant_id']) for row in sensitivity])
            decomposition_ax.invert_yaxis()
            decomposition_ax.legend(fontsize=profile.font_size - 1.5, frameon=False)
        else:
            reason = next((row.get('reason') for row in sensitivity if row.get('reason')), None) or reference_reason or 'No finite decomposition values supplied.'
            _status(decomposition_ax, 'Decomposition unavailable.\n' + textwrap.fill(reason.replace('_', ' '), 38), profile)
        decomposition_ax.set(title='D  Algebraic allocation orders', xlabel='Contribution to Δ slope (cm⁻¹ V⁻¹)')
    caption = ('M4 shows saved diagnostic point estimates and failures for one observed spot/component/sharing matrix. '
        'Native estimated weights and the observed reference-weight projection are sensitivity analyses; no sensitivity range is a CI and reference weights are not a predeclared scientific target. '
        'Conditional LOVO slices the fitted centers; full LOVO reruns the supplied spectral producer on the remaining original sharing matrix. All records at an omitted potential are removed together, and unavailable refits remain in source data. '
        'The two decompositions allocate the same slope change in different orders; the cross-term and actual maps are retained in source data. They are algebraic, not causal contributions. '
        'No potential or spot is removed from the primary fit by this figure. Linear trend adequacy, unknown δ_min, calibration and potential-effect attribution retain the producer status.')
    _finish(fig, profile)
    return StarkFigureAsset('M4', rid, fig, tuple(rows), caption, {'choice': choice, 'group': list(group), 'sensitivity_is_interval': False})


def _s2(package, choice, profile):
    binding = next(row for row in _bindings(package, choice['region_id'])
        if (row.get('full_center_covariance_id') or _digest(row['basis']['center_axis_order'])) == choice['group'][0])
    basis = binding['basis']
    axes = basis['center_axis_order']
    fig = _figure(profile, 'S2 | Full ordered center covariance')
    ax = fig.subplots()
    covariance = basis.get('matrix_covariance_cm2')
    rows = []
    if covariance is None or not basis.get('matrix_covariance_usable', True):
        _status(ax, 'Center covariance unavailable or unusable.\n' + str(basis.get('uncertainty_unavailable_reason')), profile)
        rows.append({'row_kind': 'covariance_status', 'status': 'unavailable', 'reason': basis.get('uncertainty_unavailable_reason') or 'covariance_unavailable'})
    else:
        reference_center_table(binding)
        matrix = np.asarray(covariance, dtype=float)
        sd = np.sqrt(np.maximum(np.diag(matrix), 0))
        denominator = np.outer(sd, sd)
        corr = np.divide(matrix, denominator, out=np.full_like(matrix, np.nan), where=denominator > 0)
        image = ax.imshow(np.ma.masked_invalid(corr), cmap='RdBu_r', vmin=-1, vmax=1, interpolation='none')
        fig.colorbar(image, ax=ax, label='Conditional center correlation')
        ticks = np.unique(np.linspace(0, len(axes) - 1, min(12, len(axes)), dtype=int))
        ax.set_xticks(ticks, ticks)
        ax.set_yticks(ticks, ticks)
        ax.set(xlabel='Full center axis index', ylabel='Full center axis index')
        for i, axis in enumerate(axes):
            for j, other in enumerate(axes):
                rows.append({'row_kind': 'center_covariance', 'row_index': i, 'column_index': j, 'row_axis_id': axis,
                    'column_axis_id': other, 'covariance_cm2': float(matrix[i, j]),
                    'correlation': float(corr[i, j]) if np.isfinite(corr[i, j]) else None,
                    'unavailable_reason': None if np.isfinite(corr[i, j]) else 'zero_marginal_variance',
                    'covariance_id': binding.get('full_center_covariance_id')})
    _finish(fig, profile)
    return StarkFigureAsset('S2', choice['region_id'], fig, tuple(rows),
        'Full ordered conditional center covariance and correlation, including cross-spot and cross-component terms. '
        'Indices map to complete six-field axis identities in source data. Zero marginal variance yields unavailable correlation. '
        'A covariance heatmap alone does not establish spectral identifiability; fit eligibility, rank and boundary diagnostics remain in the fit package.', {'choice': choice})


def _s3(package, choice, profile):
    rid = choice['region_id']
    matrix_id, component_id = choice['group']
    variants = [row for row in _measured(package, 'variants', rid) if row['matrix_id'] == matrix_id]
    fig = _figure(profile, 'S3 | All frozen variants and model evidence')
    ax, width_ax, eta_ax, asym_ax = fig.subplots(2, 2).ravel()
    rows = [{'row_kind': 'variant_evidence', **row} for row in variants]
    comparisons = [dict(row, matrix_id=matrix['matrix_id']) for matrix in (package.get('measured_diagnostics') or {}).get('matrices', [])
        if matrix.get('region_id') == rid and matrix['matrix_id'] == matrix_id for row in matrix.get('information_criteria', [])]
    rows.extend({'row_kind': 'information_criteria_comparison', **row} for row in comparisons)
    labels = [row['variant_id'] for row in variants]
    for i, row in enumerate(variants):
        ax.plot(int(bool(row['fit_success'])), i, 'o', color=_COLORS[0] if row['fit_success'] else _COLORS[1], ms=4)
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xticks([0, 1], ['Unavailable', 'Fit success'])
    ax.invert_yaxis()
    ax.set_title('A  Numerical fit availability')
    shapes = [row for row in _measured(package, 'shapes', rid) if row['matrix_id'] == matrix_id and row.get('component_id') == component_id]
    rows.extend({'row_kind': 'challenger_shape', **row} for row in shapes)
    for table in ('residuals', 'lovo'):
        rows.extend({'row_kind': f'all_variant_{table}', **row} for row in _measured(package, table, rid)
            if row['matrix_id'] == matrix_id and (table == 'residuals' or row.get('component_id') == component_id))
    for target_ax, field, title, unit in ((width_ax, 'fwhm_cm1', 'B  Actual challenger FWHM', 'FWHM (cm⁻¹)'),
            (eta_ax, 'eta', 'C  Actual challenger mixture', 'Pseudo-Voigt η'),
            (asym_ax, 'asymmetry_parameter', 'D  Actual challenger asymmetry', 'Model asymmetry parameter')):
        for index, variant in enumerate(labels):
            subset = [row for row in shapes if row['variant_id'] == variant and _finite(row.get(field))]
            target_ax.plot([row['potential_v'] for row in subset], [row[field] for row in subset],
                'o', ms=2.5, color=_COLORS[index % len(_COLORS)], label=str(index + 1))
        target_ax.set(title=title, xlabel='Potential (V)', ylabel=unit)
        if not shapes:
            _status(target_ax, 'Actual challenger shape values unavailable.', profile)
    ax.set_yticklabels([f'{i + 1}. {_variant_label(label)}' for i, label in enumerate(labels)])
    width_ax.legend(fontsize=profile.font_size - 1, ncols=4, frameon=False, title='Variant index')
    _finish(fig, profile)
    return StarkFigureAsset('S3', rid, fig, tuple(rows),
        f'All {len(variants)} frozen measured variant rows are retained, including numerical failures. '
        'Likelihood status and actual comparable/incomparable reasons are in source data. Different ROI or differently conditioned objectives are not pooled into one information-criterion ranking. '
        'Actual challenger FWHM, mixture and asymmetry are plotted by observed potential. Equal shared-shape values are imposed model constraints and do not establish shape stability. '
        'Native-ROI area, area bounds, component fractions and actual width definitions are retained in source rows; no residual shape or full LOVO failure row is dropped. '
        'Numerical fit success does not establish scientific validity.', {'choice': choice, 'variant_count': len(variants)})


def _s4(package, choice, profile):
    index, start = choice['group']
    evidence = package['coverage_evidence'][index]
    receipt = evidence.get('receipt') or {}
    scenarios = _coverage_scenarios(evidence)[start:start + 8]
    scope_region = _coverage_region(evidence)
    fig = _figure(profile, f'S4 | {scope_region or "Package-level"} validation evidence')
    availability_ax, coverage_ax, error_ax, status_ax = fig.subplots(2, 2).ravel()
    rows = [{'row_kind': 'validation_evidence', **evidence}]
    rows.extend({'row_kind': 'validation_scenario', 'scope': evidence.get('scope'), 'producer_id': receipt.get('producer_id'), **row} for row in scenarios)
    labels = [f'{i + start + 1}: ' + str(row.get('method') or row.get('scenario_id', 'unknown')).replace('conditional_plugin', 'conditional').replace('full_parametric_refit', 'full refit') for i, row in enumerate(scenarios)]
    for ax, fields, title in ((availability_ax, ('fit_failure_fraction', 'interval_availability'), 'A  Failure and interval availability'),
            (coverage_ax, ('conditional_coverage', 'success_and_coverage'), 'B  Coverage with known denominators')):
        for j, field in enumerate(fields):
            for i, scenario in enumerate(scenarios):
                rate = scenario.get(field) or {}
                if not isinstance(rate, Mapping) or not _finite(rate.get('value')):
                    continue
                x = rate['value']
                ax.plot(x, i + j * .14, 'o', ms=3, color=_COLORS[j], label=field if i == 0 else None)
                if _finite(rate.get('mcse')):
                    ax.errorbar(x, i + j * .14, xerr=rate['mcse'], fmt='none', color=_COLORS[j], lw=.7)
        ax.set(xlabel='Fraction (bars: 1 Monte Carlo SE)', title=title)
        ax.set_yticks(range(len(labels)), labels)
        ax.set_xlim(-.03, 1.03)
        if scenarios:
            ax.legend(fontsize=profile.font_size - 1.5, frameon=False)
        else:
            _status(ax, 'Scenario metrics not supplied.', profile)
    for j, field in enumerate(('bias', 'rmse')):
        for i, scenario in enumerate(scenarios):
            if _finite(scenario.get(field)):
                error_ax.plot(scenario[field], i + j * .14, 'o' if j == 0 else 's', ms=3, color=_COLORS[j], label=field if i == 0 else None)
    error_ax.set_yticks(range(len(labels)), labels)
    error_ax.set(title='C  Supplied estimator recovery', xlabel='Slope error (cm⁻¹ V⁻¹)')
    if scenarios:
        error_ax.legend(fontsize=profile.font_size - 1, frameon=False)
    if not error_ax.lines:
        _status(error_ax, 'Estimator recovery unavailable.\nNo finite bias or RMSE supplied.', profile)
    lines = [f'Scope: {evidence.get("scope", "unknown")}', f'Measured-run support: {evidence.get("measured_run_validation_supported", False)}',
        str(evidence.get('reason') or evidence.get('status', 'unknown')), 'Counts: trials / fits / estimates / intervals / covered']
    lines.extend(f'{i + start + 1}: ' + ' / '.join(str(row.get(key, 'unknown')) for key in ('n_trials', 'n_fit_success', 'n_estimate', 'n_interval', 'n_covered')) for i, row in enumerate(scenarios))
    _status(status_ax, '\n'.join(lines), profile)
    status_ax.set_title('D  Scope and complete trial counts')
    _finish(fig, profile)
    return StarkFigureAsset('S4', scope_region or 'package', fig, tuple(rows),
        ('Region-specific validation evidence. ' if scope_region is not None else 'Package-level validation evidence with no declared measured-region binding. ') +
        'Validation evidence is separated by its saved development/final scope. Exact receipts retain trial denominators, fit/estimate/interval availability, covered counts and Monte Carlo precision when produced. '
        'An unrelated synthetic producer or unset scientific thresholds do not validate this measured run. Missing recovery or coverage values are unavailable, never zero.',
        {'choice': choice, 'scope': evidence.get('scope'), 'validation_region_id': scope_region, 'scenario_count': len(scenarios), 'monte_carlo_error_bars': '1 MCSE; not estimator CI'})


def _s5(package, choice, profile, omissions):
    parsed = package.get('parsed_native_basis', {})
    rows = []
    for record_id, basis in parsed.items():
        rows.append({'row_kind': 'experimental_metadata', 'record_id': record_id,
            'observed_potential_v': basis.get('observed_potential_v'), 'raw_sha256': basis.get('raw_sha256'),
            'native_grid_sha256': basis.get('native_grid_sha256'), 'experimental_metadata': basis.get('experimental_metadata') or {},
            'independent_electrode_count': None})
    rows.extend({'row_kind': 'supplement_availability', **row} for row in omissions)
    fig = _figure(profile, 'S5 | Experimental metadata and evidence availability')
    ax = fig.subplots()
    known = {key: sum(row['experimental_metadata'].get(key) is not None for row in rows if row['row_kind'] == 'experimental_metadata')
        for key in ('electrode_id', 'reference_scale', 'acquisition_time', 'planned_potentials_v')}
    message = f'Observed raw records: {len(parsed)}\nIndependent electrode count: not established by rendering\n\n'
    message += '\n'.join(f'{key}: {count}/{len(parsed)} records declared' for key, count in known.items())
    message += '\n\n' + '\n'.join(f'{row["panel_id"]}: {row["status"]} - {row["reason"]}' for row in omissions)
    _status(ax, message, profile)
    _finish(fig, profile)
    return StarkFigureAsset('S5', choice['region_id'], fig, tuple(rows),
        'Observed metadata are retained exactly; missing experiment/electrode/reference/time/planned-design fields remain unknown. '
        'Folder and spot labels do not establish independent electrodes or planned missing acquisitions. Panel omissions are explicit and do not imply successful validation.', {'choice': choice})


def _s6(package, choice, profile):
    from datetime import datetime
    records = []
    for record_id, basis in package.get('parsed_native_basis', {}).items():
        stamp = (basis.get('experimental_metadata') or {}).get('acquisition_time')
        if stamp is not None:
            records.append((record_id, basis, datetime.fromisoformat(stamp.replace('Z', '+00:00'))))
    fig = _figure(profile, 'S6 | Recorded acquisition times')
    ax = fig.subplots()
    rows = []
    mixed_zones = len({stamp.tzinfo is not None for _, _, stamp in records}) > 1
    origin = None if mixed_zones else min(stamp for _, _, stamp in records)
    for record_id, basis, stamp in records:
        seconds = None if origin is None else (stamp - origin).total_seconds()
        potential = basis.get('observed_potential_v')
        if _finite(potential) and seconds is not None:
            ax.plot(seconds, potential, 'o', ms=3.5, color=_COLORS[0])
        rows.append({'row_kind': 'observed_time', 'record_id': record_id, 'elapsed_seconds': seconds,
            'potential_v': potential, 'experimental_metadata': basis.get('experimental_metadata'),
            'unavailable_reason': 'mixed_timezone_conventions' if mixed_zones else None})
    if mixed_zones:
        _status(ax, 'Timestamps mix declared and unknown timezones.\nElapsed-time comparison unavailable.', profile)
    ax.set(xlabel='Elapsed recorded time (s)', ylabel='Observed potential (V)')
    _finish(fig, profile)
    return StarkFigureAsset('S6', choice['region_id'], fig, tuple(rows),
        'Only declared actual acquisition timestamps and observed potentials are displayed. No sequence, sweep direction, reversibility or auxiliary mode is inferred from filenames or ordering. '
        'Unmeasured return sweeps and auxiliary modes are omitted.', {'choice': choice, 'origin_time': None if origin is None else origin.isoformat()})


def _omissions(choices, region_id):
    present = {row['panel_id'] for row in choices if row['region_id'] == region_id}
    reasons = {'S1': 'fit/residual atlas supplied by the companion fit renderer', 'S2': 'ordered center covariance basis not supplied',
        'S3': 'measured variant evidence not supplied', 'S4': 'validation receipts not supplied',
        'S5': 'metadata availability is displayed', 'S6': 'actual time, return sweep and auxiliary mode data not supplied'}
    return [{'panel_id': panel, 'status': 'companion_renderer' if panel == 'S1' else 'available' if panel in present else 'omitted',
        'reason': 'saved source data available' if panel in present else reason} for panel, reason in reasons.items()]


def build_stark_inference_figures(package: Mapping, *, region_id: str | None = None,
        panel_ids: Sequence[str] | None = None, asset_keys: Sequence[str] | None = None,
        reference_record_ids: Mapping[tuple, str] | None = None, profile: StarkFigureProfile | None = None,
        include_supplement: bool = True) -> tuple[StarkFigureAsset, ...]:
    """Render saved inference context using exact source rows and declared intervals."""
    profile = profile or StarkFigureProfile()
    choices = stark_inference_panel_choices(package, region_id=region_id)
    if panel_ids is not None and set(panel_ids) - {'M3', 'M4', 'S2', 'S3', 'S4', 'S5', 'S6'}:
        raise ValueError('Unknown inference panel selector.')
    if asset_keys is not None and set(asset_keys) - {row['asset_key'] for row in choices}:
        raise ValueError('Unknown inference asset selector.')
    selected = [row for row in choices if (include_supplement or row['panel_id'].startswith('M')) and
        (panel_ids is None or row['panel_id'] in panel_ids) and (asset_keys is None or row['asset_key'] in asset_keys)]
    result = []
    with MATPLOTLIB_LOCK:
        for choice in selected:
            panel = choice['panel_id']
            omissions = _omissions(choices, choice['region_id'])
            if panel == 'M3':
                asset = _m3(package, choice, profile, reference_record_ids)
            elif panel == 'M4':
                asset = _m4(package, choice, profile)
            elif panel == 'S5':
                asset = _s5(package, choice, profile, omissions)
            else:
                asset = {'S2': _s2, 'S3': _s3, 'S4': _s4, 'S6': _s6}[panel](package, choice, profile)
            metadata = {**asset.metadata, 'supplement_availability': omissions,
                'layout': 'internal_review_M1_to_M4_with_conditional_SI', 'final_manuscript_placement': 'not_declared',
                'package_content_id': (package.get('package_manifest') or {}).get('package_content_id'),
                'source_attestation': package.get('source_attestation')}
            asset = replace(asset, metadata=metadata)
            _json(asset.source_rows)
            _json(asset.metadata)
            result.append(asset)
    return tuple(result)
