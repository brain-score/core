"""Pin tests: the results of the assembly operations, frozen on xarray 2022.3.0.

The expected values are in ``xarray_pins.json`` beside this file. They were made on xarray 2022.3.0
(numpy 1.26, pandas 2.3) with ``python tests/test_xarray_pins.py --write``. On a later xarray these
tests show each place where a result differs from the frozen one.

Each case is described in one form for each xarray: the class, the dimensions, the index names of each
dimension, the coordinates and levels as ``walk_coords`` gives them (name, dtype, values, attributes), in
their order within each dimension, the data with its dtype, and the attributes. The order of all coordinates
across the dimensions (``list(coords)`` order, which tests in unified compare between two paths) and the
variable order of written files are pinned separately, with the differences of later xarray stated. Text
values are compared, not their dtype (object on 2022.3.0, unicode later). Floats are stored as hex text, so
that a comparison is bit for bit.
"""
import json
import pickle
import sys
from pathlib import Path

import netCDF4
import numpy as np
import pandas as pd
import pytest
import xarray as xr

from brainscore_core.metrics import Score
from brainscore_core.supported_data_standards.brainio.assemblies import (
    BehavioralAssembly, DataAssembly, NeuroidAssembly, PropertyAssembly, SpikeTimesAssembly, MetadataAssembly,
    merge_data_arrays, walk_coords)
from brainscore_core.supported_data_standards.brainio.packaging import write_netcdf
from brainscore_core.supported_data_standards.brainio.transform import subset

PINS_PATH = Path(__file__).parent / 'xarray_pins.json'
BRAINIO_FILES = Path(__file__).parent.parent / 'brainscore_core' / 'supported_data_standards' / 'brainio' / 'tests' / 'files'


# ---------------------------------------------------------------- description, the same form on each xarray

def _plain(value):
    """A value as JSON text: floats as hex text (bit for bit), text without its dtype."""
    if isinstance(value, np.ndarray):
        return [_plain(item) for item in value.tolist()] if value.ndim else _plain(value.item())
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if isinstance(value, np.generic):
        return _plain(value.item())
    if isinstance(value, float):
        return float(value).hex()
    if isinstance(value, (str, bool, int)) or value is None:
        return value
    return str(value)


def _index_names(assembly):
    """The index names of each dimension; ``None`` for a dimension without an index of its own name."""
    return {dim: (list(assembly.indexes[dim].names) if dim in assembly.indexes else None)
            for dim in assembly.dims}


def _dtype(values):
    values = np.asarray(values)
    return 'text or object' if values.dtype.kind in 'OUS' else str(values.dtype)


def _attrs(attrs):
    """Attribute values; an assembly or table as its class name."""
    return {str(key): (type(value).__name__ if isinstance(value, (xr.DataArray, pd.DataFrame)) else _plain(value))
            for key, value in attrs.items()}


def _by_dimensions(entries):
    """Entries ``(dims, item)`` grouped by their dimensions, in their order within each group."""
    groups = {}
    for dims, item in entries:
        groups.setdefault(','.join(map(str, dims)), []).append(item)
    return groups


def describe(assembly):
    return {
        'class': type(assembly).__name__,
        'dims': list(assembly.dims),
        'index_names': _index_names(assembly),
        'coords': _by_dimensions(
            (dims, [name, _dtype(values), _plain(np.asarray(values)), _attrs(assembly.coords[name].attrs)])
            for name, dims, values in walk_coords(assembly)),
        'data': _plain(np.asarray(assembly.values)),
        'data_dtype': str(assembly.dtype),
        'attrs': _attrs(assembly.attrs),
    }


def coordinate_order(assembly):
    """The names of all coordinates and levels in their order across all dimensions."""
    return [name for name, _, _ in walk_coords(assembly)]


def file_order(path):
    with netCDF4.Dataset(path) as dataset:
        return list(dataset.variables)


def file_variables(path, values=True):
    """The variables of a netCDF file, grouped by their dimensions, in file order within each group: name,
    dtype, values (``None`` without ``values``) and attributes. The ``coordinates`` attribute is a set of names; its words are sorted.

    Read with netCDF4 itself: ``xr.open_dataset`` would share, and then close, the file handle of a lazy load.
    """
    def attributes(variable):
        values = {key: _plain(variable.getncattr(key)) for key in variable.ncattrs()}
        if 'coordinates' in values:
            values['coordinates'] = ' '.join(sorted(values['coordinates'].split()))
        return values

    with netCDF4.Dataset(path) as dataset:
        return _by_dimensions(
            (variable.dimensions, [name, _dtype(variable[:]), _plain(np.asarray(variable[:])) if values else None,
                                   attributes(variable)])
            for name, variable in dataset.variables.items())


# ---------------------------------------------------------------- inputs

def neuroids():
    """Two dimensions with a MultiIndex each; ``stimulus_id`` repeats (two repetitions)."""
    return NeuroidAssembly(np.arange(24.).reshape(6, 4) / 3, coords={
        'stimulus_id': ('presentation', ['a', 'a', 'b', 'b', 'c', 'c']),
        'repetition': ('presentation', [0, 1, 0, 1, 0, 1]),
        'object_name': ('presentation', ['x', 'x', 'y', 'y', 'x', 'x']),
        'neuroid_id': ('neuroid', ['n1', 'n2', 'n3', 'n4']),
        'region': ('neuroid', ['IT', 'IT', 'V4', 'V4'])}, dims=['presentation', 'neuroid'])


def two_levels():
    return NeuroidAssembly(np.arange(24.).reshape(6, 4) / 7, coords={
        'stimulus_id': ('presentation', ['a', 'a', 'b', 'b', 'c', 'c']),
        'repetition': ('presentation', [0, 1, 0, 1, 0, 1]),
        'neuroid_id': ('neuroid', ['n1', 'n2', 'n3', 'n4']),
        'region': ('neuroid', ['IT', 'IT', 'V4', 'V4'])}, dims=['presentation', 'neuroid'])


def stimulus_set():
    return pd.DataFrame({'stimulus_id': ['a', 'b', 'c'], 'filename': ['a.png', 'b.png', 'c.png'],
                         'object_name': ['x', 'y', 'x'], 'size_degrees': [8, 8, 4]})


def score_with_raw():
    score = Score([.5, .25], coords={'region': ['IT', 'V4']}, dims=['region'])
    score.attrs['raw'] = two_levels()
    score.attrs['ceiling'] = Score(.75)
    score.attrs['description'] = 'pin'
    return score


# ---------------------------------------------------------------- cases

def _construction():
    yield 'construct/two_multiindexes', neuroids()
    yield 'construct/one_coordinate', DataAssembly([1, 2, 3], coords={'y': ('x', [10, 20, 30])}, dims=['x'])
    yield 'construct/text_one_coordinate', DataAssembly([1., 2.], coords={'stimulus_id': ('presentation', ['s1', 's2'])},
                                                         dims=['presentation'])
    yield 'construct/dimension_coordinate_and_coordinate', DataAssembly(
        [1, 2, 3], coords={'x': [10, 20, 30], 'label': ('x', ['a', 'b', 'c'])}, dims=['x'])
    yield 'construct/one_level_multiindex', NeuroidAssembly(
        np.ones((2, 1)), coords={'presentation': pd.MultiIndex.from_arrays([['s1', 's2']], names=['stimulus_id']),
                                 'neuroid_id': ('neuroid', ['n1'])}, dims=['presentation', 'neuroid'])
    yield 'construct/scalar_coordinate', DataAssembly([1., 2.], coords={'x': ('x', [0, 1]), 'model': 'm'}, dims=['x'])
    yield 'construct/from_assembly', BehavioralAssembly(neuroids())
    yield 'construct/object_numbers', NeuroidAssembly(np.zeros((2, 1)), coords={
        'stimulus_id': ('presentation', ['a', 'b']), 'repetition': ('presentation', np.array([0, 1], dtype=object)),
        'neuroid_id': ('neuroid', ['n1'])}, dims=['presentation', 'neuroid'])
    yield 'construct/object_numbers_one_coordinate', DataAssembly(
        [1., 2.], coords={'repetition': ('x', np.array([0, 1], dtype=object))}, dims=['x'])


def _selection():
    a, b = neuroids(), two_levels()
    yield 'sel/level_two_levels', b.sel(region='IT')
    yield 'sel/level_three_levels', a.sel(stimulus_id='a')
    yield 'sel/two_levels_of_three', a.sel(stimulus_id='a', repetition=0)
    yield 'sel/dimension_coordinate', DataAssembly([1., 2.], coords={'x': [10, 20]}, dims=['x']).sel(x=20)
    yield 'isel/list', a.isel(presentation=[0, 2, 4])
    yield 'isel/scalar', a.isel(neuroid=1)
    reset = xr.DataArray(a).reset_index('presentation')
    yield 'reset_then_set/presentation', NeuroidAssembly(
        reset.set_index(presentation=['object_name', 'stimulus_id', 'repetition']))
    yield 'multisel/level_two_levels', b.multisel(region='IT')
    yield 'multisel/level_three_levels', a.multisel(stimulus_id='a')
    yield 'multisel/two_dimensions', a.multisel(stimulus_id='b', region='V4')
    target = a.isel(presentation=[4, 0], neuroid=[3])
    yield 'subset/two_dimensions', subset(a, target)
    yield 'subset/one_level', subset(a, target, subset_dims=['neuroid_id'], dims_must_match=False)


def _repeated_dimension():
    rdm = DataAssembly(np.arange(9.).reshape(3, 3) / 9, coords={
        'stimulus_id': ('presentation', ['a', 'b', 'c']), 'object_name': ('presentation', ['x', 'y', 'x'])},
        dims=['presentation', 'presentation'])
    yield 'repeated_dimension/construct', rdm
    target = DataAssembly([0., 0.], coords={'stimulus_id': ('presentation', ['c', 'a']),
                                            'object_name': ('presentation', ['x', 'x'])}, dims=['presentation'])
    yield 'repeated_dimension/subset', subset(rdm, target, subset_dims=['presentation'])


def _grouping():
    a = neuroids()
    yield 'multi_groupby/two_coordinates_mean', a.multi_groupby(['object_name', 'stimulus_id']).mean('presentation')
    yield 'multi_groupby/one_coordinate_mean', a.multi_groupby(['stimulus_id']).mean('presentation')
    yield 'groupby/level_mean', a.groupby('region').mean('neuroid')
    yield 'groupby/level_one_group', a.isel(neuroid=[0, 1]).groupby('region').mean('neuroid')
    yield 'multi_dim_apply/mean', a.multi_dim_apply(['stimulus_id', 'region'], lambda values, **_: values.mean())


def _combination():
    a = two_levels()
    left, right = a.isel(neuroid=[0, 1]), a.isel(neuroid=[2, 3])
    yield 'merge_data_arrays/neuroid_halves', merge_data_arrays([right, left])
    yield 'concat/presentation', xr.concat([a.isel(presentation=[4, 5]), a.isel(presentation=[0, 1])],
                                           dim='presentation')
    yield 'concat/neuroid', xr.concat([right, left], dim='neuroid')


def _facade():
    from brainscore_core.assembly_builder import concat_neuroid_assemblies
    from brainscore_core.legacy_facade import repeat_over_time_bins
    a = two_levels()
    yield 'repeat_over_time_bins/two_bins', repeat_over_time_bins(a, [(70, 170), (170, 270)])
    yield 'concat_neuroid_assemblies/xarray', concat_neuroid_assemblies(
        [a.isel(neuroid=[2, 3]), a.isel(neuroid=[0, 1])], strategy='xarray')


def _edge_cases():
    a = neuroids()
    yield 'edge/repeated_value_sel', a.sel(stimulus_id='b')
    yield 'edge/level_named_as_own_dimension', DataAssembly(
        [1, 2], coords={'x': ('x', [1, 2]), 'y': ('x', [3, 4])}, dims=['x'])
    yield 'edge/empty_selection', a.isel(presentation=[])


CASES = [_construction, _selection, _repeated_dimension, _grouping, _combination, _facade, _edge_cases]


def all_descriptions():
    return {name: describe(result) for cases in CASES for name, result in cases()}


def all_orders():
    return {name: coordinate_order(result) for cases in CASES for name, result in cases()}


def _round_trip(tmp_path):
    """Write each assembly with ``write_netcdf`` and load it with the loader of its class."""
    stimuli = stimulus_set()
    results = {}
    cases = {
        'neuroid_merge_loader': (NeuroidAssembly, two_levels().isel(presentation=[0, 2, 4])),
        'property_reference_loader': (PropertyAssembly, PropertyAssembly(
            [.5, .25, .75], coords={'neuroid_id': ('neuroid', ['n1', 'n2', 'n3']),
                                    'region': ('neuroid', ['V1', 'V1', 'V2'])}, dims=['neuroid'])),
        'one_index_dimension': (DataAssembly, DataAssembly(
            [[1., 2.], [3., 4.]], coords={'stimulus_id': ('presentation', ['a', 'b']),
                                          'repetition': ('presentation', [0, 0]),
                                          'x': [10, 20]}, dims=['presentation', 'x'])),
        'index_and_coordinate_dimension': (DataAssembly, DataAssembly(
            [[1., 2.], [3., 4.]], coords={'stimulus_id': ('presentation', ['a', 'b']),
                                          'repetition': ('presentation', [0, 0]),
                                          'x': [10, 20], 'label': ('x', ['p', 'q'])}, dims=['presentation', 'x'])),
    }
    for name, (cls, assembly) in cases.items():
        path = tmp_path / f'{name}.nc'
        write_netcdf(assembly, path)
        written = file_order(path)  # before the lazy load, which holds the file open
        loaded = cls.from_files(path, stimulus_set_identifier='pins', stimulus_set=stimuli)
        results[name] = {'file': file_variables(path), 'loaded': describe(loaded),
                         'attrs': sorted(key for key in loaded.attrs),
                         'order': {'file': written, 'loaded': coordinate_order(loaded)}}
    spikes = SpikeTimesAssembly([1., 2., 3.], coords={'stimulus_id': ('event', ['a', 'b', 'c']),
                                                      'neuroid_id': ('event', ['n1', 'n1', 'n2'])}, dims=['event'])
    meta = MetadataAssembly([5., 6.], coords={'stimulus_id': ('event', ['a', 'b']),
                                              'stim_on_time_ms': ('event', [100, 100])}, dims=['event'])
    path = tmp_path / 'spikes.nc'
    write_netcdf(spikes, path)
    write_netcdf(meta, path, append=True, group='trials')
    written = file_order(path)
    loaded = SpikeTimesAssembly.from_files(path, stimulus_set_identifier='pins', stimulus_set=stimuli)
    results['spikes_group_loader'] = {'file': file_variables(path), 'loaded': describe(loaded),
                                      'group': describe(loaded.attrs['trials']),
                                      'attrs': sorted(key for key in loaded.attrs),
                                      'order': {'file': written, 'loaded': coordinate_order(loaded)}}
    return results


def _committed_files():
    """The three netCDF files committed with the brainio tests, as each loader reads them."""
    results = {}
    for path in sorted(BRAINIO_FILES.glob('*.nc')):
        cls = SpikeTimesAssembly if 'extras' in path.name else DataAssembly
        loaded = cls.from_files(path)
        results[path.name] = {'file': file_variables(path, values=False), 'class': type(loaded).__name__,
                              'dims': list(loaded.dims), 'index_names': _index_names(loaded),
                              'coord_names': _by_dimensions((dims, name) for name, dims, _ in walk_coords(loaded)),
                              'groups': sorted(key for key, value in loaded.attrs.items()
                                               if isinstance(value, DataAssembly))}
    return results


def _scores():
    score = score_with_raw()
    multi = Score([[.5, .25], [.4, .2]], coords={'aggregation': ['center', 'error'], 'region': ['IT', 'V4'],
                                                 'layer': ('region', ['l1', 'l2'])}, dims=['aggregation', 'region'])
    merged = Score.merge(Score([.5], coords={'region': ['IT']}, dims=['region']),
                         Score([.25], coords={'region': ['V4']}, dims=['region']))
    return {
        'attrs/mean': sorted(score.mean('region').attrs),
        'attrs/sel': sorted(score.sel(region='IT').attrs),
        'attrs/sel_raw': describe(score.sel(region='IT').attrs['raw']),
        'class/mean': type(score.mean('region')).__name__,
        'class/division': type(score / 2).__name__,
        'sel/level': describe(multi.sel(layer='l1')),
        'sel/dimension_coordinate': describe(score.sel(region='V4')),
        'merge': describe(merged),
    }


def _score_division_attrs():
    return sorted((score_with_raw() / 2).attrs)


# ---------------------------------------------------------------- tests

@pytest.fixture(scope='module')
def pins():
    return json.loads(PINS_PATH.read_text())


def _case_names():
    return [name for cases in CASES for name, _ in cases()]


@pytest.fixture(scope='module')
def descriptions():
    return all_descriptions()


@pytest.fixture(scope='module')
def orders():
    return all_orders()


def _later():
    from brainscore_core.supported_data_standards.brainio.assemblies import _levels_are_coordinates
    return _levels_are_coordinates()


# Later xarray keeps a MultiIndex level that plain sel or isel fixes to one value as a scalar coordinate;
# xarray 2022.3.0 removed it (sel) or kept only the tuple of the MultiIndex (isel). Core repairs this in multisel
# and Score.sel; the callers of plain sel and isel repair their own sites. On later xarray these cases must hold
# exactly these extra scalar levels (so that a repair shows) and equal the pin in all other fields.
LATER_EXTRA_SCALARS = {
    'sel/level_two_levels': ['region'],
    'sel/level_three_levels': ['stimulus_id'],
    'sel/two_levels_of_three': ['repetition', 'stimulus_id'],
    'isel/scalar': ['neuroid_id', 'region'],
    'edge/repeated_value_sel': ['stimulus_id'],
}


def _without_later_scalars(description, name):
    extra = LATER_EXTRA_SCALARS.get(name)
    if not extra or not _later():
        return description
    scalars = description['coords'].get('', [])
    assert sorted(entry[0] for entry in scalars if entry[0] in extra) == extra, \
        f'{name}: later xarray no longer keeps {extra}; remove the case from LATER_EXTRA_SCALARS'
    coords = {dims: entries for dims, entries in description['coords'].items() if dims != ''}
    rest = [entry for entry in scalars if entry[0] not in extra]
    if rest:
        coords[''] = rest
    return {**description, 'coords': coords}


@pytest.mark.parametrize('name', _case_names())
def test_operation(pins, descriptions, name):
    assert _without_later_scalars(descriptions[name], name) == pins['operations'][name]


# The order across dimensions on later xarray, where it is not the order of 2022.3.0: merge puts the
# coordinates of the dimensions in the order of the inputs, where 2022.3.0 put the aligned (reindexed) ones first.
LATER_ORDER = {'merge_data_arrays/neuroid_halves': ['stimulus_id', 'repetition', 'neuroid_id', 'region']}


@pytest.mark.parametrize('name', _case_names())
def test_coordinate_order(pins, orders, name):
    expected, order = pins['coordinate_order'][name], orders[name]
    if _later():
        order = [entry for entry in order if entry not in LATER_EXTRA_SCALARS.get(name, ())]
        if name in LATER_ORDER:
            assert LATER_ORDER[name] != expected
            expected = LATER_ORDER[name]
    assert order == expected


def _whole_blocks(order, groups):
    """``order`` holds the names of each group, as one block, in the order of the group."""
    blocks = [[entry[0] for entry in entries] for entries in groups.values()]
    assert sorted(order) == sorted(name for block in blocks for name in block)
    for block in blocks:
        start = order.index(block[0])
        assert order[start:start + len(block)] == block


# On later xarray, reset_index gives the levels in the order of its index dictionary, so a written file may hold
# the blocks of its dimensions in another order. The names, and the order within each block, stay.
LATER_FILE_BLOCKS = {'index_and_coordinate_dimension'}


def test_round_trip_order(pins, tmp_path):
    actual = {name: result['order'] for name, result in _round_trip(tmp_path).items()}
    expected = pins['round_trip_order']
    if _later():
        for name in LATER_FILE_BLOCKS:
            _whole_blocks(actual[name]['file'], pins['round_trip'][name]['file'])
            _whole_blocks(actual[name]['loaded'], pins['round_trip'][name]['loaded']['coords'])
            actual[name] = expected[name]
    assert actual == expected


def test_later_checks_accept_only_the_stated_difference(monkeypatch, pins):
    """The later-form checks, on descriptions made in the later form from the frozen ones."""
    from brainscore_core.supported_data_standards.brainio import assemblies
    monkeypatch.setattr(assemblies, '_levels_are_coordinates', lambda: True)
    for name, extra in LATER_EXTRA_SCALARS.items():
        pin = pins['operations'][name]
        later = json.loads(json.dumps(pin))
        later['coords'].setdefault('', []).extend([level, 'text or object', 'v', {}] for level in extra)
        assert _without_later_scalars(later, name) == pin
        with pytest.raises(AssertionError):  # a repair in the callers shows
            _without_later_scalars(pin, name)
        later['data_dtype'] = 'float32'
        assert _without_later_scalars(later, name) != pin
    groups = pins['round_trip']['index_and_coordinate_dimension']['file']
    _whole_blocks(['stimulus_id', 'repetition', 'x_level_0', 'label', 'data'], groups)
    with pytest.raises(AssertionError):
        _whole_blocks(['stimulus_id', 'x_level_0', 'repetition', 'label', 'data'], groups)
    with pytest.raises(AssertionError):
        _whole_blocks(['repetition', 'stimulus_id', 'x_level_0', 'label', 'data'], groups)


def test_no_case_without_pin(pins):
    assert sorted(pins['operations']) == sorted(_case_names())


def test_round_trip(pins, tmp_path):
    actual = {name: {key: value for key, value in result.items() if key != 'order'}
              for name, result in _round_trip(tmp_path).items()}
    assert actual == pins['round_trip']


def test_committed_files(pins):
    assert _committed_files() == pins['committed_files']


def test_scores(pins):
    assert _scores() == pins['scores']


def _binary_operations_keep_attrs():
    return bool((xr.DataArray([1.], attrs={'pin': 1}) / 2).attrs)


@pytest.mark.xfail(condition=_binary_operations_keep_attrs(), strict=True,
                   reason='owner decision 2026-12-20: binary operations take the new attribute default of xarray')
def test_score_division_attrs(pins):
    assert _score_division_attrs() == pins['score_division_attrs']


def test_subclass_survives_pickle():
    assembly = neuroids()
    loaded = pickle.loads(pickle.dumps(assembly))
    assert describe(loaded) == describe(assembly)


ERROR_CASES = {
    'level_named_as_other_dimension': lambda: DataAssembly(
        [[1, 2]], coords={'w': ('x', [1, 2]), 'y': ('x', [3, 4]), 'q': ('w', [0])}, dims=['w', 'x']),
    # groupby on an empty selection raises on each xarray, with another text; only the type is compared
    'groupby_empty': lambda: neuroids().isel(presentation=[]).groupby('stimulus_id').mean('presentation'),
    'multi_groupby_empty': lambda: neuroids().isel(presentation=[]).multi_groupby(
        ['stimulus_id', 'repetition']).mean('presentation'),
}


def _error_type(operation):
    try:
        operation()
    except Exception as error:
        return type(error).__name__
    return None


@pytest.mark.parametrize('name', sorted(ERROR_CASES))
def test_error_type(pins, name):
    assert _error_type(ERROR_CASES[name]) == pins['errors'][name]


if __name__ == '__main__' and sys.argv[1:] == ['--write']:
    import tempfile
    with tempfile.TemporaryDirectory() as folder:
        trips = _round_trip(Path(folder))
        frozen = {
            'versions': {'xarray': xr.__version__, 'numpy': np.__version__, 'pandas': pd.__version__},
            'operations': all_descriptions(),
            'round_trip': {name: {key: value for key, value in result.items() if key != 'order'}
                           for name, result in trips.items()},
            'round_trip_order': {name: result['order'] for name, result in trips.items()},
            'coordinate_order': all_orders(),
            'committed_files': _committed_files(),
            'scores': _scores(),
            'score_division_attrs': _score_division_attrs(),
            'errors': {name: _error_type(operation) for name, operation in ERROR_CASES.items()},
        }
    PINS_PATH.write_text(json.dumps(frozen, indent=1, sort_keys=True) + '\n')
