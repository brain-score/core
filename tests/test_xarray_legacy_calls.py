"""The calls of Score reductions and time bins keep the results of the base code.

Expected values were measured on the code before the xarray repairs (core 94a6eae, xarray 2022.3.0).
"""
import numpy as np
import pytest
import xarray as xr

from brainscore_core.legacy_facade import repeat_over_time_bins
from brainscore_core.metrics import Score
from brainscore_core.supported_data_standards.brainio.assemblies import DataAssembly

REDUCTIONS = ['mean', 'sum', 'std', 'min', 'max', 'median', 'var', 'prod']


def _score():
    return Score([1., 3.], dims='x', attrs={'note': 1})


def test_score_reduce_positional_keep_attrs():
    # the fourth positional parameter of DataArray.reduce on xarray 2022.3.0 is keep_attrs
    if not _positional_keep_attrs():
        pytest.skip('keep_attrs is keyword-only on this xarray')
    assert sorted(_score().reduce(np.mean, 'x', None, True).attrs) == ['note']


@pytest.mark.parametrize('reduction', REDUCTIONS)
def test_score_reduction_follows_keep_attrs_option(reduction):
    with xr.set_options(keep_attrs=True):
        assert sorted(getattr(_score(), reduction)().attrs) == ['note']


@pytest.mark.parametrize('reduction', REDUCTIONS)
def test_score_reduction_drops_attrs_by_default(reduction):
    assert sorted(getattr(_score(), reduction)().attrs) == []


@pytest.mark.parametrize('reduction', REDUCTIONS)
def test_score_reduction_keeps_attrs_on_request(reduction):
    assert sorted(getattr(_score(), reduction)(keep_attrs=True).attrs) == ['note']


def _positional_keep_attrs():
    import inspect
    parameters = list(inspect.signature(xr.DataArray.reduce).parameters.values())
    return parameters[4].name == 'keep_attrs' and parameters[4].kind == parameters[4].POSITIONAL_OR_KEYWORD


def test_time_bins_keep_large_integers():
    result = repeat_over_time_bins(xr.DataArray(1), [(1, 2), (2 ** 63 + 1, 2 ** 63 + 2)])
    assert result.indexes['time_bin'].tolist() == [(1, 2), (2 ** 63 + 1, 2 ** 63 + 2)]
    assert [str(level.dtype) for level in result.indexes['time_bin'].levels] == ['uint64', 'uint64']
    assert str(result['time_bin_start'].values.dtype) == 'uint64'


def test_time_bins_keep_unsigned_levels():
    result = repeat_over_time_bins(xr.DataArray(1), [(0, 1), (np.uint64(2), np.uint64(3))])
    assert [str(level.dtype) for level in result.indexes['time_bin'].levels] == ['uint64', 'uint64']
    assert str(result['time_bin_start'].values.dtype) == 'uint64'


def test_time_bins_refuse_a_coordinate_with_a_level_name():
    assembly = DataAssembly([1, 2], dims='x', coords={'time_bin_start': 42})
    with pytest.raises(ValueError, match='time_bin_start'):
        repeat_over_time_bins(assembly, [(1, 2), (2, 3)])


@pytest.fixture
def later_form(monkeypatch):
    """The argument rule of the later xarray form, checked on any xarray."""
    import brainscore_core.metrics as metrics
    monkeypatch.setattr(metrics, '_levels_are_coordinates', lambda: True)
    return metrics._reduction_kwargs


@pytest.mark.parametrize('func, args, kwargs, expected', [
    ('mean', (), {}, {'keep_attrs': False}),
    ('mean', ('x',), {'keep_attrs': None}, {'keep_attrs': False}),
    ('mean', (), {'keep_attrs': True}, {'keep_attrs': True}),
    ('mean', (), {'keep_attrs': False}, {'keep_attrs': False}),
    ('reduce', (np.mean, 'x'), {}, {'keep_attrs': False}),
    ('reduce', (np.mean,), {'keep_attrs': True}, {'keep_attrs': True}),
])
def test_later_form_gives_keep_attrs_only_when_absent(later_form, func, args, kwargs, expected):
    assert later_form(func, args, kwargs) == expected


def test_later_form_keeps_a_positional_keep_attrs(later_form):
    if not _positional_keep_attrs():
        pytest.skip('keep_attrs is keyword-only on this xarray')
    assert later_form('reduce', (np.mean, 'x', None, True), {}) == {}


def test_later_form_follows_the_keep_attrs_option(later_form):
    with xr.set_options(keep_attrs=True):
        assert later_form('mean', (), {}) == {}


def test_later_form_time_bins_refuse_a_coordinate_with_a_level_name(monkeypatch):
    from brainscore_core.supported_data_standards.brainio import assemblies
    monkeypatch.setattr(assemblies, '_levels_are_coordinates', lambda: True)
    assembly = DataAssembly([1, 2], dims='x', coords={'time_bin_start': 42})
    with pytest.raises(ValueError, match='time_bin_start'):
        repeat_over_time_bins(assembly, [(1, 2), (2, 3)])


def _plain_inputs():
    import pandas as pd
    yield xr.DataArray(np.zeros((2, 2)), coords={'stimulus_id': ('presentation', ['a', 'b']),
                                                 'repetition': ('presentation', [0, 1]),
                                                 'neuroid_id': ('neuroid', ['n1', 'n2'])}, dims=['presentation', 'neuroid'])
    yield xr.DataArray([1, 2, 3], coords={'y': ('x', [10, 20, 30])}, dims=['x'])
    yield xr.DataArray([1, 2, 3], coords={'x': [10, 20, 30], 'label': ('x', ['a', 'b', 'c'])}, dims=['x'])
    yield xr.DataArray(np.ones((2, 1)), coords={
        'presentation': pd.MultiIndex.from_arrays([['s1', 's2']], names=['stimulus_id']),
        'neuroid_id': ('neuroid', ['n1'])}, dims=['presentation', 'neuroid'])
    yield xr.DataArray([1., 2.], coords={'x': ('x', [0, 1]), 'model': 'm', 'u': ('x', np.array([1, 2], 'uint8'))},
                       dims=['x'])
    # object coordinates, as multi_dim_apply builds them: 2022.3.0 gives a level the dtype of its values
    for values in ([0, 1, 0], [1, None, 2], [True, False, True], [1.5, 2, 3], [1, 'a', 2], ['a', 'b', 'c']):
        yield xr.DataArray(np.zeros(3), coords={'object_values': ('x', np.array(values, dtype=object)),
                                                'other': ('x', [0, 1, 2])}, dims=['x'])
    yield xr.DataArray(np.zeros(3), coords={'object_values': ('x', np.array([0, 1, 2], dtype=object))}, dims=['x'])


def _form(assembly):
    return [(name, str(variable.dtype), variable.dims, repr(variable.values.tolist()))  # repr: nan equals nan
            for name, variable in assembly.coords.variables.items()], \
        {name: list(index.names) for name, index in assembly.indexes.items()}


@pytest.mark.parametrize('index', range(len(list(_plain_inputs()))))
def test_later_form_gather_gives_the_base_result(index):
    from brainscore_core.supported_data_standards.brainio.assemblies import (
        _gather_indexes_later_form, gather_indexes, _levels_are_coordinates)
    if _levels_are_coordinates():
        pytest.skip('compares with the 2022.3.0 form')
    plain = list(_plain_inputs())[index]
    assert _form(_gather_indexes_later_form(plain)) == _form(gather_indexes(plain))


def _reset_form(assembly):
    return [(name, str(variable.dtype), variable.dims, variable.values.tolist(), dict(variable.attrs))
            for name, variable in assembly.coords.variables.items()], list(assembly.indexes), dict(assembly.attrs)


@pytest.mark.parametrize('index', range(5))
def test_later_form_reset_gives_the_base_result(index):
    from brainscore_core.supported_data_standards.brainio.assemblies import (
        _without_indexes, _levels_are_coordinates)
    if _levels_are_coordinates():
        pytest.skip('compares with the 2022.3.0 form')
    assembly = DataAssembly(list(_plain_inputs())[index])
    assembly.attrs['identifier'] = 'pin'
    for dim in assembly.dims:
        if dim in assembly.indexes:
            assembly[dim].attrs['note'] = dim
    assert _reset_form(_without_indexes(assembly)) == _reset_form(assembly.reset_index(list(assembly.indexes)))


@pytest.mark.parametrize('dims, refused', [(('w',), False), (('x',), True), ((), True), (('w', 'x'), True)])
def test_later_form_refuses_a_coordinate_named_as_another_dimension(dims, refused):
    from types import SimpleNamespace
    from brainscore_core.supported_data_standards.brainio.assemblies import _refuse_dimension_names
    assembly = SimpleNamespace(dims=('w', 'x'), coords=SimpleNamespace(variables={'w': SimpleNamespace(dims=dims)}))
    if refused:
        with pytest.raises(ValueError, match="'w'"):
            _refuse_dimension_names(assembly)
    else:
        _refuse_dimension_names(assembly)


def test_score_sel_takes_a_series_of_indexers():
    """Score.sel gives what plain DataArray.sel gives for a Series of indexers."""
    import pandas as pd
    from brainscore_core.supported_data_standards.brainio.assemblies import _levels_are_coordinates
    indexers = pd.Series({'x': 1})
    score = Score([1, 2], dims='x', coords={'x': [0, 1]})
    if _levels_are_coordinates():
        # Later xarray itself refuses a Series: either_dict_or_kwargs compares the indexers with {}, which gives a
        # Series of truth values. Score.sel passes the same error on, and its later-form step runs for a mapping.
        with pytest.raises(ValueError, match='truth value of a Series'):
            xr.DataArray(score).sel(indexers)
        with pytest.raises(ValueError, match='truth value of a Series'):
            score.sel(indexers)
        indexers = indexers.to_dict()
    result = score.sel(indexers)
    assert type(result) is Score and result.item() == 2 and result['x'].item() == 1


def _coordinates(assembly):
    return list(assembly.dims), [(name, variable.dims, repr(variable.values.tolist()))
                                 for name, variable in assembly.coords.variables.items()]


def _levels_ab():
    return Score([1, 2, 3], dims='x', coords={'a': ('x', [0, 0, 1]), 'b': ('x', [0, 1, 2])})


def _levels_abc():
    return Score(np.arange(4.), dims='x', coords={'a': ('x', [0, 0, 1, 1]), 'b': ('x', [0, 1, 0, 1]),
                                                  'c': ('x', [5, 6, 7, 8])})


@pytest.mark.parametrize('source, selection, fixed', [
    (_levels_ab, dict(a=0), dict(a=0)),
    (_levels_ab, dict(x={'a': 0}), dict(a=0)),
    (_levels_ab, dict(a=0, b=1), dict(a=0, b=1)),
    (_levels_ab, dict(x=(0, 1)), dict(a=0, b=1)),
    (_levels_ab, dict(x={'a': 0, 'b': 1}), dict(a=0, b=1)),
    (_levels_abc, dict(a=0), dict(a=0)),
    (_levels_abc, dict(a=0, b=1), dict(a=0, b=1)),
    (_levels_abc, dict(a=0, b=1, c=6), dict(a=0, b=1, c=6)),
])
@pytest.mark.parametrize('tuple_kept', [True, False])
def test_later_form_selection_gives_the_pin_result(monkeypatch, source, selection, fixed, tuple_kept):
    from brainscore_core.supported_data_standards.brainio import assemblies
    if assemblies._levels_are_coordinates():
        pytest.skip('builds the later form from the 2022.3.0 result')
    source = source()
    pin = xr.DataArray(source).sel(**selection)
    # the form of later xarray: each fixed level stays as a scalar coordinate; a full selection may also lose the
    # scalar tuple of the dimension
    later = pin.assign_coords(**fixed)
    if not tuple_kept and 'x' in later.coords and not later['x'].dims:
        later = later.drop_vars('x')
    monkeypatch.setattr(assemblies, '_levels_are_coordinates', lambda: True)
    assert _coordinates(assemblies._drop_selected_levels(source, later)) == _coordinates(pin)


@pytest.mark.parametrize('flags, dims, expected', [
    ((True, True, False, True), None, ['model']),
    ((False, False, False, True), None, []),
    ((False, False, True, True), None, ['presentation', 'neuroid']),
    ((True, True, True, True), None, ['model', 'presentation', 'neuroid']),
    ((True, True, False, True), ('presentation',), []),
])
def test_later_form_walk_called_on_the_pin(flags, dims, expected):
    from brainscore_core.supported_data_standards.brainio.assemblies import (
        NeuroidAssembly, get_metadata_after_2022_06, _levels_are_coordinates)
    if _levels_are_coordinates():
        pytest.skip('the values of the base on xarray 2022.3.0')
    assembly = NeuroidAssembly(np.zeros((2, 2)), coords={
        'stimulus_id': ('presentation', ['a', 'b']), 'repetition': ('presentation', [0, 1]),
        'neuroid_id': ('neuroid', ['n1', 'n2']), 'region': ('neuroid', ['IT', 'V4']), 'model': 'm'},
        dims=['presentation', 'neuroid'])
    kwargs = dict(zip(['include_coords', 'include_indexes', 'include_multi_indexes', 'include_levels'], flags))
    assert list(get_metadata_after_2022_06(assembly, dims=dims, names_only=True, **kwargs)) == expected
