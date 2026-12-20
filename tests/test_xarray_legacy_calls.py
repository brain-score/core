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
