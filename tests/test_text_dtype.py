"""Text columns and text ids give the same result with the text dtype of pandas 2 (object) and of pandas 3 (str).

pandas 2.3 has the text dtype of pandas 3 behind the option `future.infer_string`, so both forms run there.
"""
import numpy as np
import pandas as pd
import pytest
import xarray as xr

from brainscore_core.supported_data_standards.brainio import assemblies
from brainscore_core.supported_data_standards.brainio.assemblies import (
    NeuroidAssembly, StimulusMergeAssemblyLoader, gather_indexes)
from brainscore_core.supported_data_standards.brainio.stimuli import StimulusSet

PANDAS_3 = int(pd.__version__.split('.')[0]) >= 3
STR = pd.StringDtype(na_value=np.nan)  # the text dtype of pandas 3
DIGITS = ['10', '2', '001']


@pytest.fixture(params=['object', 'str'])
def text_form(request):
    if PANDAS_3:
        if request.param == 'object':
            pytest.skip('pandas 3 has the str form only')
        yield request.param
        return
    with pd.option_context('future.infer_string', request.param == 'str'):
        yield request.param


def _is_nan(value):
    return isinstance(value, float) and np.isnan(value)


def _load(tmp_path, text):
    (tmp_path / 'set.csv').write_text(text)
    for name in ('a.png', 'b.png', 'c.png'):
        (tmp_path / name).touch()
    return StimulusSet.from_files(tmp_path / 'set.csv', tmp_path)


def test_loaded_text_columns_have_the_object_dtype(text_form, tmp_path):
    stimuli = _load(tmp_path, 'image_id,filename,label,size\n001,a.png,dog,1\ns2,b.png,,2\n10,c.png,cat,\n')
    assert isinstance(stimuli, StimulusSet)
    assert {name: str(dtype) for name, dtype in stimuli.dtypes.items()} == {
        'image_id': 'object', 'filename': 'object', 'label': 'object', 'size': 'float64', 'stimulus_id': 'object'}
    assert stimuli['stimulus_id'].tolist() == ['001', 's2', '10']  # digits in a text column stay text
    assert list(stimuli.stimulus_paths) == ['001', 's2', '10']
    label = stimuli['label'].tolist()
    assert label[::2] == ['dog', 'cat'] and _is_nan(label[1])


def test_loaded_column_of_digits_only_is_numeric(text_form, tmp_path):
    # packaged assemblies with integer ids join on this
    stimuli = _load(tmp_path, 'stimulus_id,filename\n1,a.png\n2,b.png\n10,c.png\n')
    assert stimuli['stimulus_id'].dtype == np.int64
    assert list(stimuli.stimulus_paths) == [1, 2, 10]


def _merge(assembly_ids, stimulus_ids, label_dtype=object):
    assembly = NeuroidAssembly(np.arange(len(assembly_ids) * 2.).reshape(-1, 2), coords={
        'stimulus_id': ('presentation', assembly_ids), 'repetition': ('presentation', range(len(assembly_ids))),
        'neuroid_id': ('neuroid', ['n1', 'n2']), 'region': ('neuroid', ['V4', 'IT'])},
        dims=['presentation', 'neuroid'])
    stimuli = StimulusSet({'stimulus_id': stimulus_ids, 'label': pd.Series(['ten', None, 'one'], dtype=label_dtype),
                           'size': [10, 2, 1]})
    loader = StimulusMergeAssemblyLoader(cls=NeuroidAssembly, file_path=None)
    return assembly, loader.merge_stimulus_set_meta(assembly, stimuli)


@pytest.mark.parametrize('assembly_dtype', ['U', object])
@pytest.mark.parametrize('stimulus_dtype', [object, STR, 'string'], ids=['object', 'str', 'string'])
def test_join_on_text_ids_keeps_each_row(text_form, assembly_dtype, stimulus_dtype):
    ids = ['001', '10', '2', '10']
    assembly, merged = _merge(np.array(ids, dtype=assembly_dtype), pd.Series(DIGITS, dtype=stimulus_dtype),
                              label_dtype=stimulus_dtype)
    np.testing.assert_array_equal(merged.values, assembly.values)
    assert merged['stimulus_id'].values.tolist() == ids
    assert merged['stimulus_id'].dtype == object and merged['label'].dtype == object
    assert merged['size'].values.tolist() == [1, 10, 2, 10] and merged['size'].dtype == np.int64
    label = merged['label'].values.tolist()
    assert [label[0], label[1], label[3]] == ['one', 'ten', 'ten'] and pd.isna(label[2])


def test_join_keeps_a_row_without_a_stimulus(text_form):
    _, merged = _merge(np.array(['10', 'other']), pd.Series(DIGITS, dtype=STR), label_dtype=STR)
    assert merged['stimulus_id'].values.tolist() == ['10', 'other']
    label = merged['label'].values.tolist()
    assert label[0] == 'ten' and _is_nan(label[1])


def test_join_on_integer_ids(text_form):
    _, merged = _merge(np.array([1, 10, 2]), [10, 2, 1])
    assert merged['stimulus_id'].dtype == np.int64
    assert merged['size'].values.tolist() == [1, 10, 2]


def test_join_of_text_ids_with_integer_ids_is_refused(text_form):
    with pytest.raises(ValueError, match='merge'):
        _merge(np.array(['1', '10', '2']), [10, 2, 1])


def _join_inputs(monkeypatch, assembly_ids, stimulus_ids):
    """The dtypes of the text columns on the two sides of the join."""
    sides = []
    merge = pd.DataFrame.merge

    def spy(left, right, *args, **kwargs):
        sides.extend([left, right])
        return merge(left, right, *args, **kwargs)
    monkeypatch.setattr(pd.DataFrame, 'merge', spy)
    _merge(assembly_ids, stimulus_ids, label_dtype=STR)
    left, right = sides
    return left['stimulus_id'].dtype, right['stimulus_id'].dtype, right['label'].dtype


@pytest.mark.parametrize('assembly_dtype', ['U', object])
def test_both_sides_of_the_join_hold_object_text(text_form, monkeypatch, assembly_dtype):
    dtypes = _join_inputs(monkeypatch, np.array(['001', '10', '2'], dtype=assembly_dtype),
                          pd.Series(DIGITS, dtype=STR))
    assert dtypes == (object, object, object)


def _coordinates(assembly):
    return [(name, str(variable.dtype), repr(variable.values.tolist()))
            for name, variable in assembly.coords.variables.items()]


@pytest.mark.parametrize('values', [
    np.array(['a', 'b', 'c']), np.array(['1', '2', '10'], dtype=object), np.array(['a', None, 'c'], dtype=object),
    np.array(['a', np.nan, 'c'], dtype=object), np.array([1, 'a', 2], dtype=object),
    np.array([1, 2, 3], dtype=object), np.array([1, 2, 3]), np.array([1.5, np.nan, 3.])], ids=repr)
@pytest.mark.parametrize('with_second', [False, True])
def test_later_form_gather_does_not_depend_on_the_text_dtype(text_form, values, with_second):
    if assemblies._levels_are_coordinates():
        pytest.skip('compares with the 2022.3.0 form')
    coords = {'value': ('x', values), **({'other': ('x', [0, 1, 2])} if with_second else {})}
    plain = xr.DataArray(np.zeros(3), coords=coords, dims=['x'])
    with pd.option_context('future.infer_string', False):
        expected = _coordinates(gather_indexes(plain))
    assert _coordinates(assemblies._gather_indexes_later_form(plain)) == expected


def test_level_in_the_pandas_text_dtype_becomes_object():
    plain = xr.DataArray(np.zeros(3), coords={'label': ('x', ['1', '2', '10']), 'other': ('x', [0, 1, 2])}, dims=['x'])
    # a later xarray can hold the array of a pandas text column without a conversion
    plain.coords['label'].variable._data = pd.array(['1', None, '10'], dtype=STR)
    label = assemblies._with_level_dtypes(plain, ['label', 'other']).coords['label'].variable
    assert label.dtype == object and isinstance(label._data, np.ndarray)
    values = label.values.tolist()
    assert values[::2] == ['1', '10'] and _is_nan(values[1])
