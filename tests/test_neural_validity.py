"""The validity of a neural response (Contract Rules 6.1, 6.2): one check in the channel catalog, run by
``Session.respond`` for every subject, through ``participate`` and through the legacy facade."""
import tracemalloc

import numpy as np
import pandas as pd
import pytest

from brainscore_core.contract import Subject
from brainscore_core.legacy_facade import LegacyBenchmarkFacade
from brainscore_core.streaming import StreamEvent
from brainscore_core.streaming_helpers import neural_response
from brainscore_core.supported_data_standards.brainio.assemblies import NeuroidAssembly
from brainscore_core.supported_data_standards.brainio.stimuli import StimulusSet


def _stimuli(n=3):
    stimuli = StimulusSet(pd.DataFrame({'stimulus_id': [f's{i}' for i in range(n)],
                                        'image_path': [f'/tmp/s{i}.png' for i in range(n)]}))
    stimuli.identifier = f'validity-{n}'
    return stimuli


def _assembly(ids, values=None, bins=None, width=4, dtype='float32'):
    values = np.zeros((len(ids), width) + ((len(bins),) if bins is not None else ()), dtype=dtype) \
        if values is None else values
    dims = ['presentation', 'neuroid'] + (['time_bin'] if bins is not None else [])
    coords = {'stimulus_id': ('presentation', list(ids)), 'neuroid_id': ('neuroid', list(range(width))),
              'layer': ('neuroid', ['l0'] * width)}
    if bins is not None:
        coords['time_bin_start'] = ('time_bin', [b[0] for b in bins])
        coords['time_bin_end'] = ('time_bin', [b[1] for b in bins])
    return NeuroidAssembly(values, dims=dims, coords=coords)


class Answering(Subject):
    """Answers neural:IT with what ``make(ids)`` gives, in one event."""
    identifier = 'answering'
    in_channels, out_channels, required_channels = {'vision:image'}, {'neural:IT'}, set()

    def __init__(self, make):
        self.make = make

    def participate(self, session):
        ids = []
        while (event := session.next_input()) is not None:
            if 'stimulus_id' in (event.meta or {}):
                ids.append(event.meta['stimulus_id'])
        session.respond(StreamEvent('neural:IT', self.make(ids), None))

    def reset(self):
        pass


def _nan_in_one_bin(ids):
    values = np.zeros((len(ids), 4, 2), dtype='float32')
    values[1, 2, 0] = np.nan
    return _assembly(ids, values, bins=[(0, 100), (100, 200)])


def _infinite(ids):
    values = np.zeros((len(ids), 4), dtype='float32')
    values[0, 0] = np.inf
    return _assembly(ids, values)


BAD = {
    'nan': (_nan_in_one_bin, "answering: the response on neural:IT (layers ['l0']) holds 1 values that are not "
                             "numbers (NaN or infinite) in 1 of 2 time bins, for 1 stimuli (for example ['s1'])"),
    'infinite': (_infinite, 'holds 1 values that are not numbers'),
    'other axis': (lambda ids: _assembly(ids).expand_dims(channel=['a']).transpose('presentation', 'neuroid',
                                                                                   'channel'),
                   "answering: the response on neural:IT has the axes ('presentation', 'neuroid', 'channel'); a "
                   "neural answer is an assembly over presentation and neuroid, with time_bin and part (the steps "
                   "of one trial) as the only other axes"),
    'no neuroid axis': (lambda ids: _assembly(ids).isel(neuroid=0), 'has the axes'),
    'empty time bins': (lambda ids: _assembly(ids, bins=[]),
                        'answering: the response on neural:IT has no time bin (an empty time_bin axis), so it '
                        'has no value to score'),
    'empty neuroids': (lambda ids: _assembly(ids, width=0), 'has no neuroid (an empty neuroid axis)'),
    'text values': (lambda ids: _assembly(ids, values=np.full((len(ids), 4), 'x', dtype=object)),
                    'holds values of the kind object'),
}


@pytest.mark.parametrize('case', list(BAD))
def test_a_bad_neural_response_is_refused_through_participate(case):
    make, words = BAD[case]
    with pytest.raises(ValueError, match='failed the channel catalog') as refusal:
        neural_response(Answering(make), _stimuli(), ['neural:IT'])
    assert words in str(refusal.value)


@pytest.mark.parametrize('case', ['nan', 'empty time bins', 'other axis'])
def test_a_bad_neural_response_is_refused_through_the_legacy_facade(case):
    facade = LegacyBenchmarkFacade(Answering(BAD[case][0]))
    facade.start_recording('IT', time_bins=[(70, 170)])
    with pytest.raises(ValueError, match='failed the channel catalog'):
        facade.look_at(_stimuli())


def test_a_good_neural_response_passes_with_and_without_time_bins():
    for make in (lambda ids: _assembly(ids), lambda ids: _assembly(ids, bins=[(0, 100), (100, 200)]),
                 lambda ids: _assembly(ids, values=np.ones((len(ids), 4), dtype='int64'))):
        assert neural_response(Answering(make), _stimuli(), ['neural:IT']).sizes['presentation'] == 3


def test_a_raw_neural_row_is_one_neuroid_or_a_vector():
    from brainscore_core import io_catalog
    for row in (np.zeros(3), np.array(1.0)):
        assert io_catalog.validate('neural:IT', row, io_catalog.OUTPUT) == []
    assert io_catalog.validate('neural:IT', np.zeros((3, 2)), io_catalog.OUTPUT)
    assert any('not numbers' in p for p in io_catalog.validate('neural:IT', np.array([1.0, np.nan]),
                                                               io_catalog.OUTPUT))


def test_a_direct_respond_names_the_subject_in_general_words():
    from brainscore_core.streaming import Session
    session = Session([], ['neural:IT'])
    with pytest.raises(ValueError, match='the subject: the response on neural:IT'):
        session.respond(StreamEvent('neural:IT', _infinite(['a']), None))


def test_the_check_of_a_large_response_adds_little_memory():
    values = np.zeros((2048, 16384), dtype='float16')       # 64 MB
    response = _assembly([f's{i}' for i in range(2048)], values, width=16384)
    from brainscore_core import io_catalog
    tracemalloc.start()
    try:
        assert io_catalog.validate('neural:IT', response, io_catalog.OUTPUT) == []
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak < 10 * 2 ** 20


# Option (b) of the owner question on NaN padding: a time bin with every neuroid NaN is a pad.

def _padded(ids, values_of):
    values = np.zeros((len(ids), 4, 3), dtype='float32')
    values_of(values)
    return _assembly(ids, values, bins=[(0, 100), (100, 200), (200, 300)])


def _pad_last_bin(values):
    values[1, :, 2] = np.nan            # the second stimulus is shorter: its last time bin is a pad


def test_a_whole_bin_pad_passes():
    assert neural_response(Answering(lambda ids: _padded(ids, _pad_last_bin)), _stimuli(), ['neural:IT']).sizes[
        'time_bin'] == 3


@pytest.mark.parametrize('fill, words', [
    (lambda v: v.__setitem__((1, 0, 2), np.nan), 'holds 1 values that are not numbers (NaN or infinite) in 1 of 3'),
    (lambda v: (_pad_last_bin(v), v.__setitem__((0, 1, 0), np.inf)), 'holds 1 values that are not numbers'),
    (lambda v: v.__setitem__((2, slice(None), slice(None)), np.nan),
     "has no value for 1 stimuli (for example ['s2']): each of their time bins is a pad"),
])
def test_a_nan_beside_numbers_an_infinite_value_and_a_stimulus_all_pad_are_refused(fill, words):
    with pytest.raises(ValueError, match='failed the channel catalog') as refusal:
        neural_response(Answering(lambda ids: _padded(ids, fill)), _stimuli(), ['neural:IT'])
    assert words in str(refusal.value)


def test_the_steps_of_one_trial_are_an_axis_of_their_own():
    # a trial with two images, one step each (the part axis of a vision-language model's answer)
    def two_images(ids):
        return _assembly(ids).expand_dims(part=['image_1', 'image_2']).transpose('presentation', 'part', 'neuroid')
    assert neural_response(Answering(two_images), _stimuli(), ['neural:IT']).sizes['part'] == 2


# The model's own time bins against the requested ones (owner, 2026-12-08, Q6 option b).

def _binned(n):
    return lambda ids: _assembly(ids, bins=[(100 * b, 100 * b + 100) for b in range(n)])


def test_a_count_of_time_bins_other_than_the_several_requested_is_refused():
    with pytest.raises(ValueError, match='failed the channel catalog') as refusal:
        neural_response(Answering(_binned(3)), _stimuli(), ['neural:IT'], time_bins=[(70, 170), (170, 270)])
    assert ("answering: the response on neural:IT has 3 time bins; the session asks 2 ([(70, 170), (170, 270)])"
            in str(refusal.value))


@pytest.mark.parametrize('given, asked', [(2, [(70, 170), (170, 270)]), (8, [(70, 170)]), (8, None)])
def test_the_requested_count_or_one_requested_bin_passes(given, asked):
    response = neural_response(Answering(_binned(given)), _stimuli(), ['neural:IT'], time_bins=asked)
    assert response.sizes['time_bin'] == given
