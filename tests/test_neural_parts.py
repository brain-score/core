"""A neural answer in parts: each event a disjoint part of the neuroids (meta['neuroid_part'])."""

import numpy as np
import pandas as pd
import pytest

from brainscore_core import Subject
from brainscore_core._evaluation import measures
from brainscore_core.memory import _largest_part
from brainscore_core.streaming import Session, StreamEvent
from brainscore_core.streaming_helpers import (drive_neural_session, neural_response,
                                               stimulus_session)
from brainscore_core.supported_data_standards.brainio.assemblies import NeuroidAssembly

LAYERS = {'early': 3, 'late': 2}


def _stimuli(ids=('a', 'b', 'c')):
    return pd.DataFrame({'stimulus_id': list(ids), 'image_path': [f'{i}.png' for i in ids]})


def _layer(ids, layer, width):
    values = np.arange(len(ids) * width, dtype=float).reshape(len(ids), width) + (100 if layer == 'late' else 0)
    return NeuroidAssembly(values, coords={
        'stimulus_id': ('presentation', list(ids)), 'shown': ('presentation', [f'{i}.png' for i in ids]),
        'neuroid_id': ('neuroid', [f'{layer}.{i}' for i in range(width)]),
        'layer': ('neuroid', [layer] * width)}, dims=['presentation', 'neuroid'])


class LayeredSubject(Subject):
    """Answers neural:cortex with one event per layer when the session asks parts, else one event."""
    identifier = 'layered'
    in_channels = {'vision:image'}
    out_channels = {'neural:cortex'}
    required_channels = set()

    def participate(self, session):
        def runner(stimuli, channel_regions, time_bins, multi_modality):
            ids = list(stimuli['stimulus_id'])
            if session.layers_per_pass is None:
                import xarray as xr
                return {'neural:cortex': xr.concat([_layer(ids, n, w) for n, w in LAYERS.items()], dim='neuroid')}
            return {'neural:cortex': iter([(n, _layer(ids, n, w)) for n, w in LAYERS.items()])}
        drive_neural_session(self, session, channel_runner=runner)

    def reset(self):
        pass


def test_parts_are_joined_along_neuroid_equal_to_one_answer():
    whole = neural_response(LayeredSubject(), _stimuli(), ['neural:cortex'])
    session = stimulus_session(_stimuli(), ['neural:cortex'], layers_per_pass=1)
    LayeredSubject().participate(session)
    parts = [event.meta['neuroid_part'] for event in session.emitted]
    joined = session.collect('neural:cortex')
    assert parts == ['early', 'late']
    assert np.array_equal(joined.values, whole.values)
    assert list(joined['layer'].values) == list(whole['layer'].values)
    assert list(joined['stimulus_id'].values) == ['a', 'b', 'c']


def test_parts_reach_an_observer_one_at_a_time_and_none_is_kept():
    session = stimulus_session(_stimuli(), ['neural:cortex'], layers_per_pass=1)
    session.source.history_limit = 0
    seen = []
    with session.observe(on_output=lambda event: seen.append(event.payload.sizes['neuroid'])):
        LayeredSubject().participate(session)
    assert seen == [3, 2] and session.emitted == []


def test_layers_per_pass_is_a_positive_int_or_none():
    assert stimulus_session(_stimuli(), ['neural:cortex']).layers_per_pass is None
    for wrong in (0, -1, 1.5, True, '1'):
        with pytest.raises(ValueError, match='layers_per_pass'):
            Session([], ['neural:cortex'], layers_per_pass=wrong)


def _session_read():
    session = stimulus_session(_stimuli(), ['neural:cortex', 'behavior'], layers_per_pass=1)
    while session.next_input() is not None:
        pass
    return session


def test_a_second_answer_with_the_same_part_is_refused():
    session = _session_read()
    payload = _layer(['a', 'b', 'c'], 'early', 3)
    session.respond(StreamEvent('neural:cortex', payload, None, {'neuroid_part': 'early'}))
    with pytest.raises(ValueError, match="answered twice in part 'early'"):
        session.respond(StreamEvent('neural:cortex', payload, None, {'neuroid_part': 'early'}))


def test_parts_and_no_part_on_one_channel_are_refused():
    session = _session_read()
    session.respond(StreamEvent('neural:cortex', _layer(['a', 'b', 'c'], 'early', 3), None,
                                {'neuroid_part': 'early'}))
    with pytest.raises(ValueError, match='in parts or in one event'):
        session.respond(StreamEvent('neural:cortex', _layer(['a', 'b', 'c'], 'late', 2), None, {}))


@pytest.mark.parametrize('part', ['', 3, None])
def test_a_part_is_a_non_empty_str(part):
    session = _session_read()
    with pytest.raises(ValueError, match='non-empty str'):
        session.respond(StreamEvent('neural:cortex', _layer(['a'], 'early', 3), None, {'neuroid_part': part}))


def test_a_part_on_a_channel_that_is_not_neural_is_refused():
    session = _session_read()
    with pytest.raises(ValueError, match='not a neural channel'):
        session.respond(StreamEvent('behavior', 'cat', None, {'neuroid_part': 'early'}))


def test_parts_with_other_presentations_are_refused_by_collect():
    session = Session([], ['neural:cortex'])
    session.respond(StreamEvent('neural:cortex', _layer(['a', 'b'], 'early', 3), None, {'neuroid_part': 'early'}))
    session.respond(StreamEvent('neural:cortex', _layer(['a', 'c'], 'late', 2), None, {'neuroid_part': 'late'}))
    with pytest.raises(ValueError, match="differ first at presentation 1 \\(\\('b', 'b.png'\\)\\)"):
        session.collect('neural:cortex')


def test_the_record_states_the_setting_and_the_part_count():
    with measures.record_measures() as record:
        session = stimulus_session(_stimuli(), ['neural:cortex'], layers_per_pass=1)
        LayeredSubject().participate(session)
    attrs = measures.execution_attrs(record)
    assert attrs['layers_per_pass'] == 1 and attrs['neuroid_parts'] == 2
    with measures.record_measures() as record:
        neural_response(LayeredSubject(), _stimuli(), ['neural:cortex'])
    assert 'layers_per_pass' not in measures.execution_attrs(record)


def test_the_memory_probe_takes_the_largest_part():
    largest = _largest_part(LayeredSubject(), _stimuli(['a']), 'neural:cortex', None, 1)
    assert largest.sizes['neuroid'] == 3
