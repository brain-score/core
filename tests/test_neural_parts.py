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
    with pytest.raises(ValueError, match="'shown' differs first at presentation 1 \\('b.png'\\)"):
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


# Repairs of the outside review of stage 1 (F1, F2, F3, F7, F9, F12, F13).

def _plain(ids, layer, width, extra=None):
    """An answer as a caching extractor gives it: the presentation index reset, stimulus_id a coordinate."""
    assembly = _layer(ids, layer, width).reset_index('presentation')
    return assembly.assign_coords(**(extra or {}))


def test_parts_in_another_order_of_stimuli_are_refused_with_a_plain_index():
    session = Session([], ['neural:cortex'])
    session.respond(StreamEvent('neural:cortex', _plain(['a', 'b'], 'early', 3), None, {'neuroid_part': 'early'}))
    session.respond(StreamEvent('neural:cortex', _plain(['b', 'a'], 'late', 2), None, {'neuroid_part': 'late'}))
    with pytest.raises(ValueError, match="differs first at presentation 0"):
        session.collect('neural:cortex')


def test_parts_with_a_missing_value_in_an_index_level_are_joined():
    def part(layer, width, missing):                    # each part made apart, as an extractor makes it
        return NeuroidAssembly(np.zeros((2, width)), dims=['presentation', 'neuroid'], coords={
            'stimulus_id': ('presentation', ['a', 'b']), 'object': ('presentation', ['car', missing]),
            'neuroid_id': ('neuroid', [f'{layer}.{i}' for i in range(width)]), 'layer': ('neuroid', [layer] * width)})
    session = Session([], ['neural:cortex'])
    session.respond(StreamEvent('neural:cortex', part('early', 3, np.nan), None, {'neuroid_part': 'early'}))
    session.respond(StreamEvent('neural:cortex', part('late', 2, float('nan')), None, {'neuroid_part': 'late'}))
    assert session.collect('neural:cortex').sizes['neuroid'] == 5


def test_parts_with_other_dimensions_are_refused():
    session = Session([], ['neural:cortex'])
    session.respond(StreamEvent('neural:cortex', _plain(['a', 'b'], 'early', 3), None, {'neuroid_part': 'early'}))
    binned = _plain(['a', 'b'], 'late', 2).expand_dims(time_bin=['70-170'], axis=2)
    session.respond(StreamEvent('neural:cortex', binned, None, {'neuroid_part': 'late'}))
    with pytest.raises(ValueError, match='the same dimensions'):
        session.collect('neural:cortex')


def test_the_probe_of_parts_without_a_neuroid_does_not_read_the_last_axis():
    from brainscore_core.memory import _probe_feature_dim

    class Empty(LayeredSubject):
        def participate(self, session):
            def runner(stimuli, *_):
                ids = list(stimuli['stimulus_id'])
                return {'neural:cortex': iter([('early', _layer(ids, 'early', 0).expand_dims(
                    time_bin=['a', 'b', 'c', 'd', 'e'], axis=2))])}
            drive_neural_session(self, session, channel_runner=runner)
    width, reason = _probe_feature_dim(Empty(), None, None, probe_stimuli=_stimuli(['a']),
                                       layers_per_pass=1)
    assert width is None and 'probe failed' in reason


def test_parts_on_other_time_bins_are_refused():
    def binned(layer, bins):
        return _plain(['a', 'b'], layer, 3).expand_dims(time_bin=[bins], axis=2)
    session = Session([], ['neural:cortex'])
    session.respond(StreamEvent('neural:cortex', binned('early', '70-170'), None, {'neuroid_part': 'early'}))
    session.respond(StreamEvent('neural:cortex', binned('late', '170-270'), None, {'neuroid_part': 'late'}))
    with pytest.raises(ValueError):
        session.collect('neural:cortex')


@pytest.mark.parametrize('payload', [np.zeros(3), np.zeros((2, 3))])
def test_a_part_that_is_not_an_assembly_over_presentation_and_neuroid_is_refused(payload):
    # a 2-D raw array is refused first by the catalog (a raw row is one trial: (units,) or one value)
    with pytest.raises(ValueError, match='assembly over presentation and neuroid|ndim 2 not in expected'):
        Session([], ['neural:cortex']).respond(StreamEvent('neural:cortex', payload, None, {'neuroid_part': 'a'}))


def test_parts_one_row_at_a_time_and_a_repeated_stimulus_are_accepted():
    session = stimulus_session(_stimuli(['a', 'b', 'a']), ['neural:cortex'], layers_per_pass=1)
    while (event := session.next_input()) is not None:
        if event.channel != 'vision:image':
            continue
        for layer, width in LAYERS.items():
            session.respond(StreamEvent('neural:cortex', _plain([event.meta['stimulus_id']], layer, width), None,
                                        {'neuroid_part': layer, 'stimulus_index': event.meta['stimulus_index']}))
    assert session.collect('neural:cortex').sizes == {'presentation': 3, 'neuroid': 5}


def test_a_second_answer_over_rows_that_are_not_in_the_table_is_refused():
    session = _session_read()
    session.respond(StreamEvent('neural:cortex', _layer(['a', 'b', 'c'], 'early', 3), None, {'neuroid_part': 'early'}))
    with pytest.raises(ValueError, match="answered twice in part 'early'"):
        session.respond(StreamEvent('neural:cortex', _layer(['d', 'e'], 'early', 3), None, {'neuroid_part': 'early'}))


def test_an_answer_the_source_refuses_changes_no_state_of_the_session():
    from brainscore_core.streaming import FixedSource

    class Refusing(FixedSource):
        refuse = True

        def respond(self, event):
            if self.refuse:
                self.refuse = False
                raise RuntimeError('the source refuses this response')

    session = Session(Refusing([]), ['neural:cortex'])
    payload = _layer(['a', 'b', 'c'], 'early', 3)
    with pytest.raises(RuntimeError):
        session.respond(StreamEvent('neural:cortex', payload, None, {'neuroid_part': 'early'}))
    session.respond(StreamEvent('neural:cortex', _layer(['a', 'b', 'c'], 'whole', 5), None, {}))   # not mixed
    assert session.emitted[0].meta == {}


def test_a_refused_answer_does_not_count_as_the_answer_of_its_trial():
    from brainscore_core.streaming import FixedSource
    session = stimulus_session(_stimuli(['a']), ['neural:cortex'])
    events = list(iter(session.source.next_input, None))

    class Refusing(FixedSource):
        refuse = True

        def respond(self, event):
            if self.refuse:
                self.refuse = False
                raise RuntimeError('refused')

    session = Session(Refusing(events), ['neural:cortex'], stimuli=_stimuli(['a']))
    session.one_answer_per_trial = True
    while session.next_input() is not None:
        pass
    with pytest.raises(RuntimeError):
        session.respond(StreamEvent('neural:cortex', _layer(['a'], 'early', 3), None, {}))
    session.respond(StreamEvent('neural:cortex', _layer(['a'], 'early', 3), None, {}))    # the trial is still open


def test_the_text_of_a_second_answer_without_parts_is_unchanged():
    session = stimulus_session(_stimuli(['a']), ['neural:cortex'])
    while session.next_input() is not None:
        pass
    session.respond(StreamEvent('neural:cortex', _layer(['a'], 'early', 3), None, {}))
    with pytest.raises(ValueError) as refusal:
        session.respond(StreamEvent('neural:cortex', _layer(['a'], 'early', 3), None, {}))
    assert str(refusal.value) == ("Channel 'neural:cortex' was answered twice for trial 1. "
                                  "Answer each requested channel once per trial.")


def test_the_probe_reads_the_neuroids_of_a_part_with_time_bins():
    import xarray as xr
    from brainscore_core.memory import _probe_feature_dim

    class Binned(LayeredSubject):
        def participate(self, session):
            def runner(stimuli, *_):
                ids = list(stimuli['stimulus_id'])
                return {'neural:cortex': iter([(n, _layer(ids, n, w).expand_dims(time_bin=['70-170'], axis=2))
                                               for n, w in LAYERS.items()])}
            drive_neural_session(self, session, channel_runner=runner)
    width, _ = _probe_feature_dim(Binned(), None, None, probe_stimuli=_stimuli(['a']),
                                  layers_per_pass=1)
    assert width == 3


def test_parts_without_the_setting_are_recorded_and_no_part_count_without_a_neural_answer():
    with measures.record_measures() as record:
        session = Session([], ['neural:cortex'])
        session.respond(StreamEvent('neural:cortex', _layer(['a'], 'early', 3), None, {'neuroid_part': 'early'}))
        session.respond(StreamEvent('neural:cortex', _layer(['a'], 'late', 2), None, {'neuroid_part': 'late'}))
    assert measures.execution_attrs(record)['neuroid_parts'] == 2
    with measures.record_measures() as record:
        session = Session([], ['behavior'], layers_per_pass=1)
        session.respond(StreamEvent('behavior', 'cat', None, {}))
    attrs = measures.execution_attrs(record)
    assert attrs['layers_per_pass'] == 1 and 'neuroid_parts' not in attrs


def test_a_numpy_integer_is_a_count_of_layers_in_the_session_and_in_the_plan():
    from brainscore_core.execution_plan import ExecutionPlan
    assert Session([], ['neural:cortex'], layers_per_pass=np.int64(2)).layers_per_pass == 2
    assert ExecutionPlan(n_extraction_presentations=1, layers_per_pass=np.int64(2)).layers_per_pass == 2


def test_join_events_joins_the_events_of_one_part_as_the_session_does():
    from brainscore_core.streaming import PART_KEY, join_events
    session = stimulus_session(_stimuli(), ['neural:cortex'], layers_per_pass=1)
    LayeredSubject().participate(session)
    early = [event for event in session.emitted if event.meta[PART_KEY] == 'early']
    assert join_events('neural:cortex', early).identical(_layer(['a', 'b', 'c'], 'early', 3))
    assert join_events('neural:cortex', session.emitted).identical(session.collect('neural:cortex'))


def test_one_event_answers_are_joined_with_equal_neuroids_or_refused():
    from brainscore_core.streaming import join_events
    rows = [StreamEvent('neural:cortex', _layer([i], 'early', 3), None, {}) for i in 'ab']
    assert join_events('neural:cortex', rows).sizes == {'presentation': 2, 'neuroid': 3}
    other = StreamEvent('neural:cortex', _layer(['c'], 'late', 3), None, {})     # other neuroid identifiers
    with pytest.raises(ValueError):
        join_events('neural:cortex', rows + [other])


@pytest.mark.parametrize('channel, metas, message', [
    ('neural:cortex', [{'neuroid_part': 'early'}, {}], 'with meta'),                 # parted beside unparted
    ('neural:cortex', [{}, {'neuroid_part': 'early'}], 'with meta'),
    ('behavior', [{'neuroid_part': 'early'}], 'not a neural channel'),        # a part on a behavior channel
    ('neural:cortex', [{'neuroid_part': ''}], 'non-empty str'),                     # a bad part name
    ('neural:cortex', [{'neuroid_part': 1}], 'non-empty str'),
])
def test_join_events_refuses_what_a_session_refuses(channel, metas, message):
    from brainscore_core.streaming import join_events
    events = [StreamEvent(channel, _layer([i], 'early', 3), None, meta) for i, meta in zip('ab', metas)]
    with pytest.raises(ValueError, match=message):
        join_events(channel, events)


@pytest.mark.parametrize('channel', ['behavior:choice', 'behavior:text', 'behavior:rating'])
def test_join_events_refuses_a_behavior_channel_with_a_format(channel):
    from brainscore_core.streaming import join_events
    events = [StreamEvent(channel, value, None, {'stimulus_id': i}) for i, value in (('a', 'cat'), ('b', 'dog'))]
    with pytest.raises(ValueError, match='collect'):
        join_events(channel, events)


def test_join_events_refuses_an_event_of_another_channel():
    from brainscore_core.streaming import PART_KEY, join_events
    events = [StreamEvent('neural:V1', _layer(['a'], 'early', 3), None, {PART_KEY: 'early'}),
              StreamEvent('neural:IT', _layer(['a'], 'late', 2), None, {PART_KEY: 'late'})]
    with pytest.raises(ValueError, match='neural:IT'):
        join_events('neural:V1', events)


def test_a_raw_value_of_one_trial_is_a_row_of_one_neuroid():
    from brainscore_core.streaming import join_events
    joined = join_events('neural:IT', [StreamEvent('neural:IT', np.float32(v), None, {'stimulus_id': i})
                                       for i, v in (('a', 1), ('b', 2))])
    assert joined.sizes == {'presentation': 2, 'neuroid': 1} and list(joined['stimulus_id'].values) == ['a', 'b']


def test_the_streaming_driver_answers_a_runner_s_parts_as_the_table_driver_does():
    from brainscore_core.streaming import PART_KEY
    from brainscore_core.streaming_helpers import drive_neural_session_streaming

    class Streaming(LayeredSubject):
        def participate(self, session):
            def runner(stimuli, *_):
                ids = list(stimuli['stimulus_id'])
                return {'neural:cortex': iter([(n, _layer(ids, n, w)) for n, w in LAYERS.items()])}
            drive_neural_session_streaming(self, session, channel_runner=runner)
    session = stimulus_session(_stimuli(), ['neural:cortex'], streaming=True, layers_per_pass=1)
    Streaming().participate(session)
    assert [event.meta[PART_KEY] for event in session.emitted] == ['early', 'late'] * 3
    joined = session.collect('neural:cortex')
    assert joined.sizes == {'presentation': 3, 'neuroid': 5} and list(joined['stimulus_id'].values) == ['a', 'b', 'c']
