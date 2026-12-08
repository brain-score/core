"""The one stimulus session builder: any requested outputs, a task, and a streaming mode."""

from collections import Counter

import numpy as np
import pandas as pd
import pytest

from brainscore_core.contract import TaskContext, required_traits_for
from brainscore_core.streaming import StreamEvent
from brainscore_core.streaming_helpers import stimulus_session
from brainscore_core.session_drivers import (
    drive_behavior_session, drive_behavior_session_streaming, drive_neural_session,
)
from brainscore_core.supported_data_standards.brainio.assemblies import (
    BehavioralAssembly,
    NeuroidAssembly,
)
from brainscore_core.supported_data_standards.brainio.stimuli import StimulusSet

pytestmark = pytest.mark.unit


def _table(n=3):
    stimuli = StimulusSet(pd.DataFrame({
        'stimulus_id': [f's{i}' for i in range(n)],
        'sentence': [f'word {i}' for i in range(n)],
    }))
    stimuli.identifier = 'stimulus-session-test'
    return stimuli


def _neural(ids):
    return NeuroidAssembly(
        np.ones((len(ids), 2)),
        coords={'stimulus_id': ('presentation', list(ids)),
                'neuroid_id': ('neuroid', ['n0', 'n1']),
                'layer': ('neuroid', ['l', 'l'])},
        dims=['presentation', 'neuroid'])


def _behavior(ids):
    return BehavioralAssembly(
        np.full((len(ids), 2), 0.5),
        coords={'stimulus_id': ('presentation', list(ids)),
                'choice': ('choice', ['a', 'b'])},
        dims=['presentation', 'choice'])


class _Typed:
    def __init__(self):
        self.calls = []

    def start_recording(self, target, time_bins=None):
        self.calls.append(('start_recording', target, time_bins))

    def start_task(self, task):
        self.calls.append(('start_task', task))

    def process(self, stimuli, **kwargs):
        self.calls.append(('process', len(stimuli)))
        ids = list(stimuli['stimulus_id'])
        return _behavior(ids) if any(c[0] == 'start_task' for c in self.calls) else _neural(ids)


def _inputs(session):
    return [event for event in iter(session.next_input, None)]


def test_neural_outputs_keep_the_table_and_answer_in_one_call():
    stimuli = _table()
    session = stimulus_session(stimuli, ['neural:IT'], time_bins=[(70, 170)])
    assert session.outputs == ('neural:IT',)
    assert session.stimuli is stimuli and session.task is None
    assert session.streaming is False
    subject = _Typed()
    drive_neural_session(subject, session)
    assert subject.calls == [('start_recording', 'IT', [(70, 170)]), ('process', 3)]


def test_a_neural_response_without_an_input_event_carries_no_time():
    # Contract Rules 4.2: an event time is a physical time or None, never a stand-in.
    session = stimulus_session(_table(), ['neural:IT']).declare_inputs({'audio'})
    drive_neural_session(_Typed(), session)
    assert session.emitted and all(event.t_ms is None for event in session.emitted)

def test_behavior_with_a_task_carries_the_task_and_presents_only_the_table():
    stimuli = _table()
    task = TaskContext(task_type='probabilities', label_set=['a', 'b'],
                       fitting_stimuli=_table(2), instruction='Pick one')
    session = stimulus_session(stimuli, ['behavior'], task)
    assert session.outputs == ('behavior',)
    assert session.task is task and session.stimuli is stimuli
    events = _inputs(session.declare_inputs({'text', 'instruction'}))
    # The instruction and the fitting rows stay on the task context.
    assert [event.payload for event in events] == ['word 0', 'word 1', 'word 2']
    subject = _Typed()
    drive_behavior_session(subject, stimulus_session(stimuli, ['behavior'], task))
    assert subject.calls == [('start_task', task), ('process', 3)]


def test_behavior_and_neural_together_mark_each_row_as_one_trial():
    task = TaskContext(task_type='probabilities', label_set=['a', 'b'])
    session = stimulus_session(_table(2), ['behavior', 'neural:IT'], task)
    assert session.outputs == ('behavior', 'neural:IT')
    assert session.one_answer_per_trial is True
    events = _inputs(session.declare_inputs({'text', 'control'}))
    assert [e.payload for e in events] == ['begin', 'word 0', 'end', 'begin', 'word 1', 'end']


@pytest.mark.parametrize('outputs', [['neural:IT'], ['behavior'], ['behavior', 'neural:IT'], None])
def test_streaming_makes_one_row_at_a_time_for_any_outputs(outputs):
    stimuli = _table(4)
    pulled = []
    rows = stimuli.iterrows

    def counting_rows():
        for row in rows():
            pulled.append(row[0])
            yield row

    stimuli.iterrows = counting_rows
    task = TaskContext(task_type='probabilities', label_set=['a', 'b'])
    session = stimulus_session(stimuli, outputs, task, streaming=True)
    assert pulled == [], 'building the session read the table'
    assert session.streaming is True and session.task is task
    assert session.outputs == (None if outputs is None else tuple(outputs))
    first = session.next_input()
    assert first.payload == 'word 0' and len(pulled) == 1
    rest = _inputs(session)
    assert [event.payload for event in rest] == ['word 1', 'word 2', 'word 3']


def test_streaming_behavior_answers_each_trial_after_one_task_setup():
    task = TaskContext(task_type='probabilities', label_set=['a', 'b'])
    session = stimulus_session(_table(3), ['behavior'], task, streaming=True)
    subject = _Typed()
    drive_behavior_session_streaming(subject, session)
    assert subject.calls == [('start_task', task)] + [('process', 1)] * 3
    assert len(session.emitted) == 3


def test_an_unknown_trial_memory_is_rejected():
    # 'conversation' is the old name of 'history' (rule 5.12); it has no alias.
    with pytest.raises(ValueError, match="'none', 'history'"):
        TaskContext(task_type='probabilities', trial_memory='conversation')
    with pytest.raises(ValueError):
        required_traits_for(None, 'conversation')


def test_trial_memory_history_needs_the_trial_history_trait():
    task = TaskContext(task_type='probabilities', trial_memory='history')
    assert task.trial_memory == 'history'
    assert required_traits_for(None, 'history') == {'memory:trial_history'}
    assert required_traits_for(None, 'none') == set()
    session = stimulus_session(_table(2), ['behavior'], task)
    assert session.one_answer_per_trial is False
    events = _inputs(session.declare_inputs({'text', 'control'}))
    assert [e.payload for e in events] == ['begin', 'word 0', 'word 1', 'end']


def test_history_benchmark_is_not_compatible_without_the_trait():
    from brainscore_core.compatibility import CompatibilityError, check_compatibility
    from brainscore_core.contract import Subject

    class _Subject(Subject):
        identifier = 'plain'
        in_channels = {'text', 'control'}
        out_channels = {'behavior'}

        def __init__(self, traits=()):
            self._traits = set(traits)

        @property
        def traits(self):
            return self._traits

        def participate(self, session):
            pass

    class _Benchmark:
        identifier = 'history-bench'
        required_input_channels = {'text'}
        requested_output_channels = {'behavior'}
        trial_memory = 'history'

    with pytest.raises(CompatibilityError, match='memory:trial_history'):
        check_compatibility(_Subject(), _Benchmark())
    check_compatibility(_Subject({'memory:trial_history'}), _Benchmark())


def test_a_perturbation_answer_without_meta_is_read_against_the_delivered_change():
    """The session reads the state change from the event it delivered, not from an argument."""
    from brainscore_core._evaluation.measures import record_measures
    from brainscore_core._sessions.buffered import _state_change_session
    from brainscore_core.events import PerturbationApplied, StateChange
    with record_measures() as record:
        session = _state_change_session(StateChange(kind='reset', handle_id='h'))
        session.next_input()
        session.respond(StreamEvent('perturbation', PerturbationApplied('h', None, None), 0.0))
    assert record.undone == {'h': 1} and record.applied == Counter()


def test_a_subject_that_declares_the_family_receives_the_change():
    """The event is on the plain 'lesion' channel, so the declared family matches it."""
    from brainscore_core._sessions.buffered import _state_change_session
    from brainscore_core.events import Perturbation, PerturbationApplied, Selection, StateChange
    from brainscore_core.session_drivers import drive_state_change_session
    change = StateChange(kind='ablation', target=Selection(layer='blocks.1'),
                         perturbation=Perturbation(kind='zero'))
    session = _state_change_session(change).declare_inputs({'lesion'})
    seen = []

    class _Subject:
        def process(self, state_change):
            seen.append(state_change)
            return PerturbationApplied('h', None, None)

    drive_state_change_session(_Subject(), session)
    assert seen == [change]
    assert session.collect('perturbation').handle_id == 'h'


def test_behavioral_response_sends_the_rows_and_keeps_the_instruction_on_the_task():
    from brainscore_core.contract import Subject
    from brainscore_core.streaming_helpers import behavioral_response
    task = TaskContext(task_type='probabilities', label_set=['a', 'b'], instruction='Pick one',
                       fitting_stimuli=_table(2))

    class _Reader(Subject):
        identifier = 'reader'
        in_channels = {'text', 'instruction'}
        out_channels = {'behavior'}

        def participate(self, session):
            session.declare_inputs(self.in_channels)
            self.seen = [(e.channel, e.payload) for e in iter(session.next_input, None)]
            self.instruction = session.task.instruction
            ids = list(session.stimuli['stimulus_id'])
            session.respond(StreamEvent('behavior', _behavior(ids), 0.0))

    subject = _Reader()
    result = behavioral_response(subject, _table(3), task)
    assert subject.seen == [('text', 'word 0'), ('text', 'word 1'), ('text', 'word 2')]
    assert subject.instruction == 'Pick one'
    assert result.sizes['presentation'] == 3


def test_behavioral_response_without_stimuli_raises_before_participate():
    from brainscore_core.streaming_helpers import behavioral_response

    class _Never:
        def participate(self, session):
            raise AssertionError('participate reached')
    with pytest.raises(ValueError, match='needs the stimuli'):
        behavioral_response(_Never(), None, TaskContext(task_type='probabilities'))


def test_a_subject_that_does_not_declare_the_family_never_receives_the_change():
    from brainscore_core._sessions.buffered import _state_change_session
    from brainscore_core.events import Perturbation, Selection, StateChange
    from brainscore_core.session_drivers import drive_state_change_session
    change = StateChange(kind='ablation', target=Selection(layer='blocks.1'),
                         perturbation=Perturbation(kind='zero'))
    session = _state_change_session(change).declare_inputs({'text', 'stimulation'})

    class _Subject:
        def process(self, state_change):
            raise AssertionError('the change reached process')

    with pytest.raises(ValueError, match="add 'lesion'"):
        drive_state_change_session(_Subject(), session)
    assert session.emitted == []


@pytest.mark.parametrize('streaming', [False, True])
def test_only_the_table_builder_states_that_its_source_presents_exactly_its_table(streaming):
    """A subject may plan from the whole table only then; a caller's own source with a table may not."""
    from brainscore_core.streaming import Session
    table = StimulusSet({'stimulus_id': ['a', 'b'], 'sentence': ['x', 'y']})
    table.identifier = 'presents-table'
    assert stimulus_session(table, ['behavior'], streaming=streaming).presents_table is True
    given = Session([StreamEvent('text', 'x', 0.0, {'stimulus_id': 'a'})], ['behavior'], stimuli=table)
    assert given.presents_table is False
    assert given.declare_inputs({'text'}).presents_table is False


def test_a_rebuilt_row_names_a_picture_or_clip_event_by_the_catalog():
    """An event that names no column: ``image_path`` for a picture, else its channel's first
    catalog column, unless the channel is a column."""
    from types import SimpleNamespace
    from brainscore_core.streaming_helpers import session_stimuli
    no_table = SimpleNamespace(stimuli=None)
    columns = {channel: list(session_stimuli(
        no_table, [StreamEvent(channel, 'x', 0.0, {'stimulus_id': 's0'})]).columns)
        for channel in ('vision:image', 'vision:video', 'audio', 'text')}
    assert columns == {'vision:image': ['image_path', 'stimulus_id'],
                       'vision:video': ['video_path', 'stimulus_id'],
                       'audio': ['audio', 'stimulus_id'], 'text': ['text', 'stimulus_id']}
    named = session_stimuli(
        no_table, [StreamEvent('vision:image', 'x', 0.0, {'stimulus_id': 's0', 'column': 'image_path'})])
    assert list(named.columns) == ['image_path', 'stimulus_id']
