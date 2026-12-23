"""A message that names a label, an id or a number of an array has one text on numpy 1 and on numpy 2.

On numpy 2 the ``repr`` of a numpy scalar names its type (``np.str_('s0')``). Each test gives such scalars and asserts
the exact text, so on numpy 1 it holds the text itself and on numpy 2 it finds a scalar that a message formats bare."""
import logging
import re
import subprocess
import sys
import threading
from enum import Enum
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from brainscore_core import execution_plan
from brainscore_core._messages import plain_repr
from brainscore_core.contract import TaskContext
from brainscore_core.io_catalog import _check_motor, _check_neural, _normalise_shape_validator_result
from brainscore_core.legacy_facade import LegacyBenchmarkFacade, _stimulus_columns
from brainscore_core.metrics import Score
from brainscore_core.response_formats import _check_one_record, _collect, _missing, response_record
from brainscore_core.responses import Choice, Segments, Text, trial_prompt
from brainscore_core.session_drivers import task_input_channels
from brainscore_core.streaming import PART_KEY, Session, StreamEvent, _check_is_event, join_events
from brainscore_core.supported_data_standards.brainio.assemblies import BehavioralAssembly, NeuroidAssembly
from brainscore_core.supported_data_standards.brainio.stimuli import StimulusSet
from brainscore_core.supported_data_standards.brainio.upload_validator import ValidationError, validate_stimulus_set

CHOICE, IT = 'behavior:choice', 'neural:IT'
IDS = np.array(['s0', 's1'])
S0 = IDS[0]


def _exactly(text):
    return f'^{re.escape(text)}$'


def _choices(ids, options, values=None, **coords):
    values = np.eye(len(ids), len(options), dtype=np.float32) if values is None else values
    return BehavioralAssembly(values, dims=['presentation', 'choice'],
                              attrs={'response': response_record(CHOICE, 'external')},
                              coords={'stimulus_id': ('presentation', ids), 'choice': options,
                                      **{name: ('presentation', column) for name, column in coords.items()}})


def _session(ids=('s0', 's1'), response=None):
    table = StimulusSet(pd.DataFrame({'stimulus_id': list(ids)}))
    return Session([], [CHOICE], TaskContext(response=response or Choice(['cat', 'dog'])), stimuli=table)


def _refusal(channel, problem):
    return _exactly(f"output event on '{channel}' failed the channel catalog: {problem}")


# --- the helper --------------------------------------------------------------------------------------------------

@pytest.mark.parametrize('value, text', [
    (S0, "'s0'"), (np.str_("it's"), '"it\'s"'), (np.int64(3), '3'), (np.float32(0.1), '0.1'),
    (np.float64('nan'), 'nan'), (np.bool_(True), 'True'),
    (np.datetime64('2020-01-01'), "numpy.datetime64('2020-01-01')"),
    (list(IDS), "['s0', 's1']"), ({'k': (np.int64(1), S0)}, "{'k': (1, 's0')}"),
    (np.array([S0, 1], dtype=object), "array(['s0', 1], dtype=object)"), ('s0', "'s0'"), (None, 'None')])
def test_a_value_is_shown_as_numpy_1_writes_it(value, text):
    assert plain_repr(value) == text


def test_a_custom_formatter_of_the_caller_stays_in_force():
    with np.printoptions(formatter={'int': lambda value: 'CUSTOM'}, precision=2):
        assert plain_repr([np.array([1]), S0]) == "[array([CUSTOM]), 's0']"
        assert plain_repr(np.array([0.123456])) == 'array([0.12])'
        assert repr(np.array([1])) == 'array([CUSTOM])'         # and after the call


@pytest.mark.parametrize('caller', [{}, {'precision': 2, 'formatter': {'int': lambda value: 'CUSTOM'}}])
def test_another_thread_does_not_see_the_options_of_a_call(caller):
    def in_a_thread():
        seen = []
        thread = threading.Thread(target=lambda: seen.append((np.get_printoptions(), repr(np.array([1])))))
        thread.start()
        thread.join()
        return seen[0]

    class Shown:
        def __repr__(self):         # runs during the call, while the options of the call are set
            during.append(in_a_thread())
            return 'shown'

    during = []
    with np.printoptions(**caller):
        before = in_a_thread()
        assert plain_repr([Shown()]) == '[shown]'
        assert during == [before] and in_a_thread() == before


# --- io_catalog --------------------------------------------------------------------------------------------------

def _neural(values, bins=None):
    coords = {'stimulus_id': ('presentation', IDS), 'neuroid_id': ('neuroid', [0, 1]),
              'layer': ('neuroid', np.array(['late', 'early']))}
    dims = ['presentation', 'neuroid']
    if bins is not None:
        dims.append('time_bin')
        coords.update(time_bin_start=('time_bin', bins[:, 0]), time_bin_end=('time_bin', bins[:, 1]))
    return NeuroidAssembly(values, dims=dims, coords=coords)


def test_an_answer_that_is_not_finite_names_its_layers_and_stimuli():
    assert _check_neural(_neural([[0., np.nan], [0., 1.]])) == [
        "the subject: the response on neural (layers ['early']) holds 1 values that are not numbers (NaN or "
        "infinite), for 1 stimuli (for example ['s0']). Repair the model so that each value it gives for the region "
        "is a finite number"]


def test_an_answer_with_no_value_names_its_stimuli():
    values = np.zeros((2, 2, 2))
    values[1] = np.nan
    assert _check_neural(_neural(values, np.array([[0, 10], [10, 20]]))) == [
        "the subject: the response on neural has no value for 1 stimuli (for example ['s1']): each of their time bins "
        "is a pad (NaN in every neuroid)"]


def test_the_time_bins_of_a_session_are_plain_numbers():
    session = Session([], [IT], time_bins=np.array([[0, 10], [10, 20], [20, 30]]))
    assert _check_neural(_neural(np.zeros((2, 2, 2)), np.array([[0, 10], [10, 20]])), session=session) == [
        'the subject: the response on neural has 2 time bins; the session asks 3 ([(0, 10), (10, 20), (20, 30)])']


@pytest.mark.parametrize('form, act, text', [
    ('key', {'act': np.str_('jump')}, "{'act': 'jump'} is not an act {'act': name, fields} with a name of "
                                      "['look', 'press', 'release', 'type', 'wait']"),
    ('key', {'act': 'press', 'key': np.int64(3)}, 'press: key is a nonempty str, not 3'),
    ('key', {'act': 'look', 'id': np.int64(3)}, 'look: id is a name of 1 to 64 characters on one line, not 3'),
    ('pointer', {'act': 'move', 'x': np.float64('nan'), 'y': 1}, 'move: x is a finite number, not nan'),
    ('key', {'act': 'wait', 'ms': np.int64(-1)}, 'wait: ms is 0 or more, not -1'),
    ('pointer', {'act': 'stroke', 'points': [(np.int64(1), S0)]},
     "stroke: points is a nonempty list of [x, y] pairs, not [(1, 's0')]"),
    ('pointer', {'act': 'stroke', 'points': [(0, 0)], 'force': np.float64(1.5)},
     'stroke: force is above 0 and at most 1, not 1.5')])
def test_a_refused_act_shows_its_plain_values(form, act, text):
    assert _check_motor([act], StreamEvent(f'motor:{form}', [act], None)) == [f'act 1: {text}']


def test_an_unsupported_validator_result_is_plain():
    assert _normalise_shape_validator_result('x', np.bool_(True)) == [
        'x: shape_validator returned unsupported result True']


# --- response_formats --------------------------------------------------------------------------------------------

def test_a_stimulus_outside_the_table_is_named_plainly():
    with pytest.raises(ValueError, match=_refusal(CHOICE, "stimulus 's1' is not in this session")):
        _session(['s0']).respond(StreamEvent(CHOICE, _choices(IDS[1:], ['cat', 'dog']), None))


def test_a_stimulus_answered_too_often_is_named_plainly():
    session = _session()
    session.respond(StreamEvent(CHOICE, _choices(IDS[:1], ['cat', 'dog']), None))
    with pytest.raises(ValueError, match=_refusal(
            CHOICE, "stimulus 's0' is answered more often than the table has it (1)")):
        session.respond(StreamEvent(CHOICE, _choices(IDS[:1], ['cat', 'dog']), None))


def test_an_event_that_names_other_stimuli_shows_both_lists():
    with pytest.raises(ValueError, match=_refusal(
            CHOICE, "the event answers stimuli ['s1'], but its rows are ['s0']")):
        _session().respond(StreamEvent(CHOICE, _choices(IDS[:1], ['cat', 'dog']), None, {'stimulus_id': IDS[1]}))


def test_another_choice_axis_shows_both_axes_and_the_stimulus():
    session = _session(response=Choice(list(np.array(['cat', 'dog']))))
    with pytest.raises(ValueError, match=_refusal(
            CHOICE, "the choice axis is ['cat', 'eel'], not the options ['cat', 'dog'] of stimulus 's0'")):
        session.respond(StreamEvent(CHOICE, _choices(IDS[:1], np.array(['cat', 'eel'])), None))


def test_contradicted_states_are_shown_plainly():
    answer = _choices(IDS[:1], ['cat', 'dog'], raw_answer=['cat'], response_state=np.array(['missing']))
    with pytest.raises(ValueError, match=_refusal(
            CHOICE, "the supplied states ['missing'] contradict the values, which give ['valid']")):
        _session().respond(StreamEvent(CHOICE, answer, None))


SEGMENT = dict(layout='segment', context='prefix', aggregation='sum', units='nats', tokenization=dict(
    join=' ', special_tokens='none', template='none', truncation='none'))


def _segments(axis):
    channel = 'behavior:log_probabilities'
    record = response_record(channel, 'likelihood', parameters=SEGMENT, category='model-derived')
    return StreamEvent(channel, BehavioralAssembly(
        np.full((1, len(axis)), -1.), dims=['presentation', 'choice'], attrs={'response': record},
        coords={'stimulus_id': ('presentation', IDS[:1]), 'choice': axis}), None)


@pytest.mark.parametrize('axis, text', [
    (np.array([2, 3]), 'the choice axis of a segment answer is the positions 1 to 2, not [2, 3]'),
    (np.array([1, 2]), "stimulus 's0' asks for 3 parts, but the answer has 2 positions")])
def test_a_refused_segment_answer_shows_plain_positions_and_ids(axis, text):
    channel = 'behavior:log_probabilities'
    session = Session([], [channel], TaskContext(response=Segments(('a', 'b', 'c'))),
                      stimuli=StimulusSet(pd.DataFrame({'stimulus_id': ['s0']})))
    with pytest.raises(ValueError, match=_refusal(channel, text)):
        session.respond(_segments(axis))


def test_a_refused_truncation_is_a_plain_number():
    parameters = {**SEGMENT, 'tokenization': {**SEGMENT['tokenization'], 'truncation': np.float64(512)}}
    with pytest.raises(ValueError, match=re.escape(
            "tokenization truncation is 'none' or the model's window (a positive int), not 512.0") + '$'):
        response_record('behavior:log_probabilities', 'likelihood', parameters=parameters, category='model-derived')


def test_trials_with_unknown_options_are_named_plainly():
    with pytest.raises(ValueError, match=_exactly(
            f"{CHOICE}: trials ['s0', 's1'] have no answer and their options are not known, so they cannot be stored "
            "as missing")):
        _missing(CHOICE, None, list(IDS), 'no answer event')


def test_different_records_are_shown_plainly():
    first, second = _choices(IDS[:1], ['cat', 'dog']), _choices(IDS[1:], ['cat', 'dog'])
    first.attrs['response'], second.attrs['response'] = {'low': np.float64(1)}, {'low': np.float64(2)}
    with pytest.raises(ValueError, match=_exactly(
            f"{CHOICE}: the answers carry different response records ({{'low': 1.0}} and {{'low': 2.0}}), so they "
            'cannot be one assembly; each stored answer is in session.emitted')):
        _check_one_record(CHOICE, [first, second])


def test_different_choice_axes_are_shown_plainly():
    with pytest.raises(ValueError, match=_exactly(
            f"{CHOICE}: the answers have different choice axes (['cat', 'dog'] and ['cat', 'eel']), so they cannot be "
            'one assembly; each stored answer is in session.emitted')):
        _collect(CHOICE, [_choices(IDS[:1], np.array(['cat', 'dog'])), _choices(IDS[1:], np.array(['cat', 'eel']))])


# --- responses --------------------------------------------------------------------------------------------------

@pytest.mark.parametrize('settings, text', [
    ({'max_tokens': np.int64(5)}, 'max_tokens is a positive integer, not 5'),
    ({'temperature': np.float64(-1)}, 'temperature is a finite number of 0 or more, not -1.0'),
    ({'temperature': 1, 'top_p': np.float64(2)}, 'top_p is a number above 0 and at most 1, not 2.0'),
    ({'seed': np.int64(5)}, 'seed is an integer, not 5')])
def test_a_refused_setting_is_a_plain_number(settings, text):
    with pytest.raises(ValueError, match=_exactly(text)):
        Text(**settings)


def test_refused_segments_are_shown_plainly():
    with pytest.raises(ValueError, match=_exactly(
            "segments is a column name or a nonempty sequence of str, not ['s0', 1]")):
        Segments([S0, np.int64(1)])


@pytest.mark.parametrize('response, row, text', [
    (Choice('options'), {'options': [S0, np.int64(1)]},
     "Column 'options' must hold a sequence of option strings in every row; got ['s0', 1]"),
    (Choice('options'), {'options': [S0, S0]}, "The options in column 'options' must be distinct; got ('s0', 's0')"),
    (Segments('parts'), {'parts': S0}, "Column 'parts' must hold a sequence of str in every row; got 's0'"),
    (Segments('parts'), {'parts': ['a', 'b'], 'text': S0},
     "The text of a Segments row is the join of its parts ('a b'); got ['s0']")])
def test_a_refused_cell_of_the_table_is_shown_plainly(response, row, text):
    with pytest.raises(ValueError, match=_exactly(text)):
        trial_prompt(TaskContext(response=response), row)


# --- streaming --------------------------------------------------------------------------------------------------

PARTS = np.array(['early', 'late'])


def _part(name, ids=IDS, layer='l0', **coords):
    return StreamEvent(IT, NeuroidAssembly(
        np.zeros((len(ids), 1)), dims=['presentation', 'neuroid'],
        coords={'stimulus_id': ('presentation', ids), 'neuroid_id': ('neuroid', [layer]), 'layer': ('neuroid', [layer]),
                **{key: ('presentation', value) for key, value in coords.items()}}), None, {PART_KEY: name})


def test_a_part_that_is_no_text_is_shown_plainly():
    with pytest.raises(ValueError, match=_exactly("meta['neuroid_part'] must be a non-empty str; got 3.")):
        join_events(IT, [_part(np.int64(3))])


def test_a_layer_given_twice_names_the_plain_parts():
    session = Session([], [IT])
    session.respond(_part(PARTS[0]))
    with pytest.raises(ValueError, match=_exactly(
            "the subject: part 'late' on neural:IT holds the layer 'l0' that part 'early' already gave; the parts of "
            'an answer hold disjoint layers (Contract Rules 6.1).')):
        session.respond(_part(PARTS[1]))


def test_a_part_answered_twice_is_named_plainly():
    session = Session([StreamEvent('text', 'a', None, {'stimulus_index': 0})], [IT])
    session.one_answer_per_trial, session._trial, session._read_all = True, 1, True
    session._answered.add((1, (IT, 'early')))
    with pytest.raises(ValueError, match=_exactly(
            "Channel 'neural:IT' was answered twice for trial 1 in part 'early'. Answer each requested channel once "
            'per trial (once per part).')):
        session._check_answered_once(_part(PARTS[0], IDS[:1]))
    with pytest.raises(ValueError, match="^Channel 'neural:IT' was answered twice in part 'early': 2 stimuli, 0 "):
        session._check_answered_once(_part(PARTS[0]))


def test_parts_with_other_presentations_show_the_plain_value():
    events = [_part(PARTS[0], trial=np.array([1., 2.])), _part(PARTS[1], layer='l1', trial=np.array([1., 3.]))]
    with pytest.raises(ValueError, match=_exactly(
            "neural:IT: part 'late' does not answer the presentations of part 'early': 'trial' differs first at "
            'presentation 1 (2.0); 2 and 2 presentations.')):
        join_events(IT, events)


class Name(str, Enum):
    A = 'a'         # equal to 'a', with the same hash; its str is 'Name.A'


@pytest.mark.parametrize('other, neuroids', [('a', None), ('Name.A', 2)])
def test_a_part_keeps_the_name_that_the_subject_gave(other, neuroids):
    """The names 'a' and Name.A are one part (its events differ in their layers: refused), 'Name.A' is another."""
    events = [_part(Name.A), _part(other, layer='l1')]
    if neuroids is None:
        with pytest.raises(ValueError, match='neuroid'):
            join_events(IT, events)
    else:
        assert join_events(IT, events).sizes['neuroid'] == neuroids
    session = Session([], [IT])
    for event in events:
        session.respond(event)
    assert list(session._part_layers[IT])[0] is Name.A and len(session._part_layers[IT]) == (neuroids or 1)


def _bare(name, dims=('presentation', 'neuroid'), **coords):
    return StreamEvent(IT, NeuroidAssembly(np.zeros((2,) * len(dims)), dims=list(dims), coords={
        'stimulus_id': ('presentation', IDS), 'neuroid_id': ('neuroid', [0, 1]), **coords}), None, {PART_KEY: name})


def test_a_part_with_no_layer_is_named_plainly():
    with pytest.raises(ValueError, match=_exactly(
            "the subject: part 'early' on neural:IT names no layer (no 'layer' coordinate on neuroid).")):
        join_events(IT, [_bare(PARTS[0])])


def test_parts_with_other_dimensions_or_coordinates_are_named_plainly():
    layer = {'layer': ('neuroid', ['l1', 'l1'])}
    binned = _bare(PARTS[1], ('presentation', 'neuroid', 'time_bin'), time_bin_start=('time_bin', [0, 1]),
                   time_bin_end=('time_bin', [1, 2]), **layer)
    with pytest.raises(ValueError, match=_exactly(
            "neural:IT: part 'late' has the dimensions ('presentation', 'neuroid', 'time_bin'), part 'early' "
            "('presentation', 'neuroid'); the parts of an answer have the same dimensions.")):
        join_events(IT, [_part(PARTS[0]), binned])
    with pytest.raises(ValueError, match=_exactly(
            "neural:IT: part 'late' and part 'early' differ in the presentation coordinate 'trial': only one of them "
            'has it.')):
        join_events(IT, [_part(PARTS[0], run=[1, 1]), _bare(PARTS[1], run=('presentation', [1, 1]),
                                                            trial=('presentation', [1, 2]), **layer)])


def test_an_object_that_is_no_event_is_shown_plainly():
    with pytest.raises(ValueError, match=_exactly(
            "A session carries only StreamEvent; got str_ 's0'. Wrap it as StreamEvent(channel, payload, t_ms).")):
        _check_is_event(S0)


# --- the other modules -------------------------------------------------------------------------------------------

def test_the_file_of_the_plan_loads_alone_and_refuses_as_in_the_package(tmp_path):
    source = Path(execution_plan.__file__).read_text(encoding='utf-8')
    use = "\ntry:\n    ExecutionPlan(0)\nexcept ValueError as error:\n    print(error)\n"
    done = subprocess.run([sys.executable, '-I', '-S', '-'], input=source + use, capture_output=True, text=True,
                          cwd=tmp_path)
    assert (done.returncode, done.stdout) == (
        0, 'n_extraction_presentations must be a positive integer, got 0\n'), done.stderr


def test_the_columns_of_a_table_are_shown_plainly():
    table = StimulusSet(pd.DataFrame({name: ['a'] for name in np.array(['stimulus_id', 'text'])}))
    with pytest.raises(ValueError, match=_exactly(
            "TaskContext.present names column 'word', which the stimulus table does not have; its columns are "
            "['stimulus_id', 'text'].")):
        task_input_channels(table, TaskContext(response=Text(), present=('text:word',)))


def test_repeated_stimuli_are_named_plainly_to_the_old_benchmark():
    table = pd.DataFrame({'stimulus_id': ['s0', 's0', 's1'], 'word': ['a', 'b', 'c']})
    with pytest.warns(UserWarning, match=_exactly(
            "1 stimulus_id(s) of the answer occur more than once in the presented table (for example ['s0']); the "
            'facade cannot tell which row an answer belongs to, so the answer reaches the old benchmark without the '
            'stimulus columns it lacks.')):
        assert _stimulus_columns({'stimulus_id': IDS}, table) == {}


def test_several_recorded_regions_are_shown_plainly():
    facade = object.__new__(LegacyBenchmarkFacade)
    facade._record = np.array(['V4', 'IT'])
    with pytest.raises(ValueError, match=_exactly(
            "look_at returns one region; several were requested (['V4', 'IT']). Use a session with one neural channel "
            "per region, for example stimulus_session(stimuli, ['neural:V4', 'neural:IT']).")):
        facade._neural_channel('look_at')


def test_stimuli_without_a_path_are_named_plainly():
    table = StimulusSet(pd.DataFrame({'stimulus_id': pd.Series(list(IDS), dtype=object), 'word': ['a', 'b']}))
    table.stimulus_paths = {}
    with pytest.raises(ValidationError, match=_exactly("x: Missing stimulus paths for IDs: ['s0', 's1']")):
        validate_stimulus_set(table, 'x')


def test_a_raw_value_that_cannot_be_set_is_logged_plainly(caplog):
    class Raw:
        def __setitem__(self, key, value):
            raise KeyError(S0)

    score = Score([1., 2.], coords={'aggregation': ['center', 'error']}, dims=['aggregation'])
    score.attrs[Score.RAW_VALUES_KEY] = Raw()
    with caplog.at_level(logging.DEBUG, logger='brainscore_core.metrics'):
        score[{'aggregation': np.int64(0)}] = np.float64(3)
    assert caplog.messages[-1] == "failed to set {'aggregation': 0}=3.0 on raw values: KeyError('s0')"


def test_a_failed_reduction_of_raw_values_is_logged_plainly(caplog):
    """``mean`` of a score goes through ``reduce`` on xarray 2022.3.0, and not on later xarray."""
    class Raw:
        def mean(self, *args, **kwargs):
            raise KeyError(S0)

        reduce = mean

    score = Score([1., 2.], coords={'aggregation': ['center', 'error']}, dims=['aggregation'])
    score.attrs[Score.RAW_VALUES_KEY] = Raw()
    with caplog.at_level(logging.DEBUG, logger='brainscore_core.metrics'):
        score.mean(_apply_raw=True)
    assert caplog.messages[-1] in [f"{name} on raw values failed: KeyError('s0')" for name in ('mean', 'reduce')]


def test_a_logged_number_keeps_the_text_of_an_f_string(caplog):
    """The f-string text of a float32 has the digits of its float64 value; its ``str`` has not."""
    class Raw:
        def __setitem__(self, key, value):
            raise KeyError('x')

    score = Score([1., 2.], coords={'aggregation': ['center', 'error']}, dims=['aggregation'])
    score.attrs[Score.RAW_VALUES_KEY] = Raw()
    with caplog.at_level(logging.DEBUG, logger='brainscore_core.metrics'):
        score[0] = np.float32(0.1)
    assert caplog.messages[-1] == "failed to set 0=0.10000000149011612 on raw values: KeyError('x')"


def test_a_value_in_the_form_of_an_f_string_field():
    assert [plain_repr(value, format) for value in (S0, np.float32(0.1), [S0], np.array(['a', 'b']))] == [
        's0', '0.10000000149011612', "['s0']", "['a' 'b']"]
