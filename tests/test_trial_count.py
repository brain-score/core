"""The trials an answer over ``presentation`` claims (Contract Rule 6.1): as many as the distinct stimuli it names,
with or without a part. A second whole-table answer is refused; an answer of each stimulus several times (a
Brain-Score 2.0 model asked ``require_variance``) is one answer per trial."""
import numpy as np
import pandas as pd
import pytest

from brainscore_core.streaming import StreamEvent
from brainscore_core.streaming_helpers import stimulus_session
from brainscore_core.supported_data_standards.brainio.assemblies import NeuroidAssembly
from brainscore_core.supported_data_standards.brainio.stimuli import StimulusSet


def _session(n=3):
    stimuli = StimulusSet(pd.DataFrame({'stimulus_id': [f's{i}' for i in range(n)],
                                        'image_path': [f'/tmp/s{i}.png' for i in range(n)]}))
    stimuli.identifier = f'trials-{n}'
    session = stimulus_session(stimuli, ['neural:IT'])
    while session.next_input() is not None:      # the subject reads every row first, then answers
        pass
    return session


def _answer(ids):
    return NeuroidAssembly(np.zeros((len(ids), 2)), dims=['presentation', 'neuroid'],
                           coords={'stimulus_id': ('presentation', list(ids)), 'row': ('presentation', range(len(ids))),
                                   'neuroid_id': ('neuroid', [0, 1]), 'layer': ('neuroid', ['l0', 'l0'])})


def test_a_second_whole_table_answer_is_refused():
    session = _session()
    session.respond(StreamEvent('neural:IT', _answer(['s0', 's1', 's2']), None))
    with pytest.raises(ValueError, match='answered twice'):
        session.respond(StreamEvent('neural:IT', _answer(['s0', 's1', 's2']), None))


def test_an_answer_of_each_stimulus_three_times_is_one_answer_per_trial():
    session = _session()
    session.respond(StreamEvent('neural:IT', _answer(['s0', 's1', 's2'] * 3), None))
    assert session.collect('neural:IT').sizes['presentation'] == 9
