"""The layers of an answer in parts (Contract Rule 6.1): each part names the layer of each neuroid, and no layer is
in two parts. A refused part changes no session state."""
import numpy as np
import pandas as pd
import pytest

from brainscore_core.contract import Subject
from brainscore_core.streaming import Session, StreamEvent
from brainscore_core.streaming_helpers import stimulus_session
from brainscore_core.supported_data_standards.brainio.assemblies import NeuroidAssembly
from brainscore_core.supported_data_standards.brainio.stimuli import StimulusSet


def _stimuli(n=2):
    stimuli = StimulusSet(pd.DataFrame({'stimulus_id': [f's{i}' for i in range(n)],
                                        'image_path': [f'/tmp/s{i}.png' for i in range(n)]}))
    stimuli.identifier = f'parts-{n}'
    return stimuli


def _part(ids, layers, width=2, named=True):
    names = [layer for layer in layers for _ in range(width)]
    coords = {'stimulus_id': ('presentation', list(ids)), 'neuroid_id': ('neuroid', list(range(len(names))))}
    if named:
        coords['layer'] = ('neuroid', names)
    return NeuroidAssembly(np.zeros((len(ids), len(names)), dtype='float32'), dims=['presentation', 'neuroid'],
                           coords=coords)


class Parted(Subject):
    """Answers neural:IT in the parts ``parts`` (part name -> (layers, named))."""
    identifier = 'parted'
    in_channels, out_channels, required_channels = {'vision:image'}, {'neural:IT'}, set()

    def __init__(self, parts):
        self.parts = parts

    def participate(self, session):
        ids = []
        while (event := session.next_input()) is not None:
            if 'stimulus_id' in (event.meta or {}):
                ids.append(event.meta['stimulus_id'])
        for name, (layers, named) in self.parts.items():
            session.respond(StreamEvent('neural:IT', _part(ids, layers, named=named), None, {'neuroid_part': name}))

    def reset(self):
        pass


def _run(parts):
    session = stimulus_session(_stimuli(), ['neural:IT'], layers_per_pass=1)
    Parted(parts).participate(session)
    return session.collect('neural:IT')


def test_disjoint_parts_are_joined():
    assert _run({'a': (['l0'], True), 'b': (['l1'], True)}).sizes['neuroid'] == 4


def test_a_layer_in_two_parts_is_refused_through_participate():
    with pytest.raises(ValueError, match="parted: part 'b' on neural:IT holds the layer 'l0' that part 'a' already "
                                         r"gave; the parts of an answer hold disjoint layers \(Contract Rules 6.1\)"):
        _run({'a': (['l0'], True), 'b': (['l1', 'l0'], True)})


def test_a_part_with_no_layer_is_refused_through_participate():
    with pytest.raises(ValueError, match=r"parted: part 'a' on neural:IT names no layer \(no 'layer' coordinate "
                                         "on neuroid\)"):
        _run({'a': (['l0'], False)})


def test_a_refused_part_changes_no_session_state():
    session = Session([], ['neural:IT'])
    session.respond(StreamEvent('neural:IT', _part(['a'], ['l0']), None, {'neuroid_part': 'p'}))
    with pytest.raises(ValueError, match='already gave'):
        session.respond(StreamEvent('neural:IT', _part(['a'], ['l0']), None, {'neuroid_part': 'q'}))
    # the refused part 'q' did not note its layer: a new part with another layer passes, and 'q' may come again
    session.respond(StreamEvent('neural:IT', _part(['a'], ['l1']), None, {'neuroid_part': 'q'}))
    assert session.collect('neural:IT').sizes['neuroid'] == 4


def test_the_rows_of_one_part_in_several_events_are_one_part():
    session = Session([], ['neural:IT'])
    for stimulus in ('a', 'b'):
        session.respond(StreamEvent('neural:IT', _part([stimulus], ['l0']), None, {'neuroid_part': 'p'}))
    assert session.collect('neural:IT').sizes['presentation'] == 2
