"""Old forms of the task and score surface are deleted (sheet 1, group G): ``TaskContext.label_set``, a benchmark's
``available_modalities``, the public ``settings`` of a session, ``na_score`` and ``STATUS_NA`` at the package root,
and the public ``InputEvent`` and ``OutputEvent``. The legacy facade still gives its measurement settings to the
subject, on the private ``_settings`` of its own session."""
import warnings

import numpy as np
import pandas as pd
import pytest

import brainscore_core
from brainscore_core.contract import Subject, TaskContext
from brainscore_core.legacy_facade import LegacyBenchmarkFacade
from brainscore_core.responses import Choice
from brainscore_core.session_drivers import measurement_settings
from brainscore_core.streaming import Session, StreamEvent
from brainscore_core.streaming_helpers import stimulus_session
from brainscore_core.supported_data_standards.brainio.assemblies import NeuroidAssembly
from brainscore_core.supported_data_standards.brainio.stimuli import StimulusSet


def _stimuli():
    stimuli = StimulusSet(pd.DataFrame({'stimulus_id': ['a', 'b'], 'image_path': ['/tmp/a.png', '/tmp/b.png']}))
    stimuli.identifier = 'old-forms'
    return stimuli


def test_a_task_has_no_label_list_beside_its_response():
    with pytest.raises(TypeError):
        TaskContext(task_type='probabilities', label_set=['a', 'b'])
    assert not hasattr(TaskContext(response=Choice(['a', 'b'])), 'label_set')


def test_a_session_takes_no_settings_argument():
    with pytest.raises(TypeError):
        Session([], ['neural:IT'], settings={'number_of_trials': 3})
    with pytest.raises(TypeError):
        stimulus_session(_stimuli(), ['neural:IT'], settings={'number_of_trials': 3})
    assert '_settings' in Session.context_fields and 'settings' not in Session.context_fields
    assert not hasattr(Session([]), 'settings')


class Recording(Subject):
    identifier = 'recording'
    in_channels, out_channels, required_channels = {'vision:image'}, {'neural:IT'}, set()

    def __init__(self):
        self.settings = []

    def participate(self, session):
        self.settings.append(measurement_settings(session))
        ids = [event.meta['stimulus_id'] for event in iter(session.next_input, None) if 'stimulus_id' in event.meta]
        rows = ids * 3
        session.respond(StreamEvent('neural:IT', NeuroidAssembly(
            np.zeros((len(rows), 2)), dims=['presentation', 'neuroid'],
            coords={'stimulus_id': ('presentation', rows), 'row': ('presentation', range(len(rows))),
                    'neuroid_id': ('neuroid', [0, 1]), 'layer': ('neuroid', ['l', 'l'])}), None))

    def reset(self):
        pass


def test_the_facade_gives_its_measurement_settings_to_the_subject():
    subject = Recording()
    facade = LegacyBenchmarkFacade(subject)
    facade.start_recording('IT', time_bins=[(70, 170)])
    facade.look_at(_stimuli(), number_of_trials=3, require_variance=True)
    assert {'number_of_trials': 3, 'require_variance': True}.items() <= subject.settings[0].items()


def test_a_benchmark_field_of_available_modalities_is_not_read():
    from types import SimpleNamespace
    from brainscore_core.compatibility import check_compatibility
    benchmark = SimpleNamespace(identifier='b', required_input_channels={'vision:image'},
                                requested_output_channels={'neural:IT'}, available_modalities={'audio'})
    with warnings.catch_warnings():
        warnings.simplefilter('error', DeprecationWarning)
        check_compatibility(Recording(), benchmark)


def test_the_package_root_and_the_events_module_keep_no_old_names():
    for name in ('na_score', 'STATUS_NA', 'InputEvent', 'OutputEvent'):
        assert not hasattr(brainscore_core, name), name
    from brainscore_core import events
    assert not hasattr(events, 'InputEvent') and not hasattr(events, 'OutputEvent')
