"""The public surface of core: each module that unified, vision or language import from states it in ``__all__``;
the drivers that sessions run on are in ``session_drivers``, not in the author's module ``streaming_helpers``."""
import importlib

import pytest

PUBLIC_MODULES = ('brainscore_core', 'contract', 'streaming', 'streaming_helpers', 'session_drivers', 'events',
                  'io_catalog', 'responses', 'response_formats', 'execution_plan', 'memory', 'compatibility',
                  'preflight', 'score_status', 'legacy_facade', 'time_axis', 'extraction_cache', 'environment', 'environment_check')


def _module(name):
    return importlib.import_module(name if name == 'brainscore_core' else f'brainscore_core.{name}')


@pytest.mark.parametrize('name', PUBLIC_MODULES)
def test_each_public_module_states_its_names(name):
    module = _module(name)
    assert isinstance(module.__all__, list) and module.__all__, name
    assert len(set(module.__all__)) == len(module.__all__), name
    missing = [entry for entry in module.__all__ if not hasattr(module, entry)]
    assert not missing and not [entry for entry in module.__all__ if entry.startswith('_')], (name, missing)


def test_the_author_module_holds_only_the_session_builders_and_readers():
    assert sorted(_module('streaming_helpers').__all__) == sorted([
        'stimulus_session', 'neural_response', 'behavioral_response', 'apply_state_change', 'environment_session',
        'run_environment', 'EnvironmentSource', 'drain_session_inputs', 'session_stimuli'])


def test_the_drivers_have_one_home():
    drivers = _module('session_drivers')
    assert sorted(drivers.__all__) == sorted([
        'drive_environment_session', 'send_outputs', 'demultiplex_neural_output', 'drive_behavior_session',
        'drive_behavior_session_streaming', 'drive_neural_session', 'drive_neural_session_streaming',
        'drive_state_change_session', 'stream_trials', 'measurement_settings', 'session_outputs',
        'behavior_stimuli_from_session', 'declared_only', 'drive_typed_session', 'refuse_variance',
        'task_input_channels'])
    helpers = _module('streaming_helpers')
    assert not [name for name in drivers.__all__ if hasattr(helpers, name)]
