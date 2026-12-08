"""The drivers that run a session: for the adapters of vision and language and for ``BrainScoreModel``.

Not a plugin surface: a model or benchmark plugin builds and reads sessions with ``streaming_helpers`` and answers
them in ``participate``. The implementations are in ``_sessions``.
"""
from brainscore_core._sessions.drivers import (
    demultiplex_neural_output,
    drive_behavior_session,
    drive_behavior_session_streaming,
    drive_neural_session,
    drive_neural_session_streaming,
    drive_state_change_session,
    drive_typed_session,
    measurement_settings,
    refuse_variance,
    stream_trials,
)
from brainscore_core._sessions.environment import drive_environment_session, send_outputs
from brainscore_core._sessions.payloads import behavior_stimuli_from_session, session_outputs
from brainscore_core._sessions.view import declared_only, task_input_channels

__all__ = [
    'demultiplex_neural_output', 'drive_behavior_session', 'drive_behavior_session_streaming', 'drive_neural_session',
    'drive_neural_session_streaming', 'drive_state_change_session', 'drive_typed_session', 'measurement_settings',
    'refuse_variance', 'stream_trials', 'drive_environment_session', 'send_outputs', 'behavior_stimuli_from_session',
    'session_outputs', 'declared_only', 'task_input_channels',
]
