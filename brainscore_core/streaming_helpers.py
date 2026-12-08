"""Public session helpers: build a session, run a subject on it, read its outputs.

The implementations are grouped under ``_sessions``; import them from here. The drivers that answer a session
for an adapter or ``BrainScoreModel`` are in ``session_drivers``.
"""

from brainscore_core._sessions.buffered import (
    apply_state_change,
    behavioral_response,
    neural_response,
    stimulus_session,
)

from brainscore_core._sessions.environment import (
    EnvironmentSource,
    environment_session,
    run_environment,
)

from brainscore_core._sessions.payloads import (
    drain_session_inputs,
    session_stimuli,
)

__all__ = [
    'stimulus_session', 'neural_response', 'behavioral_response', 'apply_state_change', 'environment_session',
    'run_environment', 'EnvironmentSource', 'drain_session_inputs', 'session_stimuli',
]
