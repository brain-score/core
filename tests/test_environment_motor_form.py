"""An environment session takes one motor form: its action channel (Contract Rules 3.7)."""
import pytest

from brainscore_core.streaming_helpers import environment_session


class _Unused:
    """An environment that must not be reset or stepped: the session is refused before."""
    def reset(self, *args, **kwargs):
        raise AssertionError('the environment was reset')

    def step(self, *args, **kwargs):
        raise AssertionError('the environment was stepped')


def test_a_second_motor_form_is_refused_before_any_step():
    with pytest.raises(ValueError, match=r"motor:pointer.*one motor form.*'motor:key'"):
        environment_session(_Unused(), ['motor:key', 'motor:pointer'], action_channel='motor:key')


def test_the_action_channel_beside_a_recording_is_accepted():
    session = environment_session(_Unused(), ['motor:key', 'neural:IT'], action_channel='motor:key')
    assert session.outputs == ('motor:key', 'neural:IT')
