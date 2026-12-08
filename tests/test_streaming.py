import pytest

from brainscore_core.streaming import (
    Session,
    StreamEvent,
    parse_channel,
)


def test_stream_event_construction():
    event = StreamEvent(channel="vision:image", payload={"id": "stim-0"}, t_ms=12.5)
    other = StreamEvent(channel="text", payload="caption", t_ms=13.0)

    assert event.channel == "vision:image"
    assert event.payload == {"id": "stim-0"}
    assert event.t_ms == 12.5
    assert event.meta == {}

    event.meta["presentation_id"] = "stim-0"
    assert other.meta == {}


@pytest.mark.parametrize(
    "name,expected",
    [
        ("vision", ("vision", None)),
        ("text", ("text", None)),
        ("skin_conductance", ("skin_conductance", None)),
        ("custom_channel1", ("custom_channel1", None)),
    ],
)
def test_parse_channel_valid_unaddressed(name, expected):
    assert parse_channel(name) == expected


@pytest.mark.parametrize(
    "name,expected",
    [
        ("neural:IT", ("neural", "IT")),
        ("neural:language_network", ("neural", "language_network")),
        ("neural:layer20[0:256]", ("neural", "layer20[0:256]")),
        ("neural:language_model.layers.20", ("neural", "language_model.layers.20")),
    ],
)
def test_parse_channel_valid_addressed(name, expected):
    assert parse_channel(name) == expected


@pytest.mark.parametrize(
    "name",
    [
        "",
        "Vision",
        "bad-family",
        "bad family",
        ":IT",
        "neural:",
        "neural::IT",
        "neural:IT:",
        "neural:bad address",
        "neural:bad!",
    ],
)
def test_parse_channel_invalid_names(name):
    with pytest.raises(ValueError):
        parse_channel(name)


def test_parse_channel_rejects_non_string():
    with pytest.raises(TypeError):
        parse_channel(None)


def test_session_is_one_concrete_class_over_a_source():
    assert not getattr(Session, "__abstractmethods__", None)
    assert "emit" not in Session.__dict__
    session = Session([StreamEvent(channel="text", payload="a", t_ms=0.0)])
    assert session.next_input().payload == "a"
    assert session.next_input() is None


def test_the_source_decides_batch_or_one_event_at_a_time():
    """Rule 4.7: vary the source. A list is one batch; any other source is a stream,
    with or without a stimulus table; the session has no flag of its own."""
    from brainscore_core.streaming import FixedSource, Source
    events = [StreamEvent(channel="text", payload="a", t_ms=0.0)]
    table = object()
    assert Session(events).streaming is False
    assert Session(tuple(events), stimuli=table).streaming is False
    assert Session(iter(events)).streaming is True
    assert Session(iter(events), stimuli=table).streaming is True
    assert Session(FixedSource(iter(events))).streaming is True
    assert Source.listed is False and FixedSource(events).listed is True
    with pytest.raises(TypeError):
        Session(events, streaming=True)
    with pytest.raises(AttributeError):
        Session(events).streaming = True


def test_session_drives_inputs_and_records_responses():
    inputs = [
        StreamEvent(channel="vision:image", payload="image-0", t_ms=0.0),
        StreamEvent(channel="instruction", payload="choose", t_ms=5.0),
    ]
    session = Session(inputs)

    assert session.next_input() is inputs[0]
    assert session.next_input() is inputs[1]
    assert session.next_input() is None

    output = StreamEvent(channel="behavior", payload="cat", t_ms=12.0)
    session.respond(output)

    assert session.emitted == [output]


def test_a_session_without_requested_outputs_still_checks_every_response():
    import pytest
    session = Session([])
    with pytest.raises(ValueError, match="failed the channel catalog"):
        session.respond(StreamEvent(channel="behavior", payload={"choice": "cat"}, t_ms=0.0))
    with pytest.raises(ValueError, match="closed list"):
        session.respond(StreamEvent(channel="behavior:unknown", payload="x", t_ms=0.0))
    assert session.emitted == []


def test_session_rejects_wrong_direction_at_construction():
    """Contract v3 rule 3.4: known inputs are validated before delivery."""
    import pytest
    from brainscore_core.streaming import Session, StreamEvent
    with pytest.raises(ValueError, match="registry direction"):
        Session([StreamEvent("behavior", "x", 0.0)])


def test_session_rejects_unregistered_family():
    import pytest
    from brainscore_core.streaming import Session, StreamEvent
    with pytest.raises(ValueError, match="No Input/Output Catalog entry"):
        Session([StreamEvent("not_a_family", 1, 0.0)])


def test_session_rejects_payload_type_mismatch():
    import pytest
    from brainscore_core.streaming import Session, StreamEvent
    with pytest.raises(ValueError, match="payload is int, not str"):
        Session([StreamEvent("text", 42, 0.0)])


def test_measurement_settings_are_a_saved_session_context_field():
    """A recorder that saves Session.context_fields keeps per-measurement settings."""
    from brainscore_core.streaming import Session, StreamEvent
    assert '_settings' in Session.context_fields
    assert Session(())._settings is None
    session = Session([StreamEvent('text', 'hello', None)], outputs=['behavior'])
    session._settings = {'number_of_trials': 7, 'require_variance': True}
    saved = {name: getattr(session, name) for name in Session.context_fields
             if getattr(session, name, None) is not None}
    assert saved['_settings'] == {'number_of_trials': 7, 'require_variance': True}
