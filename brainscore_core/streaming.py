"""Streaming primitives for the Unified Model Interface session contract."""

from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field
import re
from typing import Any, Callable, Iterable, Iterator, Mapping, Optional

from brainscore_core._evaluation.measures import note_response
from brainscore_core._messages import plain_repr
from brainscore_core.execution_plan import _positive_int

__all__ = [
    'StreamEvent', 'channel_declared', 'parse_channel', 'CONTROL_CHANNEL', 'BEGIN', 'RESPOND', 'END', 'END_REASONS',
    'begin_event', 'respond_event', 'end_event', 'STREAM_NAME_KEY', 'PART_KEY', 'NamedStreams', 'row_events',
    'events_row', 'Source', 'FixedSource', 'Session', 'join_events', 'check_response_formats', 'check_event',
]


_FAMILY_RE = re.compile(r"^[a-z][a-z0-9_]*$")
_ADDRESS_RE = re.compile(r"^[A-Za-z0-9_./\-\[\]:]+$")


@dataclass
class StreamEvent:
    channel: str
    payload: Any
    t_ms: Optional[float]  # None when an environment has no physical time scale.
    meta: dict = field(default_factory=dict)


def channel_declared(channel: str, declared) -> bool:
    """True when ``channel`` is one of the ``declared`` channels, by exact string.

    The one match rule for pre-flight and for the session input filter: a bare
    family such as ``vision`` does not stand for ``vision:image``.
    """
    return channel in declared


def parse_channel(name: str) -> tuple[str, str | None]:
    """Parse a channel name into ``(family, address)``.

    Channel names follow the channel grammar ``family`` or ``family:address``.
    Registry-specific meaning and payload validation are handled elsewhere.
    """
    if not isinstance(name, str):
        raise TypeError("channel name must be a string")

    if ":" in name:
        family, address = name.split(":", 1)
    else:
        family, address = name, None

    if not _FAMILY_RE.fullmatch(family):
        raise ValueError(
            "channel family must start with a lowercase letter and contain "
            "only lowercase letters, digits, and underscores"
        )

    if address is None:
        return family, None

    if (
        not address
        or address.startswith(":")
        or address.endswith(":")
        or not _ADDRESS_RE.fullmatch(address)
    ):
        raise ValueError(
            "channel address must be non-empty and contain only non-space "
            "address characters"
        )

    return family, address


# Control channel (input direction): one catalog entry whose payload is one of
# ``begin``, ``respond`` or ``end``. ``end`` carries ``meta['reason']``.
CONTROL_CHANNEL = 'control'
BEGIN, RESPOND, END = 'begin', 'respond', 'end'
_END = object()   # the end of a fixed source, distinct from a None item
END_REASONS = ('terminal', 'truncated', 'failure')


def begin_event(t_ms: Optional[float] = None) -> StreamEvent:
    """The control event that opens an episode."""
    return StreamEvent(CONTROL_CHANNEL, BEGIN, t_ms)


def respond_event(t_ms: Optional[float] = None) -> StreamEvent:
    """The control event that asks the subject to respond now."""
    return StreamEvent(CONTROL_CHANNEL, RESPOND, t_ms)


def end_event(reason: str, t_ms: Optional[float] = None) -> StreamEvent:
    """The control event that closes an episode, with why it closed."""
    if reason not in END_REASONS:
        raise ValueError(f"end reason must be one of {END_REASONS}; got {reason!r}")
    return StreamEvent(CONTROL_CHANNEL, END, t_ms, meta={'reason': reason})


def _with_trial_memory(events: Iterable[Any], memory: str = 'none') -> Iterator[Any]:
    """Mark the trials in ``events`` with ``begin`` / ``end('terminal')`` control events.

    A trial is the run of events of one stimulus-table row: events with
    ``meta['stimulus_index']`` that share ``meta['table_row']``
    (rows of one input column carry none) and name no input column twice.
    Events without ``meta['stimulus_index']`` are not trials and pass through. ``none`` wraps each trial in its own episode;
    ``history`` opens one episode at the first trial and closes it after the
    last event. Lazy: nothing is read ahead of the trial being wrapped.
    """
    from brainscore_core.contract import _TRIAL_MEMORIES
    if memory not in _TRIAL_MEMORIES:
        raise ValueError(f'trial_memory must be one of {_TRIAL_MEMORIES}; got {memory!r}')
    opened, key, columns = False, None, set()
    for event in events:
        meta = event.meta if isinstance(event, StreamEvent) else {}
        is_trial = 'stimulus_index' in meta
        new_key = meta.get('table_row')
        starts_row = is_trial and (new_key != key or meta.get('column') in columns)
        if memory == 'none' and opened and (starts_row or not is_trial):
            yield end_event('terminal')
            opened = False
        if is_trial and not opened:
            yield begin_event(event.t_ms)
            opened = True
        if is_trial:
            columns = {meta.get('column')} if starts_row else columns | {meta.get('column')}
            key = new_key
        yield event
    if opened:
        yield end_event('terminal')


# Closed-loop steps are rows: a plain mapping of channel -> payload. One stream
# per channel is ``row[channel] = payload``. Several named streams on one channel
# (two cameras) are ``row['vision:image'] = NamedStreams({'wrist': a, 'exterior': b})``;
# the events carry the name in ``meta[STREAM_NAME_KEY]`` and the receiving side
# regroups them. Episode signals are not row keys: ``begin`` and ``end(reason)``
# are control events, and ``reward`` is an input channel of its own.
STREAM_NAME_KEY = 'camera'

# A neural answer in parts names its part here (``Session(..., layers_per_pass=...)``).
PART_KEY = 'neuroid_part'


class NamedStreams(dict):
    """Marks a row payload as several named streams on one channel."""


def row_events(row: Mapping[str, Any], t_ms: Optional[float] = None,
               meta: Optional[Mapping[str, Mapping]] = None,
               **common_meta: Any) -> list[StreamEvent]:
    """The events of one row: one per channel, one per name for ``NamedStreams``.

    ``meta`` maps a channel to extra event meta (for example ``{'reward':
    {'discount': 0.99}}``); ``common_meta`` goes on every event.
    """
    events = []
    for channel, payload in row.items():
        parse_channel(channel)
        own = {**common_meta, **(meta or {}).get(channel, {})}
        if isinstance(payload, NamedStreams):
            events.extend(StreamEvent(channel, value, t_ms, {**own, STREAM_NAME_KEY: name})
                          for name, value in payload.items())
        else:
            events.append(StreamEvent(channel, payload, t_ms, own))
    return events


def events_row(events: Iterable[StreamEvent]) -> dict:
    """The row of one step: events on one channel with names become ``{name: payload}``.

    Control events are skipped. Two unnamed events on one channel are an error.
    """
    row: dict = {}
    for event in events:
        if event.channel == CONTROL_CHANNEL:
            continue
        name = event.meta.get(STREAM_NAME_KEY)
        if name is not None:
            row.setdefault(event.channel, {})[name] = event.payload
        elif event.channel in row:
            raise ValueError(f'Two events on channel {event.channel!r} in one step; '
                             f'name them with meta[{STREAM_NAME_KEY!r}].')
        else:
            row[event.channel] = event.payload
    return row


class Source:
    """Where a session's input events come from.

    ``next_input`` returns the next event, or ``None`` at end of input. It is
    synchronous: a live source waits for its next event or raises on timeout;
    temporary unavailability must not return ``None``. ``respond`` receives each
    subject response, so a closed-loop source can advance on it; fixed input
    ignores it. A source may return the event the session should keep in place of
    the response (a receipt). ``complete`` says whether the input ran to the end of
    its episode; ``history_limit`` bounds how many responses the session keeps.
    ``checked`` says the source already checked its events against the catalog;
    otherwise the session checks each event as it delivers it. ``listed`` says
    the events are a finite list known up front: a subject may answer them in one
    call. Any other source is answered one event at a time.
    """
    checked: bool = False
    listed: bool = False
    complete: bool = True
    history_limit: Optional[int] = None

    def next_input(self) -> Optional[StreamEvent]:
        raise NotImplementedError

    def respond(self, event: StreamEvent) -> Optional[StreamEvent]:
        """Receive a subject response. A no-op for fixed input."""
        return None

    def close(self) -> None:
        """Release what the source holds. A no-op for fixed input."""

    @contextmanager
    def observe_actions(self, callback: Callable):
        """Call ``callback(event)`` for each action proposal and receipt the source
        records. A no-op for a source that records none."""
        yield


class FixedSource(Source):
    """Input that does not depend on responses: any iterable of events.

    A list or tuple is known up front, so it is checked against the channel
    catalog now (rule 3.4). A lazy iterator is read one event at a time and is
    never materialized; the session checks each event when it delivers it.
    """

    def __init__(self, events: Iterable[Any] = ()) -> None:
        if isinstance(events, (list, tuple)):
            _validate_inputs(events)
            self.checked = True
            self.listed = True
        self._events: Iterator[Any] = iter(events)

    def next_input(self) -> Optional[StreamEvent]:
        event = next(self._events, _END)
        if event is None:
            # A None item is not the end of the input: refuse it, never stop early.
            _check_is_event(event)
        return None if event is _END else event


class Session(Source):
    """Input delivery, requested outputs, task settings, and result collection.

    ``source`` is a ``Source`` or any iterable of events (made a ``FixedSource``).
    The source decides the delivery: a listed source is one batch, any other is
    answered one event at a time. The other arguments are the common
    configuration consumed by ``BrainScoreModel`` and experiment replay; a
    stimulus table or task is kept on the session so the batch drivers can
    answer it in one ``process`` call.

    ``complete`` asks the source whether the inputs ran to the end of the episode.
    Fixed inputs are always complete; a closed-loop source stays False until a
    terminal step. Runners must not accept an incomplete session as a measurement.
    """
    context_fields = ('outputs', 'stimuli', 'task',
                      'time_bins', 'layers_per_pass', 'streaming', '_settings')

    def __init__(self, source: Any, outputs: Optional[Iterable[str]] = None,
                 task: Any = None, *, stimuli: Any = None, time_bins: Any = None,
                 layers_per_pass: Optional[int] = None) -> None:
        self.source = source if isinstance(source, Source) else FixedSource(source)
        self.outputs: Optional[tuple[str, ...]] = None
        if outputs is not None:
            if isinstance(outputs, str):
                raise TypeError('outputs must be a sequence of channel names.')
            self.outputs = tuple(outputs)
            from .io_catalog import form_problem
            for channel in self.outputs:
                parse_channel(channel)
                problem = form_problem(channel)
                if problem:
                    raise ValueError(f'A session cannot request {problem}')
        self.task = task
        check_response_formats(self.outputs, task)
        self.stimuli = stimuli
        # True only when the source presents exactly the rows of ``stimuli``, in order
        # (``stimulus_session`` states it). A source given here with a table does not:
        # a subject then reads each batch, not the table, to decide how it answers.
        self.presents_table = False
        self.time_bins = time_bins
        # A measurement setting, as time_bins: answer a neural channel in parts of at most this many
        # layers (meta['neuroid_part']), so that a caller that reads the parts as they come holds one
        # part at a time. None (the default): one answer. A subject may answer in one event anyway.
        # The one check of ExecutionPlan.layers_per_pass too (a NumPy integer is an integer).
        self.layers_per_pass = None if layers_per_pass is None else _positive_int(layers_per_pass, 'layers_per_pass')
        # Per-measurement settings the legacy facade sets on its own session (trial count, variance
        # request, recording type, legacy text); read by measurement_settings. None when it has none.
        self._settings = None
        # The state changes the subject received and has not answered yet; each
        # perturbation response is read against its own request.
        self._pending_changes: list = []
        self.dropped = 0
        # The identifier of the subject that claimed the session (the Subject base sets it), for the words of a
        # refused response; None: a respond outside participate ('the subject').
        self._subject = None
        self.emitted: list[StreamEvent] = []
        self._declared: Optional[frozenset] = None
        self._control = False
        self._trial = 0
        self._rows: list = []
        self._row_trials: dict = {}  # row label -> trial numbers, ascending
        self._read_all = False
        self._answered: set = set()
        self.one_answer_per_trial = False
        self._parted: dict = {}         # channel -> whether its answers carry meta['neuroid_part']
        self._part_layers: dict = {}    # channel -> {part: the layers it gave}
        self._observers: list[tuple] = []
        self._rewriters: list[Any] = []
        # In a session without a table: the respond signals of the current episode
        # and the answer rows of each addressed behavior channel since its begin.
        self._signals = 0
        self._signal_answers: dict = {}

    @property
    def streaming(self) -> bool:
        """Answer one event at a time: the source is not a list known up front."""
        return not self.source.listed

    def declare_inputs(self, channels: Iterable[str]) -> 'Session':
        """Keep only the inputs a subject declares; the ``Subject`` base calls this with its ``in_channels``.

        Events on other channels are skipped (exact match, see ``channel_declared``),
        and the stimulus table loses the columns that feed undeclared channels. The
        task the subject sees loses the ``present`` entries of those inputs, so a
        trial shows only the parts the subject takes in; the caller's task is not
        changed. Control events pass only when ``control`` is declared; a session
        that was never given a declaration delivers no control events. A second
        call narrows further. Returns ``self``.
        """
        from brainscore_core._sessions.view import _declared_task, declared_only
        declared = frozenset(channels)
        self._declared = declared if self._declared is None else self._declared & declared
        self._control = CONTROL_CHANNEL in self._declared
        self.task = _declared_task(self.task, self.stimuli, self._declared)
        self.stimuli = declared_only(self.stimuli, self._declared)
        return self

    def _request_control(self, driver: str) -> None:
        """For a driver that needs the control signals: refuse a session whose subject
        did not declare ``control`` (rule 4.6), including one never given a declaration."""
        if not self._control:
            raise ValueError(f"{driver} needs the 'control' input. Add 'control' to the "
                             "subject's in_channels (the Subject base declares them before "
                             "participate runs) and answer on the respond signal; a driver "
                             "called on a raw session needs session.declare_inputs(...) with "
                             "'control' first.")

    @contextmanager
    def observe(self, on_input: Optional[Callable] = None, on_output: Optional[Callable] = None,
                on_error: Optional[Callable] = None, on_action: Optional[Callable] = None):
        """Call ``on_input(event)`` for every event the source delivers, before the
        input filter, and ``on_output(event)`` for every response, before it is kept.
        ``on_error(event, error)`` runs when the source cannot accept a response.
        ``on_action(event)`` runs for each action proposal and receipt the source
        records, including a rejected or unknown-status one; a receipt is also the
        response ``on_output`` gets, as the same object."""
        hooks = (on_input, on_output, on_error)
        self._observers.append(hooks)
        try:
            with (self.source.observe_actions(on_action) if on_action else nullcontext()):
                yield self
        finally:
            self._observers.remove(hooks)

    @contextmanager
    def rewriting_responses(self, rewrite: Callable[[StreamEvent], StreamEvent]):
        """Pass every response through ``rewrite(event) -> event`` while the block runs."""
        self._rewriters.append(rewrite)
        try:
            yield self
        finally:
            self._rewriters.remove(rewrite)

    def _notify(self, index: int, *args: Any) -> None:
        for hooks in tuple(self._observers):
            if hooks[index] is not None:
                hooks[index](*args)

    def next_input(self) -> Optional[StreamEvent]:
        while (event := self.source.next_input()) is not None:
            _check_is_event(event)
            # A listed source was checked when the session was built, but a list
            # can change after that: a control signal is checked again here.
            if not self.source.checked or event.channel == CONTROL_CHANNEL:
                from . import io_catalog
                check_event(event, io_catalog.INPUT)
            self._notify(0, event)
            if event.channel == CONTROL_CHANNEL:
                # Read before the input filter: a subject that does not declare
                # control still owes an answer to each respond signal.
                if event.payload in (BEGIN, END):
                    self._close_episode()
                elif event.payload == RESPOND:
                    if self.stimuli is not None:
                        raise ValueError(
                            "A session with a stimulus table defines its trials by the table's "
                            "rows; its source cannot also send 'respond' signals. Use a table "
                            "or respond signals, not both.")
                    self._signals += 1
                if event.payload == BEGIN:
                    self._trial += 1
                    self._rows.append(None)
                    self._row_trials.setdefault(None, []).append(self._trial)
                if self._control:
                    return event
            elif self._declared is None or channel_declared(event.channel, self._declared):
                self._note_row(event)
                self._note_state_change(event)
                return event
        self._read_all = True
        self._close_episode()
        return None

    def _close_episode(self) -> None:
        """Store a missing trial for each respond signal of the episode that got no answer.

        Each requested addressed behavior channel owes one answer row per respond
        signal; the rows it lacks are stored, in event order, when the episode ends.
        """
        signals, answers = self._signals, self._signal_answers
        self._signals, self._signal_answers = 0, {}
        if not signals:
            return
        from .response_formats import _signal_missing
        for channel in self.outputs or ():
            if _addressed_behavior(channel):
                for _ in range(signals - answers.get(channel, 0)):
                    missing = StreamEvent(channel, _signal_missing(channel, self, 1), None,
                                          {'missing': True})
                    self._keep(missing, missing)

    def _note_state_change(self, event: StreamEvent) -> None:
        from .events import StateChange
        if isinstance(event.payload, StateChange):
            self._pending_changes.append(event.payload)

    def _request_for(self, event: StreamEvent) -> Any:
        """The state change a perturbation response answers, or None.

        A response that names a handle answers the reset of that handle, else the
        oldest apply request. A response with no handle answers the only pending
        request; with several pending it is ambiguous and is refused.
        """
        if event.channel != 'perturbation':
            return None
        from .events import PerturbationApplied
        pending = self._pending_changes
        handle = event.payload.handle_id if isinstance(event.payload, PerturbationApplied) else None
        handle = handle or event.meta.get('handle_id')
        if handle is not None:
            request = next((r for r in pending if r.kind == 'reset' and r.handle_id == handle), None)
            if request is None and event.meta.get('kind') != 'reset':
                request = next((r for r in pending if r.kind != 'reset'), None)
        elif len(pending) > 1:
            raise ValueError("A perturbation response without a handle cannot tell which of "
                             f"{len(pending)} pending state changes it answers; put the handle "
                             "in the PerturbationApplied payload or in meta['handle_id'].")
        else:
            request = pending[0] if pending else None
        if request is not None:
            pending.remove(request)
        return request

    def _note_row(self, event: StreamEvent) -> None:
        # The row identity of the open trial: its first stimulus event names it.
        meta = event.meta
        if self._rows and self._rows[-1] is None and 'stimulus_index' in meta:
            label = meta['stimulus_index']
            self._rows[-1] = label
            self._row_trials[None].pop()
            try:
                self._row_trials.setdefault(label, []).append(len(self._rows))
            except TypeError:  # unhashable label: found by a scan in _trials_named
                pass

    @property
    def complete(self) -> bool:
        return self.source.complete

    def close(self) -> None:
        self.source.close()

    def __enter__(self) -> 'Session':
        return self

    def __exit__(self, *exc) -> bool:
        self.close()
        return False

    def respond(self, event: StreamEvent) -> None:
        """Accept one subject response.

        When outputs were requested, the response must be on one of them (exact
        string match). Every response must pass the catalog check for its channel,
        also when no outputs were requested (``None``); otherwise it raises
        ``ValueError`` and nothing is kept. The source gets the response as the
        subject sent it. The observers get what the source accepted: its receipt
        when it returns one, else the response as sent. ``emitted`` holds the stored
        form: on an addressed ``behavior`` channel a cell is stored as its checked
        row (a dict with the trial's values, coordinates, state and record) and an
        assembly in the schema of its format; ``collect`` gives the channel's answers
        as one assembly in that schema (``response_formats``). A missing row the
        session adds also reaches the observers and ``emitted`` (``meta['missing']``).

        A subject that answers one trial with one cell (a str, a 1-D array or
        one number on ``behavior:<format>``) names two keys in ``event.meta``:
        ``stimulus_id``, the trial's row, in a table session; and ``units``
        (``'ms'`` or ``'monotone'``) for a ``behavior:rt`` cell::

            session.respond(StreamEvent('behavior:rt', 412.0, None,
                                        {'stimulus_id': 's0', 'units': 'ms'}))
        """
        if not isinstance(event, StreamEvent):
            raise TypeError("event must be a StreamEvent")
        for rewrite in tuple(self._rewriters):
            event = rewrite(event)
        if self.outputs is not None and event.channel not in self.outputs:
            raise ValueError(f"response on {event.channel!r} was not requested; "
                             f"requested: {list(self.outputs)}")
        from . import io_catalog
        check_event(event, io_catalog.OUTPUT, session=self)
        parted, new_part = self._check_part(event)
        answered = self._check_answered_once(event)
        request = self._request_for(event)
        try:
            # The source and the observers get the response as the subject sent it.
            kept = self.source.respond(event)
        except BaseException as error:
            self._notify(2, event, error)
            raise
        # The checks change the session only for a response the source accepted.
        self._parted.setdefault(event.channel, parted)
        if new_part is not None:
            self._part_layers.setdefault(event.channel, {})[new_part[0]] = new_part[1]
        self._answered.update(answered)
        kept = event if kept is None else kept
        stored = kept
        if _addressed_behavior(event.channel):
            # What core stores is packaged by the one schema path, from what the
            # source accepted (its receipt, when it gives one); the source got the action.
            from .response_formats import _store
            payload = _store(event.channel, kept.payload, kept, self)
            stored = StreamEvent(event.channel, payload, kept.t_ms, kept.meta)
            rows = 1 if isinstance(payload, dict) else payload.sizes['presentation']   # a cell's row
            self._signal_answers[event.channel] = self._signal_answers.get(event.channel, 0) + rows
        self._keep(stored, kept, request)

    def _keep(self, stored: StreamEvent, observed: StreamEvent, request: Any = None) -> None:
        """Keep one response: tell the observers, note it, store it within the history limit."""
        self._notify(1, observed)
        note_response(stored, request, session=self)   # the first one also notes the session
        self.emitted.append(stored)
        limit = self.source.history_limit
        if limit is not None and len(self.emitted) > limit:
            del self.emitted[0]
            self.dropped += 1

    def _check_part(self, event: StreamEvent) -> tuple:
        """Refuse a malformed ``meta['neuroid_part']``: a part that is not a non-empty ``str``, a part on a
        channel that is not neural, a part that is not an assembly over ``presentation`` and ``neuroid`` with a
        ``layer`` coordinate, and, on one channel, an answer with a part beside one without; on the first event of
        a part, a layer that another part of the channel already gave (Contract Rules 6.1). Returns whether the
        answer has a part and, for the first event of a part, ``(part, its layers)``; the session notes them only
        after the source accepts the answer."""
        who = self._subject or 'the subject'
        part = _part_of(event.channel, event, who)
        _check_not_mixed(event.channel, self._parted.get(event.channel, part is not None), part is not None)
        given = self._part_layers.get(event.channel, {})
        if part is None or part in given:
            return part is not None, None
        import numpy as np
        layers = set(np.unique(np.asarray(event.payload['layer'].values).astype(str)))
        for other, held in given.items():
            twice = sorted(layers & held)
            if twice:
                raise ValueError(f"{who}: part {plain_repr(part)} on {event.channel} holds the layer "
                                 f"{plain_repr(twice[0])} that part {plain_repr(other)} already gave; the parts of an "
                                 "answer hold disjoint layers (Contract Rules 6.1).")
        return True, (part, layers)

    def _check_answered_once(self, event: StreamEvent) -> list:
        """Refuse a second answer for one trial on one channel (one part of the trial, when the answer
        names its ``meta['neuroid_part']``).

        Only a stimulus session with ``trial_memory='none'`` marks its trials, so
        only it sets ``one_answer_per_trial``. An answer belongs to the trial
        named by the ``stimulus_index`` in its meta, which is how a subject that
        reads every row first answers each row later. A label that repeats across
        rows names the open trial if it has the label, else the first trial with
        it not yet answered. With no such identity it
        belongs to the trial open now (the latest ``begin``); once the subject
        has read every event it is a delayed answer and belongs to the first
        trial not yet answered on that channel, so delayed answers must come in
        row order. A session read by a batch driver (no events read) is not checked.
        An answer over ``presentation`` (with or without a part), given after every
        event was read, answers as many trials as the distinct stimuli it names (its
        presentations when it names none): the first ones of its part not yet
        answered. Distinct, not rows: a Brain-Score 2.0 model asked for variance
        gives each stimulus several rows.
        Returns the ``(trial, answer)`` pairs; the session notes them only after the
        source accepts the answer.
        """
        if not (self.one_answer_per_trial and self._trial):
            return []
        trial = self._trial
        answer = (event.channel, (event.meta or {}).get(PART_KEY))
        rows = _stimuli_named(event.payload)
        if event.meta and 'stimulus_index' in event.meta:
            # The label can repeat across rows: prefer the open trial, then
            # the first trial with this label not yet answered on the channel.
            known = self._trials_named(event.meta['stimulus_index'])
            free = [t for t in known if (t, answer) not in self._answered]
            if known:
                trial = (self._trial if self._trial in free else
                         free[0] if free else known[-1])
        elif self._read_all:
            free = [t for t in range(1, self._trial + 1) if (t, answer) not in self._answered]
            if rows > 1:
                if len(free) < rows:
                    where = '' if answer[1] is None else f' in part {plain_repr(answer[1])}'
                    raise ValueError(f"Channel {event.channel!r} was answered twice{where}: "
                                     f"{rows} stimuli, {len(free)} trials not yet answered{where and ' in that part'}. "
                                     "Answer each requested channel once per trial (once per part).")
                return [(t, answer) for t in free[:rows]]
            trial = free[0] if free else trial
        if (trial, answer) in self._answered:
            if answer[1] is None:
                raise ValueError(f"Channel {event.channel!r} was answered twice for trial {trial}. "
                                 "Answer each requested channel once per trial.")
            raise ValueError(f"Channel {event.channel!r} was answered twice for trial {trial} in part "
                             f"{plain_repr(answer[1])}. Answer each requested channel once per trial (once per part).")
        return [(trial, answer)]

    def _trials_named(self, label: Any) -> list:
        """The trial numbers whose row has this label, in order."""
        try:
            if label != label:  # a null label that is not equal to itself matches no row
                return []
            return self._row_trials.get(label, [])
        except TypeError:  # unhashable label
            return [i + 1 for i, row in enumerate(self._rows) if row == label]

    def collect(self, channel: Optional[str] = None) -> Any:
        """Return the responses, shaped by the channel family.

        ``neural`` and ``behavior`` give an assembly (one, or all concatenated along
        ``presentation``); an addressed ``behavior`` channel gives its stored answer, rows
        in the order they arrived, and, once a session built from a table has delivered
        every input, a missing row for each table row with no answer (stored once, as a
        response). The missing table rows need a driver that reads the source to its
        end (``next_input`` returns None); a driver that reads ``stimuli`` without
        reading the inputs gets no missing rows. ``perturbation`` gives its single payload (or the
        ``handle_id``); any other channel gives its events. With no channel: the
        events when nothing was requested, one result for one requested channel,
        else a dict keyed by requested channel.
        """
        if channel is None:
            channels = self.outputs
            if not channels:
                return list(self.emitted)
            if len(channels) == 1:
                return self.collect(channels[0])
            return {name: self.collect(name) for name in channels}
        if _addressed_behavior(channel) and self._read_all and self.stimuli is not None:
            # The session is complete: a table row with no answer is a missing trial.
            from .response_formats import _table_missing
            template = next((e.payload for e in self.emitted if e.channel == channel), None)
            missing = _table_missing(channel, self, template)
            if missing is not None:
                event = StreamEvent(channel, missing, None, {'missing': True})
                self._keep(event, event)
        if self.dropped:
            raise RuntimeError(
                f"history_limit={self.source.history_limit} dropped {self.dropped} "
                "response(s); stream them with observe() instead of collect()")
        events = [event for event in self.emitted if event.channel == channel]
        if _addressed_behavior(channel) and events:
            from .response_formats import _collect
            return _collect(channel, [event.payload for event in events])
        family, _ = parse_channel(channel)
        if family in ('neural', 'behavior') or not events:
            return join_events(channel, events)
        if family == 'perturbation':
            if len(events) != 1:
                raise ValueError(f"Expected one emitted event for channel {channel!r}; got {len(events)}.")
            event = events[0]
            return event.payload if event.payload is not None else event.meta.get('handle_id')
        return events


def _stimuli_named(payload) -> int:
    """The trials an answer claims: the distinct ``stimulus_id`` values of an answer over ``presentation`` (its
    presentations when it names none), else 1 (a cell or a row of one trial)."""
    sizes = getattr(payload, 'sizes', None)
    if sizes is None or 'presentation' not in sizes:
        return 1
    try:
        import pandas as pd
        return max(1, int(pd.unique(payload['stimulus_id'].values).size))
    except KeyError:
        return int(sizes['presentation'])


def _part_of(channel: str, event: StreamEvent, who: str = 'the subject') -> Optional[str]:
    """The part an answer names (``meta[PART_KEY]``), or None. Refuses a malformed part: not a non-empty
    ``str``, on a channel that is not neural, on a payload that is not an assembly over ``presentation`` and
    ``neuroid``, or one that names no layer (a ``layer`` coordinate on ``neuroid``)."""
    meta = event.meta or {}
    if PART_KEY not in meta:
        return None
    part = meta[PART_KEY]
    if not isinstance(part, str) or not part:
        raise ValueError(f"meta[{PART_KEY!r}] must be a non-empty str; got {plain_repr(part)}.")
    if parse_channel(channel)[0] != 'neural':
        raise ValueError(f"meta[{PART_KEY!r}] is a part of the neuroids of a neural answer; "
                         f"{channel!r} is not a neural channel.")
    if not {'presentation', 'neuroid'} <= set(getattr(event.payload, 'dims', ())):
        raise ValueError(f"{channel}: an answer in parts is an assembly over presentation and "
                         f"neuroid; got {type(event.payload).__name__} with dims "
                         f"{getattr(event.payload, 'dims', None)}.")
    try:
        layer = event.payload['layer']
    except KeyError:
        layer = None
    if getattr(layer, 'dims', None) != ('neuroid',):
        raise ValueError(f"{who}: part {plain_repr(part)} on {channel} names no layer "
                         "(no 'layer' coordinate on neuroid).")
    return part


def _check_not_mixed(channel: str, parted: bool, has_part: bool) -> None:
    if parted != has_part:
        raise ValueError(f"Channel {channel!r} has answers with meta[{PART_KEY!r}] and answers "
                         "without it. Answer a channel in parts or in one event per trial, not both.")


def join_events(channel: str, events: list) -> Any:
    """The answers (``StreamEvent``s) of one ``neural`` or ``behavior`` channel as one assembly, as
    ``Session.collect`` joins them; for a caller that reads the events as they come (``observe``) and joins
    them itself, for example one part at a time. Every event must be on ``channel``. A behavior channel with a
    format (``behavior:choice``) is refused: only ``Session.collect`` joins its checked and stored answers.

    Answers in parts (``meta[PART_KEY]``) are joined by ``_join_parts``. Other answers that are assemblies over
    ``presentation`` are joined along ``presentation``; a neural answer with ``join='exact'`` (equal coordinates on
    every other axis, or ``ValueError``), a behavior answer of one record. Raw answers of one trial are rows:
    a neural row is a 1-D array (a 0-d value is one neuroid), named by its ``meta['stimulus_id']``.
    """
    if not events:
        raise ValueError(f'No emitted events for channel {channel!r}.')
    family, _ = parse_channel(channel)
    if family not in ('neural', 'behavior'):
        raise ValueError(f'join_events joins neural and behavior answers; got the channel {channel!r}.')
    if _addressed_behavior(channel):
        raise ValueError(f'{channel}: only Session.collect joins the answers of a behavior channel with a '
                         'format, since the session checks and stores each answer in its schema.')
    for event in events:
        if event.channel != channel:
            raise ValueError(f'join_events({channel!r}): an event is on the channel {event.channel!r}.')
    parts = [_part_of(channel, event) for event in events]      # the checks of a session, for a direct call
    if any(part is not None for part in parts):
        for part in parts:
            _check_not_mixed(channel, True, part is not None)
        return _join_parts(channel, events)
    from brainscore_core._sessions.payloads import _collect_behavior_events, _collect_neural_events
    if all('presentation' in getattr(event.payload, 'dims', ()) for event in events):
        if len(events) == 1:
            return events[0].payload
        import xarray as xr
        payloads = [event.payload for event in events]
        if family == 'behavior':
            from .response_formats import _check_one_record
            _check_one_record(channel, payloads)
            return xr.concat(payloads, dim='presentation', coords='different', compat='equals', join='outer')
        return xr.concat(payloads, dim='presentation', coords='different', compat='equals', join='exact')
    return _collect_neural_events(channel, events) if family == 'neural' else _collect_behavior_events(events)


def _join_parts(channel: str, events: list) -> Any:
    """The answers of a channel given in parts (``meta['neuroid_part']``), as one assembly.

    The events of each part are joined along ``presentation`` in arrival order; the parts, in the order of
    their first arrival, are joined along ``neuroid``. Every part must answer the same presentations in the
    same order, or this raises and names the first presentation that differs.
    """
    import xarray as xr
    by_part: dict = {}
    for event in events:
        by_part.setdefault(event.meta[PART_KEY], []).append(event.payload)
    # join='exact': the events of a part, and then the parts, must have equal coordinates on every other axis.
    joined = {part: payloads[0] if len(payloads) == 1 else xr.concat(
                  payloads, dim='presentation', coords='different', compat='equals', join='exact')
              for part, payloads in by_part.items()}
    (first, reference), *others = joined.items()
    shown = _presentations(reference)
    for part, payload in others:
        if set(payload.dims) != set(reference.dims):
            raise ValueError(f"{channel}: part {plain_repr(part)} has the dimensions {payload.dims}, part "
                             f"{plain_repr(first)} {reference.dims}; the parts of an answer have the same dimensions.")
        other = _presentations(payload)
        for name in sorted(set(shown) | set(other), key=lambda name: (name == 'presentation', name)):
            if name not in shown or name not in other:
                raise ValueError(f"{channel}: part {plain_repr(part)} and part {plain_repr(first)} differ in the "
                                 f"presentation coordinate {name!r}: only one of them has it.")
            a, b = shown[name], other[name]
            if not a.equals(b):
                at = next((i for i in range(min(len(a), len(b))) if not a[i:i + 1].equals(b[i:i + 1])),
                          min(len(a), len(b)))
                raise ValueError(f"{channel}: part {plain_repr(part)} does not answer the presentations of part "
                                 f"{plain_repr(first)}: {name!r} differs first at presentation {at} "
                                 f"({plain_repr(a[at] if at < len(a) else b[at])}); "
                                 f"{len(a)} and {len(b)} presentations.")
    return xr.concat(list(joined.values()), dim='neuroid', coords='different', compat='equals',
                     join='exact') if others else reference


def _presentations(payload) -> dict:
    """Every coordinate on ``presentation`` (the index, its levels and the other coordinates) as a
    ``pandas.Index``, so that missing values compare equal."""
    import pandas as pd
    index = payload.indexes['presentation'] if 'presentation' in payload.indexes else None
    names = {name: pd.Index(payload[name].values) for name, coordinate in payload.coords.items()
             if coordinate.dims == ('presentation',)}
    if isinstance(index, pd.MultiIndex):
        names.update({level: index.get_level_values(level) for level in index.names})
    return names


def _addressed_behavior(channel: str) -> bool:
    from .response_formats import _format
    return _format(channel) is not None


def check_response_formats(outputs: Optional[Iterable[str]], task: Any) -> None:
    """Refuse an addressed behavior format that the task's response does not name (rule 3.4).

    Only a task with a response is checked; bare ``behavior`` and other families
    are not. The request of the benchmark is malformed, so this is a ``ValueError``.
    A session runs it when it is built; a runner that refuses earlier calls it too.
    """
    response = getattr(task, 'response', None)
    if outputs is None or response is None:
        return
    given = tuple(response.channels)
    unnamed = [c for c in outputs if c.startswith('behavior:') and c not in given]
    if unnamed:
        raise ValueError(f"{unnamed} requested, but the task's response "
                         f"{type(response).__name__} answers only on {list(given)}; "
                         f"ask for those or change the response.")


def check_event(event: StreamEvent, direction: str, session: Any = None) -> None:
    """Raise ``ValueError`` unless ``event`` passes the channel catalog.

    The channel must be a catalog family, addressed as the family allows, used in
    ``direction`` (``io_catalog.INPUT`` or ``OUTPUT``), and its payload must pass
    the family's type, ndim, dtype and validator checks. An entry with none of
    those checks nothing. An input control event skips the payload checks; its
    payload must be one of ``begin``, ``respond`` or ``end``. ``session`` is the
    session that accepts an output, for a validator that checks it against the
    task and the trials. An ``end`` event names its reason, one of ``END_REASONS``,
    in ``meta['reason']``. An object that is not a ``StreamEvent`` is refused.
    """
    from . import io_catalog
    _check_is_event(event)
    if direction == io_catalog.INPUT and event.channel == CONTROL_CHANNEL:
        problems = ([] if event.payload in (BEGIN, RESPOND, END) else
                    [f"control payload must be 'begin', 'respond' or 'end'; got {event.payload!r}"])
        reason = (event.meta or {}).get('reason')
        if event.payload == END and reason not in END_REASONS:
            problems.append(f"an 'end' event needs meta['reason'] in {END_REASONS}; got "
                            f"{reason!r}. Build it with end_event(reason)")
    else:
        problems = io_catalog.validate(event.channel, event.payload, direction=direction,
                                       event=event, session=session)
    if problems:
        # The message names the channel once: drop the catalog's per-problem label.
        label = f'{event.channel}: '
        problems = [p[len(label):] if p.startswith(label) else p for p in problems]
        raise ValueError(f"{direction} event on {event.channel!r} failed the channel catalog: "
                         + "; ".join(problems[:5]))


def _validate_inputs(inputs) -> None:
    """Check known inputs against the channel catalog before any is delivered.

    Contract Rules v3, rule 3.4: a session whose inputs are known up front
    fails at construction, not at the first event the subject reads.
    """
    from . import io_catalog
    for event in inputs:
        check_event(event, io_catalog.INPUT)


def _check_is_event(event: Any) -> None:
    """Refuse an object that is not a ``StreamEvent``: a session carries only events (rule 4.8)."""
    if not isinstance(event, StreamEvent):
        raise ValueError(f"A session carries only StreamEvent; got {type(event).__name__} "
                         f"{plain_repr(event)}. Wrap it as StreamEvent(channel, payload, t_ms).")
