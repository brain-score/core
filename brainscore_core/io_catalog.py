"""The channel catalog: the one list of channel families a session accepts.

A channel is a name for one kind of input or output of a subject. The name has
a family and an optional address (``family:address``), for example
``'neural:IT'`` or ``'vision:image'``. Every family has one entry here with its
direction, its payload contract and, when it has one, a payload type and a
validator (Contract Rules 3.2 and 5).

The catalog is part of the contract. Pre-flight refuses a channel that is not
registered. A session checks every event against the entry of its family and
raises an error for a payload that does not match. A family with a ``CHANNEL_FORMS``
entry has a closed list of channels: ``vision`` has no bare channel (each channel
names a form); ``behavior`` and ``motor`` have a bare channel and their forms.

The catalog also holds the one table that says which channel a stimulus-table
column feeds (``stimulus_columns``, ``column_channel``). A table session sends
each such column on its channel; pre-flight, the subject's projection of a table
and ``BrainScoreModel`` read the same table.

``check_payload`` is a loose check on ``.ndim`` and ``.dtype``, so that core needs
no heavy dependency. ``validate`` runs every check for one event. The validators
of ``behavior``, ``motor`` and ``neural`` also receive the event and the session,
so they can check a response against the task and the trials and name the subject.

``register_channel`` is the one way to add a family and, for an input family,
the columns that feed it. The ``behavior`` family is closed: only core defines it and its addresses.
"""
from dataclasses import dataclass
from collections.abc import Iterable
from types import MappingProxyType
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple

import numpy as np

from ._messages import plain_repr
from .streaming import PART_KEY, StreamEvent, parse_channel

__all__ = [
    'INPUT', 'OUTPUT', 'BOTH', 'MODALITY_ALIASES', 'canonical_modality', 'MODALITY_TO_INPUT_CHANNEL',
    'ShapeValidator', 'CatalogEntry', 'stimulus_columns', 'column_channel', 'register_channel', 'CHANNEL_FORMS',
    'form_problem', 'modalities_to_input_channels', 'get', 'has', 'all_entries', 'check_payload', 'validate',
    'RESPONSE_META_KEYS', 'TABLE_ROW_META_KEYS', 'MOTOR_ACTS', 'payload_type_notes',
]

INPUT = "input"
OUTPUT = "output"
BOTH = "both"
# ``video`` is a modality name that folds into ``vision`` for lookups
# (``canonical_modality``). A visual input channel names its form instead:
# ``vision:image`` or ``vision:video`` (see ``MODALITY_TO_INPUT_CHANNEL``).
MODALITY_ALIASES = {
    "video": "vision",
}


def canonical_modality(modality: str) -> str:
    """Fold modality aliases to their canonical name (e.g. ``video`` -> ``vision``)."""
    return MODALITY_ALIASES.get(modality, modality)


# A visual input names its form: an image or a video (Contract Rules 3.7, 5.9).
MODALITY_TO_INPUT_CHANNEL = {
    "vision": "vision:image",
    "text": "text",
    "audio": "audio",
    "video": "vision:video",
}

_DIRECTIONS = (INPUT, OUTPUT, BOTH)
ShapeValidator = Callable[[Any], object]


@dataclass(frozen=True)
class CatalogEntry:
    """One channel family and its payload contract.

    ``name``, ``direction``, ``payload_contract``, ``meta_keys``, ``addressing``,
    ``expected_ndim``, ``expected_dtype``, ``shape_validator`` and ``payload_type``
    are read by pre-flight and by sessions. ``shape_validator(payload)`` returns
    the problems of a payload; the validator of a family in ``_SESSION_VALIDATED``
    is called as ``shape_validator(payload, event, session)``.
    ``carried_by``, ``handled_by``, ``owner`` and ``materializers`` are notes for
    readers; no code reads them.
    """
    name: str                          # channel family, e.g. 'text', 'neural'
    direction: str                     # INPUT, OUTPUT, or BOTH
    carried_by: str                    # note: what carries it (a table column, a task, a policy)
    payload_contract: str              # human-readable dtype / shape / units
    handled_by: str                    # note: which extractor or harness interprets the payload
    meta_keys: Tuple[str, ...] = ()     # recognized metadata keys
    addressing: Optional[str] = None    # how the ':address' suffix is interpreted, if any
    expected_ndim: Tuple[int, ...] = ()  # allowed array ndims; empty means unchecked
    expected_dtype: Optional[str] = None  # e.g. 'uint8'; None means unchecked
    shape_validator: Optional[ShapeValidator] = None
    owner: str = "core"                # note: who defines the family
    materializers: Tuple[str, ...] = ()  # note: the objects that produce it
    payload_type: Any = None            # type or tuple of types a payload must be; None means unchecked

    def __post_init__(self):
        if self.direction not in _DIRECTIONS:
            raise ValueError(f"CatalogEntry.direction must be one of {_DIRECTIONS}")
        object.__setattr__(self, "meta_keys", tuple(self.meta_keys))
        object.__setattr__(self, "expected_ndim", tuple(self.expected_ndim))
        object.__setattr__(self, "materializers", tuple(self.materializers))


_CATALOG: Dict[str, CatalogEntry] = {}

# Which channel each stimulus-table column feeds: the one answer for sessions,
# pre-flight, subjects and documents. ``register_channel`` adds columns. Within
# one channel the order is the order a prompt looks for a part's column.
_STIMULUS_COLUMNS: Dict[str, str] = {
    'image_file_name': 'vision:image', 'image_path': 'vision:image',
    'filename': 'vision:image', 'image': 'vision:image', 'vision': 'vision:image',
    'video_path': 'vision:video', 'video_file_name': 'vision:video', 'video': 'vision:video',
    'sentence': 'text', 'text': 'text',
    'audio_path': 'audio', 'audio_file_name': 'audio', 'audio_file': 'audio', 'audio': 'audio',
}


def stimulus_columns() -> Dict[str, str]:
    """Every stimulus column and the channel it feeds, as a copy."""
    return dict(_STIMULUS_COLUMNS)


def column_channel(column: str) -> Optional[str]:
    """The channel a stimulus-table column feeds, or None for a metadata column."""
    return _STIMULUS_COLUMNS.get(column)


def register_channel(entry: CatalogEntry, *, columns: Iterable[str] = (),
                     replace: bool = False) -> CatalogEntry:
    """Add a channel family to the catalog and bind stimulus columns to it.

    Each column in ``columns`` then feeds the channel ``entry.name``: a table
    session sends it on that channel, pre-flight and the subject's projection
    of a table see it. Only an input family takes columns, and a family that
    names its form (``vision``) does not: give a new family.

    Registering a family or a column that already exists is an error unless
    ``replace=True`` (Contract Rules 3.5). Re-registering the same entry
    object is a no-op.
    """
    if _family(entry.name) in _CLOSED_FAMILIES:
        raise ValueError(f"The {entry.name!r} family is defined by core and cannot be "
                         "registered or replaced (its forms are CHANNEL_FORMS)")
    return _register(entry, columns=columns, replace=replace)


def _register(entry: CatalogEntry, *, columns: Iterable[str] = (),
              replace: bool = False) -> CatalogEntry:
    _, address = parse_channel(entry.name)
    if address is not None:
        raise ValueError("Register a channel family, not an addressed instance")
    if isinstance(columns, str):
        raise TypeError(f"columns is a sequence of column names, not the string {columns!r}")
    columns = tuple(columns)
    existing = _CATALOG.get(entry.name)
    if existing is not None and existing is not entry and not replace:
        raise ValueError(
            f"Channel family {entry.name!r} is already registered "
            f"(owner {existing.owner!r}); pass replace=True to replace it.")
    if columns:
        if entry.direction not in (INPUT, BOTH):
            raise ValueError('Only input channels can own stimulus columns')
        problem = form_problem(entry.name)
        if problem:
            raise ValueError(f"Columns cannot feed {problem}")
    for column in columns:
        if not isinstance(column, str) or not column:
            raise ValueError('Stimulus columns must be nonempty strings')
        owner = _STIMULUS_COLUMNS.get(column)
        if owner is not None and owner != entry.name and not replace:
            raise ValueError(f'Column {column!r} already belongs to {owner!r}')
    _CATALOG[entry.name] = entry
    _STIMULUS_COLUMNS.update({column: entry.name for column in columns})
    return entry


def _family(label: str) -> str:
    return label.split(":", 1)[0]


def _check_direction(direction: str) -> None:
    if direction not in _DIRECTIONS:
        raise ValueError(f"direction must be one of {_DIRECTIONS}")


def _matches_direction(entry: CatalogEntry, direction: str) -> bool:
    return entry.direction in (direction, BOTH)


# The closed address list of a family: each channel of the family is one of
# these addresses. ``None`` admits the bare family name. ``vision`` has no bare
# channel: each channel names its form. ``behavior`` lists the response formats
# that exist; the bare ``behavior`` channel stays for legacy tasks. ``motor``:
# the bare channel is an action in the form the environment defines; ``key``
# and ``pointer`` are the act forms of a person at a screen (Contract Rules 3.7, 5.15).
CHANNEL_FORMS: Mapping[str, tuple] = MappingProxyType({
    "vision": ("image", "video"),
    "behavior": (None, "choice", "probabilities", "log_probabilities", "rating", "rt", "text"),
    "motor": (None, "key", "pointer"),
})
# Families only core defines, with the forms and payload checks above:
# ``register_channel`` refuses them outside the seed.
_CLOSED_FAMILIES = ("behavior", "motor")
# Families whose validator also receives the event and the session.
_SESSION_VALIDATED = _CLOSED_FAMILIES + ("neural",)


def form_problem(channel: str) -> Optional[str]:
    """Why ``channel`` is not an address its family lists, or None."""
    family, address = parse_channel(channel)
    forms = CHANNEL_FORMS.get(family)
    if forms is None or address in forms:
        return None
    names = " or ".join(f"'{family}:{form}'" if form else f"'{family}'" for form in forms)
    if None in forms:
        return f"{channel}: not in the closed list of '{family}' channels; use {names}"
    return f"{channel}: a '{family}' channel names its form; use {names}"


def modalities_to_input_channels(modalities) -> set[str]:
    """Map v1.5 modality names onto v2 input channel families."""
    return {
        MODALITY_TO_INPUT_CHANNEL.get(modality, modality)
        for modality in set(modalities)
    }


def get(label: str) -> CatalogEntry:
    """Look up the catalog entry for a label.

    A plain label (``'text'``) resolves directly. An addressed label
    (``'neural:IT'``) resolves to its family entry (``'neural'``), which holds
    the payload contract; the address is interpreted by the handler.
    """
    if label in _CATALOG:
        return _CATALOG[label]
    family = _family(label)
    if family in _CATALOG:
        return _CATALOG[family]
    raise KeyError(
        f"No Input/Output Catalog entry for '{label}' "
        f"(family '{family}'). Known families: {sorted(_CATALOG)}"
    )


def has(label: str) -> bool:
    """Whether a label resolves to a catalog entry."""
    return label in _CATALOG or _family(label) in _CATALOG


def all_entries() -> List[CatalogEntry]:
    """Every catalog entry, sorted by name."""
    return [_CATALOG[k] for k in sorted(_CATALOG)]


def check_payload(label: str, payload) -> List[str]:
    """Best-effort, documentation-backed shape check.

    Returns a list of human-readable warnings; an empty list means no obvious
    mismatch was found. This is loose by design: it only checks ``.ndim`` /
    ``.dtype`` when the entry declares an expectation and the payload exposes
    them. It never raises on a normal mismatch and never replaces the type
    system; it exists so a benchmark can surface an obvious wrong-shape payload
    at session start instead of deep inside extraction. The ndim and dtype
    hints describe raw arrays: a table (``StimulusSet``) or an assembly has its
    own shape and is not held to them.
    """
    e = get(label)
    warnings: List[str] = []
    if e.expected_ndim and isinstance(payload, np.ndarray):
        if payload.ndim not in e.expected_ndim:
            warnings.append(
                f"{label}: payload ndim {payload.ndim} not in expected "
                f"{e.expected_ndim} ({e.payload_contract})"
            )
    if e.expected_dtype and isinstance(payload, np.ndarray):
        if str(payload.dtype) != e.expected_dtype:
            warnings.append(
                f"{label}: payload dtype {payload.dtype} is not the documented "
                f"{e.expected_dtype} ({e.payload_contract})"
            )
    return warnings


def _normalise_shape_validator_result(label: str, result: object) -> List[str]:
    if result is None or result is True:
        return []
    if result is False:
        return [f"{label}: payload failed shape_validator"]
    if isinstance(result, str):
        return [f"{label}: {result}"]
    if isinstance(result, Iterable):
        return [f"{label}: {warning}" for warning in result]
    return [f"{label}: shape_validator returned unsupported result {plain_repr(result)}"]


def validate(
    channel: str,
    payload,
    direction: Optional[str] = None,
    *,
    event=None,
    session=None,
) -> List[str]:
    """Validate a channel payload against the runtime-queryable registry.

    Returns human-readable validation failures. An empty list means the channel
    is known, its address is syntactically valid, the optional direction matches,
    and no documented payload-shape mismatch was found.
    """
    warnings: List[str] = []
    try:
        family, address = parse_channel(channel)
    except (TypeError, ValueError) as error:
        return [f"{channel!r}: invalid channel name ({error})"]

    try:
        entry = get(family)
    except KeyError as error:
        return [str(error)]

    if address is not None and entry.addressing is None:
        warnings.append(f"{channel}: channel family '{family}' is not addressable")
    problem = form_problem(channel)
    if problem:
        warnings.append(problem)

    if direction is not None:
        _check_direction(direction)
        if not _matches_direction(entry, direction):
            warnings.append(
                f"{channel}: registry direction is {entry.direction!r}, "
                f"not requested {direction!r}"
            )

    warnings.extend(check_payload(channel, payload))
    warnings.extend(payload_type_notes(channel, payload))

    if entry.shape_validator is not None:
        warnings.extend(
            _normalise_shape_validator_result(
                channel, entry.shape_validator(
                    payload, event if event is not None else StreamEvent(channel, payload, None),
                    session)
                if family in _SESSION_VALIDATED else entry.shape_validator(payload)
            )
        )

    return warnings


# ----------------------------------------------------------------------------
# Seed catalog: the allowable inputs and outputs the initial release documents.
# Device-specific payloads (an environment observation, a motor action) are
# harness-defined; the catalog records that they are harness-defined rather than
# pinning a device schema in core.
# ----------------------------------------------------------------------------

# A policy that answers in words keeps, in the extra data of its motor event, what
# it said (answer), whether it was understood (valid, parse_error) and where it
# came from (provenance). fallback_action is the action applied when the answer
# could not be parsed.
RESPONSE_META_KEYS = ("answer", "valid", "parse_error", "fallback_action", "provenance")

# A stimulus table sends one event per input column of each row. Every such
# event names its row and column (stimulus_id, stimulus_index, column). When a
# row has several input columns, its events also carry table_row: the integer
# position of the row in the session's stimulus_set. Consecutive events with a
# table_row that matches the table (stimulus_index equals the index label at
# that position, a null label matching a null label; stimulus_id equals the
# row's id; column is an input column of the table whose channel is the
# event's channel) are one presentation, and the row is shown once (rule 4.5).
# Only consecutive events group: interleaved rows are separate presentations.
# A repeated column or a different t_ms starts a new presentation. A row whose
# remaining columns never arrive is presented when the input moves on or ends.
# A complete, matching table_row is honored on any event, including an
# external one; an event without it, or with one that does not match, is
# presented alone. Rows of a one-column table carry no table_row.
TABLE_ROW_META_KEYS = ("stimulus_id", "stimulus_index", "column", "table_row")

def _check_behavior(payload, event=None, session=None) -> List[str]:
    from .response_formats import _validate
    return _validate(payload, event, session)


# The acts of each motor form: name -> (required fields, optional fields). A
# position is a pixel of the last picture the subject received (origin at the
# top left); ``wait`` passes time; ``look`` asks for a picture during the acts, under its ``id``, in a
# benchmark that offers the agent view (Contract Rules 5.15).
MOTOR_ACTS: Mapping[str, Mapping[str, tuple]] = MappingProxyType({
    "key": {"press": ({"key"}, set()), "release": ({"key"}, set()), "type": ({"text"}, set()),
            "wait": ({"ms"}, set()), "look": ({"id"}, set())},
    "pointer": {"move": ({"x", "y"}, set()), "down": (set(), set()), "up": (set(), set()),
                "stroke": ({"points"}, {"force"}), "wait": ({"ms"}, set()), "look": ({"id"}, set())},
})


def _number(value) -> bool:
    return isinstance(value, (int, float, np.number)) and not isinstance(value, bool) and bool(np.isfinite(value))


def _act_problem(act, acts: Mapping[str, tuple]) -> Optional[str]:
    name = act.get("act") if isinstance(act, dict) else None
    if name not in acts:
        return f"{plain_repr(act)} is not an act {{'act': name, fields}} with a name of {sorted(acts)}"
    required, optional = acts[name]
    fields = set(act) - {"act"}
    if not required <= fields <= required | optional:
        return f"{name} takes {sorted(required)}" + (f" and optionally {sorted(optional)}" if optional else "") \
            + f", not {sorted(fields)}"
    for field in fields & {"key", "text"}:
        if not isinstance(act[field], str) or not act[field]:
            return f"{name}: {field} is a nonempty str, not {plain_repr(act[field])}"
    if "id" in fields and not (isinstance(act["id"], str) and 0 < len(act["id"]) <= 64 and "\n" not in act["id"]):
        return f"{name}: id is a name of 1 to 64 characters on one line, not {plain_repr(act['id'])}"
    for field in fields & {"x", "y", "ms", "force"}:
        if not _number(act[field]):
            return f"{name}: {field} is a finite number, not {plain_repr(act[field])}"
    if name == "wait" and act["ms"] < 0:
        return f"wait: ms is 0 or more, not {plain_repr(act['ms'])}"
    if name == "stroke":
        points = act["points"]
        if not isinstance(points, (list, tuple)) or not points or not all(
                isinstance(point, (list, tuple)) and len(point) == 2 and all(map(_number, point))
                for point in points):
            return f"stroke: points is a nonempty list of [x, y] pairs, not {plain_repr(points)}"
        if "force" in act and not 0 < act["force"] <= 1:
            return f"stroke: force is above 0 and at most 1, not {plain_repr(act['force'])}"
    return None


def _check_motor(payload, event=None, session=None) -> List[str]:
    """A ``motor:key`` or ``motor:pointer`` payload: a list of acts of its form,
    done in order (an empty list is no act); None is an answer that has no act.
    The bare channel is the environment's to check."""
    form = parse_channel(event.channel)[1] if event is not None else None
    if form not in MOTOR_ACTS or payload is None:
        return []
    if not isinstance(payload, (list, tuple)):
        return [f"payload is a list of acts, not {type(payload).__name__}"]
    problems = [_act_problem(act, MOTOR_ACTS[form]) for act in payload]
    return [f"act {number}: {problem}" for number, problem in enumerate(problems, 1) if problem]


_NEURAL_AXES = ("presentation", "neuroid")
# The other axes a neural answer may have: its time bins, and the steps of one trial, one for each part shown
# (a trial with several images).
_NEURAL_OTHER_AXES = ("time_bin", "part")
_BLOCK_BYTES = 8 << 20          # the finite check reads its rows in blocks of about this many booleans


def _check_neural(payload, event=None, session=None) -> List[str]:
    """A neural answer (Contract Rules 6.1, 6.2): an assembly over ``presentation`` and ``neuroid``, with
    ``time_bin`` and ``part`` (the steps of one trial) as the only other axes, no empty axis, and finite
    numbers; a raw row (one trial) holds finite numbers. A time bin in which every neuroid of a presentation is
    NaN is a pad (no value at that time, as an extractor fills the time bins after the end of a shorter input); a
    NaN beside numbers in one time bin, an infinite value, or a presentation whose every time bin is a pad is
    refused. When the session asks several time bins, an answer over time has as many; with one bin asked, an
    answer may have its own time bins. The check reads the values in blocks of about 8 MB of booleans, so it adds
    no peak beside the response. The problems name the subject that claimed the session (``the subject`` for a
    direct ``respond``).

    Limit: a model that gives no value for one whole time step of an input (every neuroid NaN) is not told from
    a pad; the time step is read as no value at that time.
    Limit: with one time bin asked, an answer with its own time bins is accepted, and the benchmark averages them
    (a video or sound model on a one-bin benchmark).
    """
    channel = event.channel if event is not None else "neural"
    who = f"{(session._subject if session is not None else None) or 'the subject'}: the response on {channel}"
    dims = getattr(payload, "dims", None)
    if dims is not None:
        if not set(_NEURAL_AXES) <= set(dims) or set(dims) - set(_NEURAL_AXES) - set(_NEURAL_OTHER_AXES):
            return [f"{who} has the axes {tuple(dims)}; a neural answer is an assembly over presentation and "
                    "neuroid, with time_bin and part (the steps of one trial) as the only other axes"]
        for dim in _NEURAL_AXES + _NEURAL_OTHER_AXES:
            if payload.sizes.get(dim) == 0:
                return [f"{who} has no {dim.replace('_', ' ')} (an empty {dim} axis), so it has no value to "
                        "score"]
        asked = session.time_bins if session is not None else None
        if "time_bin" in dims and asked is not None and len(asked) > 1 and payload.sizes["time_bin"] != len(asked):
            return [f"{who} has {payload.sizes['time_bin']} time bins; the session asks {len(asked)} "
                    f"({plain_repr([tuple(pair) for pair in asked])})"]
    values = np.asarray(getattr(payload, "values", payload))
    if values.dtype.kind not in "biufc":
        return [f"{who} holds values of the kind {values.dtype}; a neural answer holds numbers"]
    if values.dtype.kind not in "fc" or values.ndim == 0 and np.isfinite(values):
        return []
    if values.ndim:
        step = max(1, _BLOCK_BYTES // max(1, values.size // max(1, len(values))))     # rows per block
        if all(np.isfinite(values[start:start + step]).all() for start in range(0, len(values), step)):
            return []
    if dims is not None and "time_bin" in dims and "part" not in dims:
        return _check_pads(who, payload, values, tuple(dims))
    return [_not_finite(who, payload, ~np.isfinite(values))]


def _check_pads(who: str, payload, values, dims) -> List[str]:
    """The values of an answer over time that are not numbers: only pads (a time bin with every neuroid of a
    presentation NaN), and no presentation that is all pad. Read in blocks of presentations."""
    rows = np.transpose(values, [dims.index(dim) for dim in ("presentation", "time_bin", "neuroid")])     # a view
    step = max(1, _BLOCK_BYTES // max(1, rows[0].size))
    empty = []
    for start in range(0, len(rows), step):
        block = rows[start:start + step]
        pads = np.isnan(block).all(axis=2)                                  # (presentation, time_bin)
        if not (np.isfinite(block) | pads[:, :, None]).all():
            pad = np.expand_dims(np.isnan(values).all(axis=dims.index("neuroid")), dims.index("neuroid"))
            return [_not_finite(who, payload, ~np.isfinite(values) & ~pad)]
        empty += list(start + np.flatnonzero(pads.all(axis=1)))
    if not empty:
        return []
    names = _presentation_names(payload, np.isin(np.arange(len(rows)), empty))
    return [f"{who} has no value for {len(names)} stimuli (for example {names[:3].tolist()}): each of their time "
            "bins is a pad (NaN in every neuroid)"]


def _not_finite(who: str, payload, bad) -> str:
    """The words of a refused answer with values that are not numbers (``bad``): its layers, time bins and
    stimuli."""
    dims = getattr(payload, "dims", None)
    if dims is None:
        return f"{who} holds {int(bad.sum())} values that are not numbers (NaN or infinite)"
    where = {dim: bad.any(axis=tuple(i for i in range(bad.ndim) if i != axis)) for axis, dim in enumerate(dims)}
    try:
        layers = sorted(set(np.asarray(payload["layer"].values)[where["neuroid"]].astype(str).tolist()))
    except (KeyError, IndexError):
        layers = ["response"]
    stimuli = _presentation_names(payload, where["presentation"])
    bins = (f" in {int(where['time_bin'].sum())} of {len(where['time_bin'])} time bins"
            if "time_bin" in where else "")
    return (f"{who} (layers {layers}) holds {int(bad.sum())} values that are not numbers (NaN or infinite){bins}, "
            f"for {len(stimuli)} stimuli (for example {stimuli[:3].tolist()}). Repair the model so that each value it "
            "gives for the region is a finite number")


def _presentation_names(payload, chosen) -> np.ndarray:
    """The stimulus ids of the ``chosen`` presentations (their positions when the answer names none)."""
    # an assembly whose one presentation coordinate is stimulus_id has it as the index itself
    for name in ("stimulus_id", "presentation"):
        try:
            return np.asarray(payload[name].values).astype(str)[chosen]
        except (KeyError, IndexError, ValueError):
            continue
    return np.flatnonzero(chosen)


_SEED = [
    # --- inputs: sensory (carried by StimulusSet columns) ---
    # `vision` is a channel family with no bare channel: `vision:image` takes
    # (H, W, 3) payloads and `vision:video` takes (T, H, W, 3) payloads.
    CatalogEntry("vision", INPUT, "StimulusSet column",
                 "(H, W, 3) uint8 image or (T, H, W, 3) uint8 clip, a table of frames, or a path to one",
                 "image/video preprocessor + a vision extractor (wrapper)",
                 meta_keys=TABLE_ROW_META_KEYS, expected_ndim=(3, 4), expected_dtype="uint8",
                 addressing=("address is the form a subject takes natively: 'image' "
                             "(images) or 'video' (video); a subject declares each form it "
                             "has, and a benchmark adapts a stimulus only when a form is missing"),
                 materializers=("StimulusSet",)),
    CatalogEntry("text", INPUT, "StimulusSet column",
                 "a Python str",
                 "tokenizer + a text extractor (TextWrapper)",
                 meta_keys=TABLE_ROW_META_KEYS, materializers=("StimulusSet",)),
    CatalogEntry("audio", INPUT, "StimulusSet column",
                 "(samples,) float32 waveform, or a path; sample rate read from the file header",
                 "an audio extractor (AudioWrapper)",
                 meta_keys=TABLE_ROW_META_KEYS + ("sample_rate_hz",), expected_ndim=(1,),
                 materializers=("StimulusSet",)),
    CatalogEntry("instruction", INPUT, "TaskContext.instruction or a closed-loop row entry",
                 "a Python str framing the task",
                 "the model's generation or policy path",
                 materializers=("TaskContext", "EnvironmentSource")),
    # Episode control, not a sensory stream: a source marks where an episode
    # begins, where the subject is asked to respond, and where it ends (the
    # end event says why in meta['reason']). It reaches only a subject that declares it.
    CatalogEntry("control", INPUT, "StreamEvent",
                 "one of 'begin', 'respond', 'end'; 'end' carries meta['reason'] "
                 "in ('terminal', 'truncated', 'failure')",
                 "the session; only a subject with 'control' in its in_channels receives it",
                 meta_keys=("reason",), payload_type=str,
                 shape_validator=lambda payload: (
                     [] if payload in ('begin', 'respond', 'end')
                     else [f"control payload must be 'begin', 'respond' or 'end'; got {payload!r}"])),
    # --- inputs: direct neural (carried by StateChange) ---
    # Not addressable: the target is in the StateChange payload, because a
    # benchmark can find it while it runs.
    CatalogEntry("stimulation", INPUT, "StateChange",
                 "a perturbation spec (kind, scale, replacement) applied to selected units",
                 "the model's intervention",
                 materializers=("StateChange",)),
    CatalogEntry("lesion", INPUT, "StateChange",
                 "an ablation spec applied to selected units",
                 "the model's intervention",
                 materializers=("StateChange",)),
    CatalogEntry("pharmacological", INPUT, "StateChange",
                 "a pharmacological perturbation spec applied to an agent or selected units",
                 "the model's intervention",
                 owner="core",
                 materializers=("StateChange",)),
    # --- inputs: closed-loop (carried by a row of an environment, harness-defined payload) ---
    # Retained legacy v1.5 channel; not a canonical v2 seed family.
    CatalogEntry("observation", INPUT, "a closed-loop row entry",
                 "harness-defined; the environment harness documents its own structure",
                 "the environment harness (e.g. robotics, Atari, browser)",
                 owner="environment harness",
                 materializers=("EnvironmentSource",)),
    CatalogEntry("proprioception", INPUT, "a closed-loop row entry (robot body state)",
                 "harness-defined robot state (joint position, end-effector pose, gripper)",
                 "the robotics environment harness",
                 owner="environment harness",
                 materializers=("EnvironmentSource",)),
    CatalogEntry("reward", INPUT, "a closed-loop row entry",
                 "a Python float, the environment's reward for the last action",
                 "the environment harness",
                 meta_keys=("discount",), payload_type=(int, float),
                 owner="environment harness",
                 materializers=("EnvironmentSource",)),
    # --- outputs: neural measurement (a subject answer on neural:<region>) ---
    CatalogEntry("neural", OUTPUT, "a subject answer on neural:<region>",
                 "a NeuroidAssembly over presentation and neuroid (and time_bin, part) of finite numbers, or one "
                 "trial's row: (units,) activations, or one value (one neuroid)",
                 "the wrapper at region_layer_map[region]",
                 meta_keys=("signal_type", "layer", PART_KEY), expected_ndim=(0, 1),
                 shape_validator=_check_neural,
                 addressing="address is a brain region present in region_layer_map",
                 materializers=("NeuroidAssembly",)),
    # --- outputs: behavior (a subject answer on behavior:<kind>) ---
    CatalogEntry("behavior", OUTPUT, "a subject answer on behavior:<kind>, as the task asks",
                 "one trial's cell (a str, a 1-D numeric array, one number) or an assembly "
                 "of rows over presentation (behavior:log_probabilities: an assembly only); "
                 "the bare channel takes a label, a probability vector or text; a cell "
                 "names its trial in meta['stimulus_id'] (in a table session) and a "
                 "reaction-time cell its unit in meta['units'] ('ms' or 'monotone')",
                 "a fitted readout or the model's generation path",
                 meta_keys=("stimulus_id", "units", "label_set"),
                 shape_validator=_check_behavior,
                 addressing=("address is the response format a TaskContext response asks for, "
                             "from the closed list CHANNEL_FORMS['behavior']: choice, "
                             "probabilities, log_probabilities, rating, rt or text; "
                             "the validator checks each format against the task and the "
                             "trials"),
                 materializers=("BehavioralAssembly",)),
    # --- outputs: motor (answered by a policy, harness-defined) ---
    CatalogEntry("motor", OUTPUT, "a policy's returned mapping entry",
                 "bare motor: one action per step, in the form the environment defines (its "
                 "action_spec(), when it has one): a control vector, a discrete choice or a mapping "
                 "of named fields; motor:key and motor:pointer: a list of acts (MOTOR_ACTS), each "
                 "{'act': name, fields}, done in order; positions are pixels of the last picture, "
                 "origin at the top left; None is an answer with no act",
                 "the model's policy, decoded by the environment harness",
                 meta_keys=RESPONSE_META_KEYS,
                 shape_validator=_check_motor,
                 addressing=("address is the act form, from the closed list CHANNEL_FORMS['motor']: "
                             "'key' (key acts) or 'pointer' (pointer acts); a subject declares "
                             "each form it can give"),
                 owner="environment harness",
                 materializers=("policy",)),
    # --- outputs: perturbation record (carried by PerturbationApplied) ---
    CatalogEntry("perturbation", OUTPUT, "PerturbationApplied",
                 "PerturbationApplied record with a handle_id for undoing one change",
                 "the model's intervention",
                 owner="core",
                 materializers=("PerturbationApplied",)),
    # --- outputs: physiological readouts (reserved for human subjects) ---
    CatalogEntry("pupil", OUTPUT, "human subject recording",
                 "(t,) float pupil diameter time series, or scalar diameter",
                 "the human subject (eye tracker)",
                 meta_keys=("signal_type",),
                 owner="human subject"),
    CatalogEntry("skin_conductance", OUTPUT, "human subject recording",
                 "(t,) float skin conductance time series, or scalar value",
                 "the human subject (physiological sensor)",
                 meta_keys=("signal_type",),
                 owner="human subject"),
]

for _entry in _SEED:
    _register(_entry)


def payload_type_notes(label: str, payload) -> List[str]:
    """Report a payload whose type does not match its family's ``payload_type``.

    :func:`validate` includes this check, so a session treats a mismatch as an error.
    """
    entry = get(label)
    if entry.payload_type is None or isinstance(payload, entry.payload_type):
        return []
    expected = entry.payload_type
    names = (expected.__name__ if isinstance(expected, type)
             else ', '.join(t.__name__ for t in expected))
    return [f"{label}: payload is {type(payload).__name__}, not {names} "
            f"({entry.payload_contract})"]


def _declare_payload_types() -> None:
    """Attach the payload type of each seeded family.

    Done after seeding, with local imports, so the catalog module itself keeps
    no import-time dependency on the event and assembly modules.
    """
    from dataclasses import replace as _replace
    from pathlib import Path
    from .events import PerturbationApplied, StateChange
    from .supported_data_standards.brainio.stimuli import StimulusSet
    from .supported_data_standards.brainio.assemblies import DataAssembly

    sensory = (str, Path, np.ndarray, StimulusSet)  # a StimulusSet is a window of frames
    payload_types = {
        'vision': sensory, 'audio': sensory,
        'text': str, 'instruction': str,
        'lesion': StateChange, 'stimulation': StateChange, 'pharmacological': StateChange,
        'neural': (DataAssembly, np.ndarray),
        # A number is one trial's cell on a rating or reaction-time
        # channel; the behavior validator refuses it on the bare channel.
        'behavior': (DataAssembly, str, np.ndarray, int, float, np.number),
        'perturbation': (PerturbationApplied, type(None)),
    }
    for family, payload_type in payload_types.items():
        _register(_replace(get(family), payload_type=payload_type), replace=True)


_declare_payload_types()
