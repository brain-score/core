"""Benchmark metadata contract: schema 2.0 documents with the top key ``benchmarks``.

The file has the shape of the model metadata file: plain value keys grouped by
section, companion keys next to a value key, and per benchmark a ``sources``
mapping and an ``assertions`` list with the model rules. The rules are in
``web/metadata/benchmarks/design.md`` of the infrastructure repository
(sections 2 and 3).
"""

import copy
import math
import re

from .contract import (
    MetadataError,
    get_path,
    mapping,
    text,
    validate_assertions,
    validate_sources,
)
from .policy import evidence, is_verified, locked
from .vocabularies import BENCHMARK_TOKENS, OTHER, TASK_WORDS

TEXT = 1000
HEADLINE = 200
DOMAINS = ("vision", "language")
MAX_INTEGER = 9223372036854775807
MAX_COLUMN_INTEGER = 2147483647

# path -> (typed column or None, value type, maximum text length).
# ``str`` is a text, a headline or a token (BENCHMARK_TOKENS); ``int`` and
# ``float`` are numbers that are not negative; ``dict`` is /common/data_access.
# On a token, number or boolean path a text is valid only as a missing-value
# text (``missing``); the maximum length is then TEXT.
FIELD_SPECS = {
    "/common/dataset": ('dataset', str, HEADLINE),
    "/common/benchmark_version": ('card_version', int, None),
    "/common/date_added": (None, str, TEXT),
    "/common/citation": (None, str, TEXT),
    "/common/doi": (None, str, TEXT),
    "/common/benchmark_type": ('template', str, TEXT),
    "/common/data_public": ('data_public', str, TEXT),
    "/common/data_access": (None, dict, None),
    "/common/data_normalized": (None, str, TEXT),
    "/common/metric_type": (None, str, TEXT),
    "/common/metric_reference": (None, str, TEXT),
    "/common/summary": ('summary', str, HEADLINE),
    "/common/stimulus_count": ('stimulus_count', int, None),
    "/common/overall_confidence": ('overall_confidence', str, TEXT),
    "/subjects/species": ('species', str, TEXT),
    "/subjects/number_of_subjects": (None, int, None),
    "/subjects/sex": (None, str, TEXT),
    "/subjects/age": (None, str, TEXT),
    "/subjects/awake_or_anesthetized": (None, str, TEXT),
    "/subjects/task_during_recording": (None, str, TEXT),
    "/subjects/trials_per_subject": (None, str, TEXT),
    "/subjects/species_of_subject": ('species', str, TEXT),
    "/subjects/subject_expertise": (None, str, TEXT),
    "/subjects/age_range": (None, str, TEXT),
    "/subjects/exclusion_criteria": (None, str, TEXT),
    "/subjects/compensation_or_reward": (None, str, TEXT),
    "/recording/modality": (None, str, TEXT),
    "/recording/field_strength": (None, float, None),
    "/recording/tr": (None, float, None),
    "/recording/brain_region": ('brain_region', str, TEXT),
    "/recording/hemisphere": (None, str, TEXT),
    "/recording/number_of_neurons_or_sites": ('recording_sites', int, None),
    "/response_processing/time_window": (None, str, TEXT),
    "/response_processing/binning_sorting_normalization": (None, str, TEXT),
    "/experimental_paradigm/paradigm": (None, str, TEXT),
    "/experimental_paradigm/response_format": (None, str, TEXT),
    "/experimental_paradigm/number_of_response_options": (None, int, None),
    "/experimental_paradigm/response_modality": (None, str, TEXT),
    "/experimental_paradigm/instructions": (None, str, TEXT),
    "/experimental_paradigm/feedback": (None, str, TEXT),
    "/experimental_paradigm/practice_trials": (None, str, TEXT),
    "/stimulus_presentation/visual_degrees": (None, float, None),
    "/stimulus_presentation/presentation_duration": (None, float, None),
    "/stimulus_presentation/repetitions_per_image": (None, str, TEXT),
    "/stimulus_presentation/fixation_requirement": (None, bool, None),
    "/stimulus_presentation/masking": (None, bool, None),
    "/stimulus_presentation/response_window": (None, str, TEXT),
    "/stimulus_presentation/viewing_conditions": (None, str, TEXT),
    "/stimulus_presentation/trial_order": (None, str, TEXT),
    "/stimulus_presentation/condition_manipulation": (None, str, TEXT),
    "/measurements/dependent_measures": (None, str, TEXT),
    "/measurements/reaction_time_recorded": (None, bool, None),
    "/measurements/confidence_recorded": (None, bool, None),
    "/measurements/trials_per_image": (None, str, TEXT),
    "/measurements/trials_per_subject_per_image": (None, str, TEXT),
    "/image_level/consistency_metric": (None, str, TEXT),
    "/image_level/human_human_ceiling": (None, float, None),
    "/reliability/repeats_and_coverage/repetitions_per_stimulus": (None, str, TEXT),
    "/reliability/repeats_and_coverage/number_of_trials_total": (None, str, TEXT),
    "/reliability/repeats_and_coverage/number_of_stimuli_with_repeats": (None, str, TEXT),
    "/reliability/repeats_and_coverage/number_of_trials_per_subject": (None, str, TEXT),
    "/reliability/noise/noise_ceiling_method": (None, str, TEXT),
    "/reliability/noise/paper_reported_reliability": (None, str, TEXT),
    "/reliability/noise/signal_to_noise_ratio": (None, str, TEXT),
    "/reliability/ceiling/ceiling_value": (None, float, None),
    "/reliability/ceiling/ceiling_error": (None, str, TEXT),
    "/reliability/ceiling/ceiling_method": (None, str, TEXT),
    "/reliability/ceiling/consistency_metric": (None, str, TEXT),
    "/reliability/ceiling/correction": (None, str, TEXT),
    "/reliability/ceiling/number_of_splits": (None, int, None),
    "/reliability/ceiling/aggregation": (None, str, TEXT),
    "/reliability/ceiling/unit_of_reliability": (None, str, TEXT),
    "/reliability/ceiling/reliability_threshold": (None, str, TEXT),
    "/reliability/ceiling/temporal": (None, bool, None),
    "/reliability/ceiling/ceiling_summary": (None, str, HEADLINE),
    "/reliability/unit_inclusion_and_stability/unit_inclusion_criteria": (None, str, TEXT),
    "/reliability/unit_inclusion_and_stability/units_before_after_filtering": (None, str, TEXT),
    "/reliability/session_structure/session_structure": (None, str, TEXT),
    "/reliability/session_structure/drift_handling": (None, str, TEXT),
    "/reliability/session_structure/subject_variability_handling": (None, str, TEXT),
    "/reliability/description/what_limits_reliability": (None, str, HEADLINE),
    "/evaluation/mapping_and_comparison/mapping_method": (None, str, TEXT),
    "/evaluation/mapping_and_comparison/mapping_hyperparameters": (None, str, TEXT),
    "/evaluation/mapping_and_comparison/comparison_metric": (None, str, TEXT),
    "/evaluation/data_splits/cross_validation": (None, str, TEXT),
    "/evaluation/data_splits/split_unit": (None, str, TEXT),
    "/evaluation/data_splits/stratification": (None, str, TEXT),
    "/evaluation/data_splits/train_test_overlap": (None, str, TEXT),
}

_NEURAL = (
    "/common/dataset",
    "/common/benchmark_version",
    "/common/date_added",
    "/common/citation",
    "/common/doi",
    "/common/benchmark_type",
    "/common/data_public",
    "/common/data_access",
    "/common/data_normalized",
    "/common/metric_type",
    "/common/metric_reference",
    "/common/summary",
    "/common/stimulus_count",
    "/common/overall_confidence",
    "/subjects/species",
    "/subjects/number_of_subjects",
    "/subjects/sex",
    "/subjects/age",
    "/subjects/awake_or_anesthetized",
    "/subjects/task_during_recording",
    "/recording/modality",
    "/recording/field_strength",
    "/recording/tr",
    "/recording/brain_region",
    "/recording/hemisphere",
    "/recording/number_of_neurons_or_sites",
    "/response_processing/time_window",
    "/response_processing/binning_sorting_normalization",
    "/stimulus_presentation/visual_degrees",
    "/stimulus_presentation/presentation_duration",
    "/stimulus_presentation/repetitions_per_image",
    "/stimulus_presentation/fixation_requirement",
    "/reliability/repeats_and_coverage/repetitions_per_stimulus",
    "/reliability/repeats_and_coverage/number_of_trials_total",
    "/reliability/repeats_and_coverage/number_of_stimuli_with_repeats",
    "/reliability/repeats_and_coverage/number_of_trials_per_subject",
    "/reliability/noise/noise_ceiling_method",
    "/reliability/noise/paper_reported_reliability",
    "/reliability/noise/signal_to_noise_ratio",
    "/reliability/ceiling/ceiling_value",
    "/reliability/ceiling/ceiling_error",
    "/reliability/ceiling/ceiling_method",
    "/reliability/ceiling/consistency_metric",
    "/reliability/ceiling/correction",
    "/reliability/ceiling/number_of_splits",
    "/reliability/ceiling/aggregation",
    "/reliability/ceiling/unit_of_reliability",
    "/reliability/ceiling/reliability_threshold",
    "/reliability/ceiling/temporal",
    "/reliability/ceiling/ceiling_summary",
    "/reliability/unit_inclusion_and_stability/unit_inclusion_criteria",
    "/reliability/unit_inclusion_and_stability/units_before_after_filtering",
    "/reliability/session_structure/session_structure",
    "/reliability/session_structure/drift_handling",
    "/reliability/session_structure/subject_variability_handling",
    "/reliability/description/what_limits_reliability",
    "/evaluation/mapping_and_comparison/mapping_method",
    "/evaluation/mapping_and_comparison/mapping_hyperparameters",
    "/evaluation/mapping_and_comparison/comparison_metric",
    "/evaluation/data_splits/cross_validation",
    "/evaluation/data_splits/split_unit",
    "/evaluation/data_splits/stratification",
    "/evaluation/data_splits/train_test_overlap",
)
_BEHAVIORAL = (
    "/common/dataset",
    "/common/benchmark_version",
    "/common/date_added",
    "/common/citation",
    "/common/doi",
    "/common/benchmark_type",
    "/common/data_public",
    "/common/data_access",
    "/common/data_normalized",
    "/common/metric_type",
    "/common/metric_reference",
    "/common/summary",
    "/common/stimulus_count",
    "/common/overall_confidence",
    "/subjects/number_of_subjects",
    "/subjects/trials_per_subject",
    "/subjects/species_of_subject",
    "/subjects/subject_expertise",
    "/subjects/age_range",
    "/subjects/exclusion_criteria",
    "/subjects/compensation_or_reward",
    "/experimental_paradigm/paradigm",
    "/experimental_paradigm/response_format",
    "/experimental_paradigm/number_of_response_options",
    "/experimental_paradigm/response_modality",
    "/experimental_paradigm/instructions",
    "/experimental_paradigm/feedback",
    "/experimental_paradigm/practice_trials",
    "/stimulus_presentation/visual_degrees",
    "/stimulus_presentation/presentation_duration",
    "/stimulus_presentation/masking",
    "/stimulus_presentation/response_window",
    "/stimulus_presentation/viewing_conditions",
    "/stimulus_presentation/trial_order",
    "/stimulus_presentation/condition_manipulation",
    "/measurements/dependent_measures",
    "/measurements/reaction_time_recorded",
    "/measurements/confidence_recorded",
    "/measurements/trials_per_image",
    "/measurements/trials_per_subject_per_image",
    "/image_level/consistency_metric",
    "/image_level/human_human_ceiling",
    "/reliability/repeats_and_coverage/repetitions_per_stimulus",
    "/reliability/repeats_and_coverage/number_of_trials_total",
    "/reliability/repeats_and_coverage/number_of_stimuli_with_repeats",
    "/reliability/repeats_and_coverage/number_of_trials_per_subject",
    "/reliability/noise/noise_ceiling_method",
    "/reliability/noise/paper_reported_reliability",
    "/reliability/ceiling/ceiling_value",
    "/reliability/ceiling/ceiling_error",
    "/reliability/ceiling/ceiling_method",
    "/reliability/ceiling/consistency_metric",
    "/reliability/ceiling/correction",
    "/reliability/ceiling/number_of_splits",
    "/reliability/ceiling/aggregation",
    "/reliability/ceiling/unit_of_reliability",
    "/reliability/ceiling/reliability_threshold",
    "/reliability/ceiling/temporal",
    "/reliability/ceiling/ceiling_summary",
    "/reliability/unit_inclusion_and_stability/unit_inclusion_criteria",
    "/reliability/unit_inclusion_and_stability/units_before_after_filtering",
    "/reliability/session_structure/session_structure",
    "/reliability/session_structure/drift_handling",
    "/reliability/session_structure/subject_variability_handling",
    "/reliability/description/what_limits_reliability",
    "/evaluation/mapping_and_comparison/mapping_method",
    "/evaluation/mapping_and_comparison/mapping_hyperparameters",
    "/evaluation/mapping_and_comparison/comparison_metric",
    "/evaluation/data_splits/cross_validation",
    "/evaluation/data_splits/split_unit",
    "/evaluation/data_splits/stratification",
    "/evaluation/data_splits/train_test_overlap",
)
PATH_SETS = {"neural": _NEURAL, "behavioral": _BEHAVIORAL}

DESCRIBED = frozenset(
    (
        "/common/benchmark_version",
        "/common/citation",
        "/common/benchmark_type",
        "/common/data_public",
        "/common/data_normalized",
        "/common/summary",
        "/common/overall_confidence",
        "/subjects/species",
        "/subjects/number_of_subjects",
        "/subjects/awake_or_anesthetized",
        "/subjects/species_of_subject",
        "/subjects/subject_expertise",
        "/subjects/exclusion_criteria",
        "/recording/field_strength",
        "/recording/tr",
        "/recording/brain_region",
        "/recording/hemisphere",
        "/recording/number_of_neurons_or_sites",
        "/response_processing/binning_sorting_normalization",
        "/experimental_paradigm/number_of_response_options",
        "/experimental_paradigm/feedback",
        "/stimulus_presentation/visual_degrees",
        "/stimulus_presentation/presentation_duration",
        "/stimulus_presentation/fixation_requirement",
        "/stimulus_presentation/masking",
        "/measurements/dependent_measures",
        "/measurements/reaction_time_recorded",
        "/measurements/confidence_recorded",
        "/image_level/consistency_metric",
        "/image_level/human_human_ceiling",
        "/reliability/noise/noise_ceiling_method",
        "/reliability/noise/paper_reported_reliability",
        "/reliability/ceiling/ceiling_value",
        "/reliability/ceiling/ceiling_method",
        "/reliability/ceiling/correction",
        "/reliability/ceiling/number_of_splits",
        "/reliability/ceiling/unit_of_reliability",
        "/reliability/ceiling/temporal",
        "/reliability/ceiling/ceiling_summary",
        "/reliability/unit_inclusion_and_stability/unit_inclusion_criteria",
        "/reliability/session_structure/session_structure",
        "/reliability/description/what_limits_reliability",
        "/evaluation/data_splits/train_test_overlap",
    )
)
UNITS = ("voxels", "units", "vertices", "channels", "electrodes", "neuroids")
ACCESS = {
    "recorded_data": ("public", "partial", "private", "not_stated"),
    "stimulus_set": ("public", "restricted", "private", "not_stated"),
    "brainscore_copy": ("public", "private", "not_stated"),
}
# Companion keys stand next to the value key as ``<key>_<suffix>`` (section 2.2).
# suffix -> paths that may have it (None: every value path).
COMPANIONS = {
    "description": DESCRIBED,
    "brainscore": None,
    "unit": frozenset({"/recording/number_of_neurons_or_sites"}),
    "tags": frozenset(TASK_WORDS),
}
COMPANION_LIMITS = {"description": 4000, "brainscore": 200}
MAX_TAGS = 20
NOTE = 4000
# Paths that a record with no card has (section 2.9); a value elsewhere is a card.
FILTER_PATHS = frozenset(
    {
        "/common/dataset",
        "/common/benchmark_type",
        "/common/data_public",
        "/common/data_access",
        "/common/stimulus_count",
        "/subjects/species",
        "/subjects/species_of_subject",
        "/recording/brain_region",
        "/subjects/task_during_recording",
        "/experimental_paradigm/paradigm",
    }
)
# Never edited on the website; any change in a PR is a protected change (3.4).
FIXED_PATHS = frozenset(
    {
        "/common/overall_confidence",
        "/common/benchmark_type",
        "/common/dataset",
        "/common/data_access",
    }
)
# The three token paths with the words yes and no: YAML 1.1 reads a bare yes as
# true, so true and false are accepted and returned as the words.
YES_NO_PATHS = frozenset(
    path for path, words in BENCHMARK_TOKENS.items() if {"yes", "no"} <= set(words)
)
MISSING = {
    "Not stated": "not_stated",
    "N/A": "not_applicable",
    "Runtime only": "runtime_only",
}
ENTRY_KEYS = {"sources", "assertions", "score_identifier"}
KIND_NAMES = {bool: "true or false", int: "an integer", float: "a number"}
KEBAB = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")


def missing(value, described=False):
    """Classify a value by the missing-value rule of section 2.2.

    Returns ``stated``, ``not_stated``, ``not_applicable`` or ``runtime_only``.
    A ``null`` value is stated only when it has a description (``described``).
    """
    if value is None:
        return "stated" if described else "not_stated"
    if isinstance(value, str):
        for word, meaning in MISSING.items():
            if value.startswith(word) and (
                len(value) == len(word) or value[len(word)] in " :;,("
            ):
                return meaning
    return "stated"


def groups(paths):
    """Sections and subsections of a path set (``/reliability``, ``/reliability/noise``)."""
    result = set()
    for path in paths:
        parts = path.strip("/").split("/")[:-1]
        for end in range(1, len(parts) + 1):
            result.add("/" + "/".join(parts[:end]))
    return result


def _parent(entry, path):
    node = get_path(entry, path.rsplit("/", 1)[0]) if path.count("/") > 1 else entry
    return node if isinstance(node, dict) else {}


def has_key(entry, path):
    """True when the value key of ``path`` is in the entry, also with ``null``."""
    return path.rsplit("/", 1)[1] in _parent(entry, path)


def companion(entry, path, suffix):
    """The companion ``<key>_<suffix>`` of ``path``, or None."""
    return _parent(entry, path).get(path.rsplit("/", 1)[1] + "_" + suffix)


def has_value(entry, path):
    """A value is stated: a value key that is not null, or null with a description."""
    return has_key(entry, path) and (
        get_path(entry, path) is not None
        or companion(entry, path, "description") is not None
    )


def field_state(entry, path):
    """Everything of one field that a change can touch: presence, value, companions."""
    return (
        has_key(entry, path),
        get_path(entry, path) if has_key(entry, path) else None,
        {suffix: companion(entry, path, suffix) for suffix in COMPANIONS},
        has_value(entry, path),
    )


def is_locked(entry, path):
    """Lock of a benchmark path (section 3.4).

    A fixed path is locked. A path with a value is locked when ``is_verified``.
    A path with no value is locked only by a ``verified`` assertion on the path
    itself, so a value that nobody stated can always be added.
    """
    return locked(entry, path, FIXED_PATHS, has_value(entry, path))


def _check_value(path, value, where):
    _, kind, limit = FIELD_SPECS[path]
    if value is None:
        return value
    if path in YES_NO_PATHS and type(value) is bool:
        return "yes" if value else "no"
    if kind is dict:
        if not isinstance(value, dict) or set(value) != set(ACCESS):
            raise MetadataError(
                where + ": expected exactly the keys " + ", ".join(ACCESS)
            )
        for key, allowed in ACCESS.items():
            if not isinstance(value[key], str) or value[key] not in allowed:
                raise MetadataError(
                    f"{where}/{key}: expected one of {', '.join(allowed)}"
                )
        return value
    if isinstance(value, str) and (kind is not str or path in BENCHMARK_TOKENS):
        if missing(value) == "stated" and not (
            path in BENCHMARK_TOKENS
            and (value in BENCHMARK_TOKENS[path] or value == OTHER)
        ):
            raise MetadataError(
                where
                + ": expected "
                + (
                    "one of " + ", ".join(BENCHMARK_TOKENS[path]) + ", other"
                    if path in BENCHMARK_TOKENS
                    else KIND_NAMES[kind]
                )
                + " or a text that starts with Not stated, N/A or Runtime only"
            )
        text(value, where, limit=TEXT)
        return value
    if kind is str:
        text(value, where, limit=limit)
    elif kind is bool:
        if type(value) is not bool:
            raise MetadataError(where + ": expected true or false")
    elif kind is int:
        maximum = MAX_COLUMN_INTEGER if FIELD_SPECS[path][0] else MAX_INTEGER
        if type(value) is not int or not 0 <= value <= maximum:
            raise MetadataError(where + ": expected an integer that is not negative")
    elif type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise MetadataError(where + ": expected a finite number that is not negative")
    return value


def _check_companion(path, suffix, value, where):
    if suffix in COMPANION_LIMITS:
        text(value, where, required=True, limit=COMPANION_LIMITS[suffix])
    elif suffix == "unit":
        if not isinstance(value, str) or value not in UNITS:
            raise MetadataError(where + ": expected one of " + ", ".join(UNITS))
    elif (
        not isinstance(value, list)
        or len(value) > MAX_TAGS
        or any(not isinstance(word, str) or not KEBAB.fullmatch(word) for word in value)
    ):
        raise MetadataError(
            where + f": expected a list of at most {MAX_TAGS} lowercase kebab words"
        )


def _split_companion(key, node_path, paths):
    """Return (value path, suffix) when ``key`` is a companion that is allowed."""
    for suffix, allowed in COMPANIONS.items():
        if key.endswith("_" + suffix):
            path = node_path + "/" + key[: -len(suffix) - 1]
            if path in paths and (allowed is None or path in allowed):
                return path, suffix
    return None


def _check_entry(identifier, entry):
    """Validate one entry in place; booleans on yes/no paths become the words."""
    common = entry.get("common") if isinstance(entry, dict) else None
    if not isinstance(common, dict):
        raise MetadataError(identifier + ": the section common is required")
    template = common.get("benchmark_type")
    if not isinstance(template, str) or template not in PATH_SETS:
        raise MetadataError(
            identifier + ": /common/benchmark_type must be neural or behavioral"
        )
    text(
        common.get("dataset"),
        identifier + " /common/dataset",
        required=True,
        limit=HEADLINE,
    )
    paths = set(PATH_SETS[template])
    sections = groups(paths)
    top = {section.strip("/") for section in sections if section.count("/") == 1}
    mapping(entry, top | ENTRY_KEYS, identifier)

    def walk(node, node_path):
        for key, value in list(node.items()):
            if not isinstance(key, str):
                raise MetadataError(f"{identifier} {node_path}: keys must be strings")
            here = node_path + "/" + key
            where = f"{identifier} {here}"
            if here in paths:
                node[key] = _check_value(here, value, where)
                continue
            split = _split_companion(key, node_path, paths)
            if split:
                path, suffix = split
                if path.rsplit("/", 1)[1] not in node:
                    raise MetadataError(where + ": a companion needs its value key")
                _check_companion(path, suffix, value, where)
            elif here in sections and isinstance(value, dict):
                walk(value, here)
            else:
                raise MetadataError(
                    where + f": not a path or companion of a {template} benchmark"
                )

    walk({k: v for k, v in entry.items() if k not in ENTRY_KEYS}, "")
    if (
        has_key(entry, "/common/data_public")
        and get_path(entry, "/common/data_access") is None
    ):
        raise MetadataError(
            identifier + ": /common/data_public needs /common/data_access"
        )
    sources = entry.get("sources", {})
    validate_sources(sources)
    assertions = entry.get("assertions", [])
    validate_assertions(assertions, sources, paths | sections, extra_keys=("note",))
    for assertion in assertions:
        text(assertion.get("note"), f"{identifier} assertion note", limit=NOTE)
    if "score_identifier" in entry:
        text(
            entry["score_identifier"],
            identifier + " score_identifier",
            required=True,
            limit=HEADLINE,
        )
    return entry


def validate(document, domain=None):
    """Validate a benchmark document; return a copy with yes and no as words."""
    mapping(document, {"schema_version", "domain", "benchmarks"}, "document")
    if document.get("schema_version") != "2.0":
        raise MetadataError('schema_version must be the string "2.0"')
    if not isinstance(document.get("domain"), str) or document["domain"] not in DOMAINS:
        raise MetadataError("domain must be vision or language")
    if domain is not None and document["domain"] != domain:
        raise MetadataError("Document domain does not match its repository")
    benchmarks = document.get("benchmarks")
    if not isinstance(benchmarks, dict) or not 1 <= len(benchmarks) <= 100:
        raise MetadataError("benchmarks must contain between 1 and 100 entries")
    document = copy.deepcopy(document)
    seen = set()
    for identifier, entry in document["benchmarks"].items():
        text(identifier, "benchmark identifier", required=True, limit=HEADLINE)
        if identifier.lower() in seen:
            raise MetadataError("Benchmark identifiers must be unique ignoring case")
        seen.add(identifier.lower())
        _check_entry(identifier, entry)
    aliases = set()
    for identifier, entry in document["benchmarks"].items():
        alias = entry.get("score_identifier")
        if alias is None:
            continue
        if alias.lower() in seen or alias.lower() in aliases:
            raise MetadataError(
                identifier
                + ": score_identifier must be unique and differ from every identifier"
            )
        aliases.add(alias.lower())
    return document


def _status(entry, path):
    covering = [
        a
        for a in entry.get("assertions", [])
        if path == a["path"] or path.startswith(a["path"] + "/")
    ]
    if not covering:
        return None
    return max(covering, key=lambda a: len(a["path"]))["status"]


def _field(entry, path):
    value = get_path(entry, path)
    description = companion(entry, path, "description")
    field = {
        "value": value,
        "missing": missing(value, description is not None),
        "status": _status(entry, path),
    }
    for suffix in COMPANIONS:
        if companion(entry, path, suffix) is not None:
            field[suffix] = companion(entry, path, suffix)
    _, sources = evidence(entry, path)
    field["sources"] = [
        dict(source, name=name) for name, source in sorted(sources.items())
    ]
    for assertion in entry.get("assertions", []):
        if assertion["path"] == path and assertion.get("note") is not None:
            field["note"] = assertion["note"]
    if path == "/common/data_public":
        field["access"] = get_path(entry, "/common/data_access")
        field["access_status"] = _status(entry, "/common/data_access")
    return field


def _column(fields, path):
    """A typed column: the value, or None when the value is missing (section 2.2)."""
    field = fields.get(path)
    if field is None or field["missing"] != "stated":
        return None
    return field["value"]


def to_tables(document):
    """Rows for the website record table (sections 3.3 and 5.2)."""
    document = validate(document)
    rows = []
    for identifier, entry in document["benchmarks"].items():
        template = entry["common"]["benchmark_type"]
        fields = {
            path: _field(entry, path)
            for path in PATH_SETS[template]
            if has_key(entry, path)
        }
        neural = template == "neural"
        task = (
            "/subjects/task_during_recording"
            if neural
            else "/experimental_paradigm/paradigm"
        )
        access = entry["common"].get("data_access") or {}
        sites = _column(fields, "/recording/number_of_neurons_or_sites")
        unit = companion(entry, "/recording/number_of_neurons_or_sites", "unit")
        rows.append(
            {
                "domain": document["domain"],
                "identifier": identifier,
                "score_identifier": entry.get("score_identifier"),
                "template": template,
                "dataset": entry["common"]["dataset"],
                "card_version": _column(fields, "/common/benchmark_version"),
                "summary": _column(fields, "/common/summary") or "",
                "overall_confidence": _column(fields, "/common/overall_confidence"),
                "has_card": any(
                    has_value(entry, path)
                    for path in PATH_SETS[template]
                    if path not in FILTER_PATHS
                ),
                "data_public": _column(fields, "/common/data_public"),
                "recorded_data_access": access.get("recorded_data"),
                "stimulus_access": access.get("stimulus_set"),
                "brainscore_access": access.get("brainscore_copy"),
                "species": _column(
                    fields,
                    "/subjects/species" if neural else "/subjects/species_of_subject",
                ),
                "brain_region": _column(fields, "/recording/brain_region"),
                "tasks": list(companion(entry, task, "tags") or []),
                "stimulus_count": _column(fields, "/common/stimulus_count"),
                "recording_sites": None
                if sites is None
                else f"{sites} {unit}" if unit else str(sites),
                "fields": fields,
            }
        )
    return {"benchmarks": rows}
