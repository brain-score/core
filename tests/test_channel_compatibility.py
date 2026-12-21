from types import SimpleNamespace

import pytest

from brainscore_core.compatibility import (
    CompatibilityError,
    benchmark_accepted_input_channels,
    benchmark_required_input_channels,
    check_channel_compatibility,
)
from brainscore_core.contract import Subject
from tests.unregistered import unregistered_family


class _Subject(Subject):
    def __init__(
        self,
        in_channels,
        out_channels,
        required_channels=None,
        identifier="subject",
    ):
        self._in_channels = set(in_channels)
        self._out_channels = set(out_channels)
        self._required_channels = set(required_channels or set())
        self._identifier = identifier
        self.process_called = False

    @property
    def identifier(self):
        return self._identifier

    @property
    def in_channels(self):
        return set(self._in_channels)

    @property
    def out_channels(self):
        return set(self._out_channels)

    @property
    def required_channels(self):
        return set(self._required_channels)

    def participate(self, session):
        self.process_called = True


class _Benchmark:
    def __init__(
        self,
        required_input_channels=None,
        requested_output_channels=None,
        required_modalities=None,
        accepted_modalities=None,
        region=None,
        identifier="benchmark",
    ):
        self.identifier = identifier
        if required_input_channels is not None:
            self.required_input_channels = required_input_channels
        if requested_output_channels is not None:
            self.requested_output_channels = requested_output_channels
        if required_modalities is not None:
            self.required_modalities = required_modalities
        if accepted_modalities is not None:
            self.accepted_modalities = accepted_modalities
        if region is not None:
            self.region = region


def test_channel_compatible_pair_passes():
    subject = _Subject(
        in_channels={"vision:image", "text"},
        out_channels={"neural:IT", "behavior"},
        required_channels={"vision:image"},
    )
    benchmark = _Benchmark(
        required_input_channels={"vision:image"},
        requested_output_channels={"neural:IT"},
    )

    check_channel_compatibility(subject, benchmark)


def test_partial_input_overlap_runs_and_no_overlap_raises():
    subject = _Subject(
        in_channels={"vision:image"},
        out_channels={"neural:IT"},
    )
    benchmark = _Benchmark(
        required_input_channels={"vision:image", "text"},
        requested_output_channels={"neural:IT"},
    )

    # Contract v3 rule 5.5: partial matches run; the dropped stream is reported.
    match = check_channel_compatibility(subject, benchmark)
    assert match.kind == "partial"
    assert match.dropped_inputs == {"text"}

    no_overlap = _Benchmark(
        required_input_channels={"text"},
        requested_output_channels={"neural:IT"},
    )
    with pytest.raises(CompatibilityError, match="text"):
        check_channel_compatibility(subject, no_overlap)


def test_missing_requested_output_channel_raises_with_channel_name():
    subject = _Subject(
        in_channels={"vision:image"},
        out_channels={"neural:IT"},
    )
    benchmark = _Benchmark(
        required_input_channels={"vision:image"},
        requested_output_channels={"neural:IT", "behavior"},
    )

    with pytest.raises(CompatibilityError, match="behavior"):
        check_channel_compatibility(subject, benchmark)


def test_unmet_subject_required_channel_raises_with_channel_name():
    subject = _Subject(
        in_channels={"vision:image", "text"},
        out_channels={"neural:IT"},
        required_channels={"text"},
    )
    benchmark = _Benchmark(
        required_input_channels={"vision:image"},
        requested_output_channels={"neural:IT"},
    )

    with pytest.raises(CompatibilityError, match="text"):
        check_channel_compatibility(subject, benchmark)


def test_incompatible_pair_raises_before_compute_not_zero_score():
    subject = _Subject(
        in_channels={"vision:image"},
        out_channels={"neural:IT"},
    )
    benchmark = _Benchmark(
        required_input_channels={"vision:image"},
        requested_output_channels={"behavior"},
    )

    with pytest.raises(CompatibilityError):
        check_channel_compatibility(subject, benchmark)

    assert subject.process_called is False


def test_a_subject_without_an_essential_input_is_na_before_compute():
    # Rule 5.1: a benchmark can name the inputs a subject must take.
    subject = _Subject(in_channels={"text", "vision:image"}, out_channels={"behavior:text"})
    benchmark = _Benchmark(
        required_input_channels={"text", "vision:image", "vision:video"},
        requested_output_channels={"behavior:text"},
    )
    benchmark.essential_input_channels = {"vision:video"}

    with pytest.raises(CompatibilityError, match="vision:video") as error:
        check_channel_compatibility(subject, benchmark)
    assert error.value.channels == {"vision:video"}
    assert subject.process_called is False

    video_subject = _Subject(in_channels={"text", "vision:video"}, out_channels={"behavior:text"})
    assert check_channel_compatibility(video_subject, benchmark).dropped_inputs == {"vision:image"}


def test_an_essential_input_the_benchmark_does_not_send_is_malformed():
    subject = _Subject(in_channels={"text", "vision:video"}, out_channels={"behavior:text"})
    benchmark = _Benchmark(
        required_input_channels={"text"},
        requested_output_channels={"behavior:text"},
    )
    benchmark.essential_input_channels = {"vision:video"}

    with pytest.raises(ValueError, match="vision:video"):
        check_channel_compatibility(subject, benchmark)


def test_required_input_channels_derive_from_required_modalities():
    subject = _Subject(
        in_channels={"vision:image"},
        out_channels={"neural:IT"},
    )
    benchmark = _Benchmark(
        required_modalities={"vision"},
        region="IT",
    )

    assert benchmark_required_input_channels(benchmark) == {"vision:image"}
    check_channel_compatibility(subject, benchmark)


def test_accepted_input_channels_derive_from_accepted_modalities():
    subject = _Subject(
        in_channels={"vision:image"},
        out_channels={"neural:IT"},
        required_channels={"vision:image"},
    )
    benchmark = _Benchmark(
        accepted_modalities={"vision", "video"},
        region="IT",
    )

    assert benchmark_required_input_channels(benchmark) == set()
    # each modality names its own form: image or video
    assert benchmark_accepted_input_channels(benchmark) == {"vision:image", "vision:video"}
    check_channel_compatibility(subject, benchmark)


def test_accepted_input_channels_raise_when_subject_has_none():
    subject = _Subject(
        in_channels={"text"},
        out_channels={"neural:IT"},
    )
    benchmark = _Benchmark(
        accepted_modalities={"vision", "video"},
        region="IT",
    )

    with pytest.raises(CompatibilityError, match="vision"):
        check_channel_compatibility(subject, benchmark)


def test_unknown_channel_declaration_raises():
    subject = _Subject(
        in_channels={"vision:image"},
        out_channels={"neural:IT"},
    )
    unknown = unregistered_family()
    benchmark = _Benchmark(
        required_input_channels={unknown},
        requested_output_channels={"neural:IT"},
    )

    with pytest.raises(ValueError, match=unknown):
        check_channel_compatibility(subject, benchmark)


def test_wrong_direction_channel_declaration_raises():
    subject = _Subject(
        in_channels={"vision:image"},
        out_channels={"neural:IT"},
    )
    benchmark = _Benchmark(
        required_input_channels={"behavior"},
        requested_output_channels={"neural:IT"},
    )

    with pytest.raises(ValueError, match="behavior"):
        check_channel_compatibility(subject, benchmark)


def test_invalid_addressed_channel_declaration_raises():
    subject = _Subject(
        in_channels={"text"},
        out_channels={"neural:IT"},
    )
    benchmark = _Benchmark(
        required_input_channels={"text:left"},
        requested_output_channels={"neural:IT"},
    )

    with pytest.raises(ValueError, match="not addressable"):
        check_channel_compatibility(subject, benchmark)


def test_invalid_channel_grammar_raises():
    subject = _Subject(
        in_channels={"vision:image"},
        out_channels={"neural:IT"},
    )
    benchmark = _Benchmark(
        required_input_channels={"vision:image"},
        requested_output_channels={"neural:"},
    )

    with pytest.raises(ValueError, match="invalid channel"):
        check_channel_compatibility(subject, benchmark)


def test_bare_vision_declaration_raises_for_subject_and_benchmark():
    with pytest.raises(ValueError, match="names its form"):
        check_channel_compatibility(
            _Subject(in_channels={"vision"}, out_channels={"neural:IT"}),
            _Benchmark(required_input_channels={"vision:image"},
                       requested_output_channels={"neural:IT"}))
    with pytest.raises(ValueError, match="names its form"):
        check_channel_compatibility(
            _Subject(in_channels={"vision:image"}, out_channels={"neural:IT"}),
            _Benchmark(required_input_channels={"vision"},
                       requested_output_channels={"neural:IT"}))


def test_image_subject_and_video_benchmark_do_not_match():
    subject = _Subject(in_channels={"vision:image"}, out_channels={"neural:IT"})
    benchmark = _Benchmark(required_input_channels={"vision:video"},
                           requested_output_channels={"neural:IT"})
    with pytest.raises(CompatibilityError):
        check_channel_compatibility(subject, benchmark)


# ── output_inputs: the inputs an output can be answered from ──────────


class _Listing(_Subject):
    """A vision-language subject: its vision region needs a visual input."""

    def __init__(self, output_inputs, **kwargs):
        super().__init__(**kwargs)
        self._output_inputs = output_inputs

    @property
    def output_inputs(self):
        return self._output_inputs


def test_output_inputs_is_empty_by_default_and_changes_nothing():
    subject = _Subject({"text"}, {"neural:IT"})
    assert subject.output_inputs == {}
    match = check_channel_compatibility(subject, _Benchmark(
        required_input_channels={"text"}, requested_output_channels={"neural:IT"}))
    assert match.kind == "full"


def _vision_language(**kwargs):
    return _Listing({"neural:IT": frozenset({"vision:image", "vision:video"}),
                     "neural:language": frozenset({"text"})},
                    in_channels={"vision:image", "vision:video", "text"},
                    out_channels={"neural:IT", "neural:language"}, **kwargs)


def test_a_listed_output_runs_when_the_benchmark_sends_one_of_its_inputs():
    match = check_channel_compatibility(_vision_language(), _Benchmark(
        required_input_channels={"vision:video", "audio"},
        requested_output_channels={"neural:IT"}))
    assert match.consumed_inputs == {"vision:video"}


def test_a_listed_output_is_na_when_the_benchmark_sends_none_of_its_inputs():
    with pytest.raises(CompatibilityError,
                       match=r"answers 'neural:IT' only from the inputs .*'vision:image'.*"
                             r"takes in only \{'text'\}"):
        check_channel_compatibility(_vision_language(), _Benchmark(
            required_input_channels={"text"}, requested_output_channels={"neural:IT"}))
    # The unlisted output, and the listed output whose input is sent, still run.
    check_channel_compatibility(_vision_language(), _Benchmark(
        required_input_channels={"text"}, requested_output_channels={"neural:language"}))


@pytest.mark.parametrize("subject_in", [{"text", "stimulation"}, {"text"}])
def test_an_unlisted_perturbation_record_is_answered_only_from_intervention_inputs(subject_in):
    """A lesion record answers a lesion: a subject that takes no intervention the benchmark sends is N/A."""
    benchmark = _Benchmark(required_input_channels={"text", "lesion"},
                           requested_output_channels={"behavior", "perturbation"})
    subject = _Subject(subject_in, {"behavior", "perturbation"})
    with pytest.raises(CompatibilityError, match=r"answers 'perturbation' only from the inputs"):
        check_channel_compatibility(subject, benchmark)
    assert not subject.process_called
    match = check_channel_compatibility(_Subject({"text", "lesion"}, {"behavior", "perturbation"}), benchmark)
    assert match.consumed_inputs == {"text", "lesion"}


def test_a_listed_perturbation_record_keeps_the_listing():
    subject = _Listing({"perturbation": frozenset({"stimulation"})},
                       in_channels={"text", "stimulation", "lesion"}, out_channels={"perturbation"})
    with pytest.raises(CompatibilityError, match=r"answers 'perturbation' only from the inputs \{'stimulation'\}"):
        check_channel_compatibility(subject, _Benchmark(required_input_channels={"text", "lesion"},
                                                        requested_output_channels={"perturbation"}))


@pytest.mark.parametrize("listed", [{"text"}, {"text", "lesion"}])
def test_a_perturbation_record_listed_from_another_input_is_a_malformed_declaration(listed):
    """The record answers an intervention in every case, also when a subject lists it itself."""
    subject = _Listing({"perturbation": frozenset(listed)},
                       in_channels={"text", "lesion"}, out_channels={"perturbation"})
    with pytest.raises(ValueError, match=r"lists 'perturbation' in output_inputs from \{'text'\}.*"
                                         r"list only intervention inputs"):
        check_channel_compatibility(subject, _Benchmark(required_input_channels={"text", "lesion"},
                                                        requested_output_channels={"perturbation"}))


def test_the_existing_rules_still_hold_with_a_listing():
    with pytest.raises(CompatibilityError, match="cannot produce output channels"):
        check_channel_compatibility(_vision_language(), _Benchmark(
            required_input_channels={"text"}, requested_output_channels={"neural:V4"}))
    with pytest.raises(CompatibilityError, match="takes in none of the inputs"):
        check_channel_compatibility(_vision_language(), _Benchmark(
            required_input_channels={"audio"}, requested_output_channels={"neural:language"}))
    with pytest.raises(CompatibilityError, match="hard-requires"):
        check_channel_compatibility(_vision_language(required_channels={"text"}), _Benchmark(
            required_input_channels={"vision:image"}, requested_output_channels={"neural:IT"}))


def test_listed_inputs_are_compared_with_the_inputs_the_subject_takes_in():
    """A listed input the benchmark sends but the subject does not take in does not count."""
    subject = _Listing({"neural:IT": frozenset({"vision:image"})},
                       in_channels={"vision:image", "text"}, out_channels={"neural:IT"})
    match = check_channel_compatibility(subject, _Benchmark(
        required_input_channels={"vision:image", "audio"},
        requested_output_channels={"neural:IT"}))
    assert match.consumed_inputs == {"vision:image"}


@pytest.mark.parametrize("listing, message", [
    ({"neural:V4": frozenset({"vision:image"})}, "not in out_channels"),
    ({"neural:IT": frozenset({"audio"})}, "not in in_channels"),
])
def test_an_inconsistent_listing_is_an_error(listing, message):
    subject = _Listing(listing, in_channels={"vision:image", "text"}, out_channels={"neural:IT"})
    with pytest.raises(ValueError, match=message):
        check_channel_compatibility(subject, _Benchmark(
            required_input_channels={"vision:image"}, requested_output_channels={"neural:IT"}))


def test_an_empty_listed_set_is_an_error_and_an_absent_entry_is_unrestricted():
    bench = _Benchmark(required_input_channels={"text"}, requested_output_channels={"neural:IT"})
    empty = _Listing({"neural:IT": frozenset()}, in_channels={"text"}, out_channels={"neural:IT"})
    with pytest.raises(ValueError, match="must name at least one input"):
        check_channel_compatibility(empty, bench)
    absent = _Listing({}, in_channels={"text"}, out_channels={"neural:IT"})
    assert check_channel_compatibility(absent, bench).kind == "full"


# ── A defect is reported before any mismatch of the pair ──────────────────────

class _DeclaredSubject(Subject):
    identifier = 'declared'
    in_channels = frozenset({'text'})
    out_channels = frozenset({'behavior'})       # no neural:IT: a mismatch with the benchmark
    required_channels = frozenset()
    output_inputs = {}
    traits = frozenset()

    def participate(self, session):
        pass


def _mismatched_benchmark(**fields):
    values = dict(identifier='mismatched', required_input_channels=frozenset({'text'}),
                  requested_output_channels=frozenset({'neural:IT'}))
    return SimpleNamespace(**(values | fields))


@pytest.mark.parametrize('subject_fields, benchmark_fields, message', [
    ({'output_inputs': {'behavior': frozenset({'audio'})}}, {}, 'output_inputs'),
    ({'output_inputs': {'neural:V1': frozenset({'text'})}}, {}, 'output_inputs'),
    ({'required_channels': frozenset({'audio'})}, {}, 'not in its in_channels'),
    ({'traits': frozenset({'memory:trial_history'})}, {}, "'control'"),
    ({}, {'trial_memory': 'forever'}, 'trial_memory'),
    ({}, {'required_input_channels': frozenset({'vision'})}, 'vision'),
    ({}, {'required_input_channels': frozenset({'neural:IT'})}, 'registry marks'),
    ({'in_channels': frozenset({'text', 'neural:IT'})}, {}, 'registry marks'),
], ids=['output-inputs-undeclared-input', 'output-inputs-undeclared-output', 'required-not-in-inputs',
        'history-without-control', 'trial-memory', 'bare-vision', 'benchmark-direction',
        'subject-direction'])
def test_a_defect_is_reported_even_when_the_pair_also_mismatches(subject_fields, benchmark_fields,
                                                                  message):
    subject = type('Subject', (_DeclaredSubject,), subject_fields)()
    with pytest.raises(ValueError, match=message):
        check_channel_compatibility(subject, _mismatched_benchmark(**benchmark_fields))


def test_the_mismatch_alone_is_not_applicable():
    with pytest.raises(CompatibilityError, match='neural:IT'):
        check_channel_compatibility(_DeclaredSubject(), _mismatched_benchmark())


@pytest.mark.parametrize('owner, field, others', [
    ('subject', 'in_channels', {'text', 'vision'}),
    ('subject', 'out_channels', {'behavior', 'text'}),
    ('benchmark', 'required_input_channels', {'text', 'vision'}),
    ('benchmark', 'requested_output_channels', {'text'}),
], ids=['subject-inputs', 'subject-outputs', 'benchmark-inputs', 'benchmark-outputs'])
def test_an_unknown_channel_does_not_hide_a_malformed_one_in_the_same_collection(
        owner, field, others):
    fields = {field: frozenset(others | {unregistered_family()})}
    subject_fields, benchmark_fields = (fields, {}) if owner == 'subject' else ({}, fields)
    subject = type('Subject', (_DeclaredSubject,), subject_fields)()
    with pytest.raises(ValueError):
        check_channel_compatibility(subject, _mismatched_benchmark(**benchmark_fields))


def test_an_unknown_channel_alone_is_a_malformed_declaration():
    unknown = unregistered_family()
    subject = type('Subject', (_DeclaredSubject,), {'in_channels': frozenset({'text', unknown})})()
    with pytest.raises(ValueError, match=unknown):
        check_channel_compatibility(subject, _mismatched_benchmark())


# --- rule 5.2: an instruction alone does not make a pair applicable ----------------

def test_an_instruction_alone_does_not_make_a_pair_applicable():
    subject = _Subject({"instruction"}, {"behavior:choice"}, identifier="instruction-only")
    benchmark = _Benchmark(required_input_channels={"instruction", "text"},
                           requested_output_channels={"behavior:choice"}, identifier="reading")
    # The message names the subject, the benchmark, the stimulus input it lacks and the rule.
    with pytest.raises(CompatibilityError, match=r"(?s)'instruction-only'.*'reading'.*\{'text'\}"
                                                 r".*instruction alone does not make a pair applicable"):
        check_channel_compatibility(subject, benchmark)
    assert not subject.process_called


def test_a_stimulus_input_with_the_instruction_makes_a_pair_applicable():
    benchmark = _Benchmark(required_input_channels={"instruction", "text"},
                           requested_output_channels={"behavior:choice"})
    match = check_channel_compatibility(_Subject({"instruction", "text"}, {"behavior:choice"}), benchmark)
    assert match.consumed_inputs == {"instruction", "text"}
    match = check_channel_compatibility(_Subject({"text"}, {"behavior:choice"}), benchmark)
    assert match.consumed_inputs == {"text"}


def test_an_object_that_is_not_a_subject_is_refused_with_a_remedy():
    # Every declaration is present, so only the contract type decides the refusal.
    duck = SimpleNamespace(identifier='duck', in_channels={'text'}, out_channels={'behavior'},
                           required_channels=set(), output_inputs={},
                           participate=lambda session: None, reset=lambda: None)
    benchmark = _Benchmark(required_input_channels={'text'}, requested_output_channels={'behavior'})
    with pytest.raises(TypeError, match='subclass Subject'):
        check_channel_compatibility(duck, benchmark)

    class Registered:       # a virtual subclass: isinstance is true, the base never ran
        identifier, in_channels, out_channels = 'registered', {'text'}, {'behavior'}
        required_channels, output_inputs = set(), {}

        def participate(self, session):
            pass

    Subject.register(Registered)
    with pytest.raises(TypeError, match='subclass Subject'):
        check_channel_compatibility(Registered(), benchmark)


class _UnitsSubject(_Subject):
    """A subject with traits, for example ``units:<space>`` (it predicts the units of a brain space itself)."""

    def __init__(self, traits=(), in_channels=("vision:image",), out_channels=("neural:IT",)):
        super().__init__(in_channels=in_channels, out_channels=out_channels, identifier="direct-model")
        self._traits = set(traits)

    @property
    def traits(self):
        return set(self._traits)


def _direct_benchmark(**fields):
    benchmark = _Benchmark(required_input_channels={"vision:image"}, requested_output_channels={"neural:IT"},
                           identifier="voxels")
    for name, value in fields.items():
        setattr(benchmark, name, value)
    return benchmark


# The text of unified ``direct_refusal`` (brainscore/benchmarks/_voxel_benchmark.py), word for word.
_REFUSAL = ("direct-model predicts the units of fsaverage5 itself (units:fsaverage5), and voxels has no direct "
            "step for fsaverage5 (its direct spaces: {spaces}). Score the fitted twin of the model there.")


@pytest.mark.parametrize("fields, spaces", [
    ({}, "none"),
    ({"direct_spaces": frozenset()}, "none"),
    ({"direct_spaces": frozenset({"fsaverage", "fsaverage6"})}, "['fsaverage', 'fsaverage6']"),
])
def test_a_units_subject_is_na_on_a_benchmark_with_no_direct_step_for_its_space(fields, spaces):
    with pytest.raises(CompatibilityError) as error:
        check_channel_compatibility(_UnitsSubject({"units:fsaverage5"}), _direct_benchmark(**fields))
    assert str(error.value) == _REFUSAL.format(spaces=spaces)
    assert error.value.channels == frozenset()


def test_a_units_subject_matches_a_benchmark_with_a_direct_step_for_its_space_as_without_the_trait():
    benchmark = _direct_benchmark(direct_spaces=frozenset({"fsaverage", "fsaverage5"}))
    match = check_channel_compatibility(_UnitsSubject({"units:fsaverage5", "choice:any_labels"}), benchmark)
    assert match == check_channel_compatibility(_UnitsSubject({"choice:any_labels"}), benchmark)


@pytest.mark.parametrize("fields", [{}, {"direct_spaces": frozenset()}, {"direct_spaces": frozenset({"fsaverage"})}])
def test_a_subject_with_no_units_trait_is_unchanged_by_direct_spaces(fields):
    plain = check_channel_compatibility(_UnitsSubject({"choice:any_labels"}), _direct_benchmark())
    assert check_channel_compatibility(_UnitsSubject({"choice:any_labels"}), _direct_benchmark(**fields)) == plain


@pytest.mark.parametrize("direct_spaces", [["fsaverage", "fsaverage5"], ("fsaverage5",), {"fsaverage5"}])
def test_a_list_tuple_or_set_of_direct_spaces_matches_as_a_frozenset(direct_spaces):
    subject = _UnitsSubject({"units:fsaverage5"})
    assert (check_channel_compatibility(subject, _direct_benchmark(direct_spaces=direct_spaces))
            == check_channel_compatibility(subject, _direct_benchmark(direct_spaces=frozenset({"fsaverage5"}))))


def test_a_bare_string_of_direct_spaces_is_a_type_error_not_a_substring_match():
    # 'fsaverage' is a substring of 'fsaverage5': read as a container of characters it would match.
    with pytest.raises(TypeError, match=r"Benchmark 'voxels' sets direct_spaces to 'fsaverage5'; give a set"):
        check_channel_compatibility(_UnitsSubject({"units:fsaverage"}), _direct_benchmark(direct_spaces="fsaverage5"))


@pytest.mark.parametrize("direct_spaces", [["fsaverage5", 5], (None,), None, {"fsaverage5": 1}, b"fsaverage5"])
def test_a_direct_spaces_that_is_not_a_collection_of_str_is_a_type_error(direct_spaces):
    with pytest.raises(TypeError, match=r"Benchmark 'voxels' sets direct_spaces to ") as error:
        check_channel_compatibility(_UnitsSubject({"units:fsaverage5"}), _direct_benchmark(direct_spaces=direct_spaces))
    assert repr(direct_spaces) in str(error.value)


def test_a_malformed_direct_spaces_is_refused_for_every_subject_before_a_channel_refusal():
    for subject in (_UnitsSubject({"choice:any_labels"}), _UnitsSubject({"units:fsaverage5"}, out_channels=("neural:V1",))):
        with pytest.raises(TypeError, match="sets direct_spaces to 'fsaverage5'"):
            check_channel_compatibility(subject, _direct_benchmark(direct_spaces="fsaverage5"))


def test_two_units_traits_are_a_malformed_declaration():
    subject = _UnitsSubject({"units:fsaverage5", "units:fsaverage"})
    with pytest.raises(ValueError, match=r"a subject predicts the units of one space; direct-model declares "
                                         r"\['units:fsaverage', 'units:fsaverage5'\]"):
        check_channel_compatibility(subject, _direct_benchmark(direct_spaces=frozenset({"fsaverage5"})))


def test_a_channel_refusal_and_a_missing_trait_come_before_the_direct_refusal():
    subject = _UnitsSubject({"units:fsaverage5"}, out_channels=("neural:V1",))
    with pytest.raises(CompatibilityError, match="cannot produce output channels") as error:
        check_channel_compatibility(subject, _direct_benchmark())
    assert error.value.channels == frozenset({"neural:IT"})
    with pytest.raises(CompatibilityError, match="requires subject traits"):
        check_channel_compatibility(_UnitsSubject({"units:fsaverage5"}),
                                    _direct_benchmark(required_traits={"choice:any_labels"}))
