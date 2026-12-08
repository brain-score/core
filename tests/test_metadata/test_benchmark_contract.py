"""Benchmark metadata contract (design: web/metadata/benchmarks/design.md, job C1)."""

import unittest
from copy import deepcopy
from pathlib import Path

from brainscore_core.metadata import MetadataError, dump, load, validate
from brainscore_core.metadata import benchmarks
from brainscore_core.metadata.policy import evidence, is_verified

EXAMPLES = Path(__file__).parent / "benchmark_examples"


def minimum_record():
    """The minimum record of design section 2.9."""
    return {
        "schema_version": "2.0",
        "domain": "vision",
        "benchmarks": {
            "Marques2020_Ringach2002-circular_variance": {
                "common": {
                    "dataset": "Marques2020 (Ringach2002)",
                    "benchmark_type": "neural",
                    "data_public": "yes",
                    "data_access": {
                        "recorded_data": "not_stated",
                        "stimulus_set": "not_stated",
                        "brainscore_copy": "not_stated",
                    },
                    "stimulus_count": 1152,
                },
                "recording": {"brain_region": "v1"},
                "sources": {
                    "plugin_metadata": {
                        "kind": "unreviewed",
                        "citation": "Existing plugin metadata; primary sources need review.",
                    }
                },
                "assertions": [
                    {"path": "/common", "status": "probable", "sources": ["plugin_metadata"]},
                    {"path": "/common/dataset", "status": "probable", "sources": ["plugin_metadata"]},
                    {"path": "/common/data_access", "status": "probable", "sources": ["plugin_metadata"]},
                    {"path": "/recording", "status": "probable", "sources": ["plugin_metadata"]},
                ],
            }
        },
    }


def card():
    """A small neural card with a verified section, a paper source and a field override."""
    return {
        "schema_version": "2.0",
        "domain": "vision",
        "benchmarks": {
            "Example.IT-pls": {
                "common": {
                    "dataset": "Example2020",
                    "benchmark_type": "neural",
                    "data_public": "no",
                    "data_access": {
                        "recorded_data": "private",
                        "stimulus_set": "not_stated",
                        "brainscore_copy": "private",
                    },
                    "overall_confidence": "high",
                },
                "subjects": {
                    "species": "macaque",
                    "number_of_subjects": 2,
                    "age": "Not stated (adult)",
                },
                "recording": {
                    "number_of_neurons_or_sites": 168,
                    "number_of_neurons_or_sites_unit": "units",
                },
                "stimulus_presentation": {
                    "visual_degrees": None,
                    "visual_degrees_description": "6-8 deg",
                    "presentation_duration": 100,
                },
                "sources": {
                    "dataset_paper": {"kind": "paper", "url": "https://doi.org/10.1/x"},
                    "benchmark_code": {"kind": "other", "url": "https://github.com/x/y"},
                    "curation_workbook": {"kind": "unreviewed", "citation": "workbook"},
                },
                "assertions": [
                    {"path": "/common", "status": "verified", "sources": ["dataset_paper"]},
                    {"path": "/common/data_access", "status": "probable", "sources": ["curation_workbook"]},
                    {"path": "/subjects", "status": "verified", "sources": ["dataset_paper"]},
                    {
                        "path": "/subjects/age",
                        "status": "undocumented",
                        "sources": ["dataset_paper"],
                        "note": "Dissent: one answer gives adult.",
                    },
                    {"path": "/recording", "status": "probable", "sources": ["benchmark_code"]},
                    {"path": "/stimulus_presentation", "status": "verified", "sources": ["dataset_paper"]},
                ],
            }
        },
    }


def entry_of(document):
    return next(iter(document["benchmarks"].values()))


def rejects(test, document, *changes):
    """Apply each change to a copy of ``document`` and assert that it fails validation."""
    for change in changes:
        doc = deepcopy(document)
        change(doc)
        with test.subTest(change=change.__name__ if hasattr(change, "__name__") else change):
            with test.assertRaises(MetadataError):
                validate(doc)


class ExampleTests(unittest.TestCase):
    def test_example_files_load_and_validate_unchanged(self):
        files = sorted(EXAMPLES.glob("*.yaml"))
        self.assertEqual(len(files), 2)
        for path in files:
            with self.subTest(path=path.name):
                content = path.read_text()
                document = load(content, "vision")
                self.assertEqual(len(document["benchmarks"]), 1)
                self.assertEqual(load(dump(document)), document)

    def test_example_rows(self):
        neural = benchmarks.to_tables(load((EXAMPLES / "neural-MajajHong2015.IT-pls.yaml").read_text()))
        row = neural["benchmarks"][0]
        self.assertEqual(row["template"], "neural")
        self.assertEqual(row["species"], "macaque")
        self.assertEqual(row["brain_region"], "it")
        self.assertEqual(row["recording_sites"], "168 units")
        self.assertEqual(row["tasks"], ["passive-viewing", "fixation", "reward"])
        self.assertTrue(row["has_card"])
        self.assertEqual(row["fields"]["/subjects/age"]["missing"], "not_stated")
        self.assertEqual(row["fields"]["/recording/tr"]["missing"], "not_applicable")
        self.assertEqual(row["fields"]["/reliability/ceiling/ceiling_error"]["missing"], "runtime_only")
        behavioral = benchmarks.to_tables(load((EXAMPLES / "behavioral-Rajalingham2018-i2n.yaml").read_text()))
        row = behavioral["benchmarks"][0]
        self.assertEqual(row["species"], "human")
        self.assertEqual(row["tasks"], ["2afc", "match-to-sample"])
        self.assertIsNone(row["brain_region"])


class DispatchTests(unittest.TestCase):
    def test_load_and_validate_dispatch_on_the_top_key(self):
        content = dump(minimum_record())
        self.assertIn("benchmarks:", content)
        self.assertEqual(load(content), minimum_record())

    def test_both_top_keys_fail(self):
        doc = minimum_record()
        doc["models"] = {"example": {}}
        with self.assertRaises(MetadataError):
            validate(doc)

    def test_model_document_still_rejects_unknown_top_key(self):
        doc = {"schema_version": "2.0", "domain": "vision", "models": {"m": {}}, "other": 1}
        with self.assertRaises(MetadataError):
            validate(doc)


class YesNoTests(unittest.TestCase):
    def test_bare_yes_on_data_public_is_read_as_yes(self):
        content = dump(minimum_record()).replace("data_public: 'yes'", "data_public: yes")
        self.assertIn("data_public: yes\n", content)
        document = load(content)
        self.assertEqual(entry_of(document)["common"]["data_public"], "yes")

    def test_validate_returns_yes_for_true_and_no_for_false(self):
        doc = minimum_record()
        entry_of(doc)["common"]["data_public"] = True
        self.assertEqual(entry_of(validate(doc))["common"]["data_public"], "yes")
        self.assertIs(entry_of(doc)["common"]["data_public"], True)
        entry_of(doc)["common"]["data_public"] = False
        self.assertEqual(entry_of(validate(doc))["common"]["data_public"], "no")
        self.assertIn("data_public: 'yes'", dump(minimum_record()))

    def test_true_on_other_token_paths_fails(self):
        doc = card()
        entry_of(doc)["subjects"]["species"] = True
        with self.assertRaises(MetadataError):
            validate(doc)


class RuleTests(unittest.TestCase):
    """One failing case for each error rule of design section 2.6."""

    def test_top_keys_are_exactly_schema_version_domain_benchmarks(self):
        rejects(
            self,
            card(),
            lambda d: d.update(extra=1),
            lambda d: d.pop("domain"),
            lambda d: d.update(schema_version="1.0"),
            lambda d: d.update(domain="audio"),
            lambda d: d.update(benchmarks={}),
            lambda d: d.update(benchmarks={f"b{i}": entry_of(card()) for i in range(101)}),
        )
        with self.assertRaises(MetadataError):
            validate(card(), "language")

    def test_identifiers_unique_without_case(self):
        doc = card()
        doc["benchmarks"]["example.it-PLS"] = entry_of(card())
        with self.assertRaises(MetadataError):
            validate(doc)

    def test_yaml_rules_of_the_model_contract(self):
        content = dump(card())
        for bad in (
            content.replace("domain: vision", "domain: vision\ndomain: vision"),
            content.replace("benchmarks:", "x: &a 1\nbenchmarks:"),
            content + "#" * 512_001,
        ):
            with self.assertRaises(MetadataError):
                load(bad)

    def test_entry_keys(self):
        rejects(
            self,
            card(),
            lambda d: entry_of(d).update(template="neural"),
            lambda d: entry_of(d).update(card={}),
            # a behavioral section in a neural entry
            lambda d: entry_of(d).update(image_level={"consistency_metric": "r"}),
            lambda d: entry_of(d).pop("common"),
        )

    def test_benchmark_type_and_dataset(self):
        rejects(
            self,
            card(),
            lambda d: entry_of(d)["common"].update(benchmark_type="engineering"),
            lambda d: entry_of(d)["common"].update(benchmark_type="other"),
            lambda d: entry_of(d)["common"].update(benchmark_type="Not stated"),
            lambda d: entry_of(d)["common"].pop("benchmark_type"),
            lambda d: entry_of(d)["common"].pop("dataset"),
            lambda d: entry_of(d)["common"].update(dataset="x" * 201),
            lambda d: entry_of(d)["common"].update(dataset=" "),
        )

    def test_value_keys_are_paths_of_the_type_or_allowed_companions(self):
        rejects(
            self,
            card(),
            # a behavioral path in a neural entry
            lambda d: entry_of(d)["subjects"].update(species_of_subject="human"),
            lambda d: entry_of(d)["subjects"].update(unknown="x"),
            # /subjects/age has no description key (section 2.3)
            lambda d: entry_of(d)["subjects"].update(age_description="adult"),
            # _unit is only on /recording/number_of_neurons_or_sites
            lambda d: entry_of(d)["subjects"].update(number_of_subjects_unit="units"),
            # _tags is only on the two task paths
            lambda d: entry_of(d)["subjects"].update(species_tags=["x"]),
            # a companion with no value key
            lambda d: entry_of(d)["subjects"].update(sex_brainscore="male"),
            # a section where a value is expected
            lambda d: entry_of(d)["subjects"].update(age={"x": 1}),
        )

    def test_kind_of_each_value(self):
        rejects(
            self,
            card(),
            lambda d: entry_of(d)["subjects"].update(sex="x" * 1001),
            lambda d: entry_of(d)["common"].update(summary="x" * 201),
            lambda d: entry_of(d)["subjects"].update(sex=3),
            lambda d: entry_of(d)["subjects"].update(species="primate"),
            lambda d: entry_of(d)["subjects"].update(number_of_subjects=-1),
            lambda d: entry_of(d)["subjects"].update(number_of_subjects=2.5),
            lambda d: entry_of(d)["subjects"].update(number_of_subjects=True),
            lambda d: entry_of(d)["stimulus_presentation"].update(presentation_duration=float("nan")),
            lambda d: entry_of(d)["stimulus_presentation"].update(fixation_requirement="yes"),
            lambda d: entry_of(d)["common"].update(stimulus_count=2147483648),
        )

    def test_text_on_number_path_must_be_a_missing_value_text(self):
        for value in ("about 50", "8 deg", "Not statedd", "NA (none)"):
            doc = card()
            entry_of(doc)["stimulus_presentation"]["presentation_duration"] = value
            with self.subTest(value=value), self.assertRaises(MetadataError):
                validate(doc)
        for value in ("Not stated", "N/A (electrophysiology)", "Runtime only (SEM, 10 splits)", "Not stated: x"):
            doc = card()
            entry_of(doc)["stimulus_presentation"]["presentation_duration"] = value
            entry_of(doc)["stimulus_presentation"]["fixation_requirement"] = value
            entry_of(doc)["subjects"]["species"] = value
            with self.subTest(value=value):
                validate(doc)

    def test_unit_tags_and_data_access(self):
        rejects(
            self,
            card(),
            lambda d: entry_of(d)["recording"].update(number_of_neurons_or_sites_unit="neurons"),
            lambda d: entry_of(d)["subjects"].update(
                task_during_recording="Passive", task_during_recording_tags=["Passive Viewing"]
            ),
            lambda d: entry_of(d)["subjects"].update(
                task_during_recording="Passive", task_during_recording_tags=["a"] * 21
            ),
            lambda d: entry_of(d)["subjects"].update(
                task_during_recording="Passive", task_during_recording_tags="passive-viewing"
            ),
            lambda d: entry_of(d)["common"]["data_access"].pop("stimulus_set"),
            lambda d: entry_of(d)["common"]["data_access"].update(extra="public"),
            lambda d: entry_of(d)["common"]["data_access"].update(brainscore_copy="restricted"),
            lambda d: entry_of(d)["common"]["data_access"].update(recorded_data=None),
        )

    def test_data_public_without_data_access_fails(self):
        doc = card()
        del entry_of(doc)["common"]["data_access"]
        entry_of(doc)["assertions"] = [
            a for a in entry_of(doc)["assertions"] if a["path"] != "/common/data_access"
        ]
        with self.assertRaises(MetadataError):
            validate(doc)

    def test_data_public_with_null_data_access_fails(self):
        doc = card()
        entry_of(doc)["common"]["data_access"] = None
        with self.assertRaises(MetadataError):
            validate(doc)

    def test_key_that_is_not_a_string_fails(self):
        rejects(
            self,
            card(),
            lambda d: entry_of(d)["subjects"].update({1: "x"}),
            lambda d: entry_of(d).update({"reliability": {2: {"x": 1}}}),
            lambda d: entry_of(d)["common"]["data_access"].update({3: "public"}),
            lambda d: entry_of(d).update({4: {}}),
            lambda d: d["benchmarks"].update({5: entry_of(card())}),
        )

    def test_sources_use_the_model_rules(self):
        rejects(
            self,
            card(),
            lambda d: entry_of(d)["sources"].update(code={"kind": "code", "url": "https://x.org"}),
            lambda d: entry_of(d)["sources"].update(x={"kind": "other", "url": "http://x.org"}),
            lambda d: entry_of(d)["sources"].update(x={"kind": "other", "url": "https://doi.org/1"}),
            lambda d: entry_of(d)["sources"].update(x={"kind": "paper"}),
            lambda d: entry_of(d)["sources"].update(x={"kind": "other", "url": "https://x.org", "line": 3}),
        )

    def test_assertions_use_the_model_rules_with_note(self):
        rejects(
            self,
            card(),
            lambda d: entry_of(d)["assertions"].append({"path": "/common", "status": "probable"}),
            lambda d: entry_of(d)["assertions"].append({"path": "/subjects/sex", "status": "high"}),
            lambda d: entry_of(d)["assertions"].append(
                {"path": "/subjects/sex", "status": "probable", "sources": ["missing"]}
            ),
            # a companion is not a path
            lambda d: entry_of(d)["assertions"].append(
                {"path": "/recording/number_of_neurons_or_sites_unit", "status": "probable"}
            ),
            # a path of the other template
            lambda d: entry_of(d)["assertions"].append({"path": "/image_level", "status": "probable"}),
            lambda d: entry_of(d)["assertions"].append(
                {"path": "/subjects/sex", "status": "probable", "note": 3}
            ),
            lambda d: entry_of(d)["assertions"].append(
                {"path": "/subjects/sex", "status": "probable", "note": "x" * 4001}
            ),
            lambda d: entry_of(d)["assertions"].append(
                {"path": "/subjects/sex", "status": "probable", "agreement": "3/3"}
            ),
        )
        doc = card()
        entry_of(doc)["assertions"].append(
            {"path": "/reliability/ceiling", "status": "probable", "note": "A section note."}
        )
        validate(doc)

    def test_score_identifier(self):
        doc = card()
        doc["benchmarks"]["Other.V4-pls"] = deepcopy(entry_of(doc))
        entry_of(doc)["score_identifier"] = "Example.IT.public-pls"
        validate(doc)
        rejects(
            self,
            doc,
            lambda d: d["benchmarks"]["Other.V4-pls"].update(score_identifier="example.it.PUBLIC-pls"),
            lambda d: d["benchmarks"]["Other.V4-pls"].update(score_identifier="example.it-pls"),
            lambda d: entry_of(d).update(score_identifier="Other.V4-pls"),
            lambda d: entry_of(d).update(score_identifier=""),
            lambda d: entry_of(d).update(score_identifier=5),
        )


class MinimumRecordTests(unittest.TestCase):
    def test_minimum_record_validates_and_has_no_card(self):
        row = benchmarks.to_tables(minimum_record())["benchmarks"][0]
        self.assertFalse(row["has_card"])
        self.assertEqual(row["summary"], "")
        self.assertIsNone(row["card_version"])
        self.assertIsNone(row["overall_confidence"])
        self.assertEqual(row["tasks"], [])
        self.assertEqual(row["brain_region"], "v1")
        self.assertEqual(row["stimulus_count"], 1152)
        self.assertEqual(row["data_public"], "yes")
        self.assertEqual(row["recorded_data_access"], "not_stated")
        self.assertIsNone(row["species"])

    def test_a_value_outside_the_filter_paths_makes_a_card(self):
        doc = minimum_record()
        entry_of(doc)["subjects"] = {"sex": "All male"}
        self.assertTrue(benchmarks.to_tables(doc)["benchmarks"][0]["has_card"])


class PolicyTests(unittest.TestCase):
    def test_section_assertion_with_field_override(self):
        entry = entry_of(card())
        self.assertTrue(is_verified(entry, "/subjects/species"))
        self.assertFalse(is_verified(entry, "/subjects/age"))
        assertions, sources = evidence(entry, "/subjects/age")
        self.assertEqual([a["path"] for a in assertions], ["/subjects", "/subjects/age"])
        self.assertEqual(set(sources), {"dataset_paper"})
        assertions, sources = evidence(entry, "/recording/number_of_neurons_or_sites")
        self.assertEqual([a["path"] for a in assertions], ["/recording"])
        self.assertEqual(set(sources), {"benchmark_code"})

    def test_is_locked(self):
        entry = entry_of(card())
        # a value under a verified section
        self.assertTrue(benchmarks.is_locked(entry, "/subjects/species"))
        # an absent key and a null with no description under a verified section
        self.assertFalse(benchmarks.is_locked(entry, "/subjects/sex"))
        entry["subjects"]["sex"] = None
        self.assertFalse(benchmarks.is_locked(entry, "/subjects/sex"))
        # the same path with a verified assertion of its own
        entry["assertions"].append({"path": "/subjects/sex", "status": "verified", "sources": []})
        self.assertTrue(benchmarks.is_locked(entry, "/subjects/sex"))
        # a null number with a description under a verified section
        self.assertTrue(benchmarks.is_locked(entry, "/stimulus_presentation/visual_degrees"))
        # a field override with a lower status, and a fixed path
        self.assertFalse(benchmarks.is_locked(entry, "/subjects/age"))
        self.assertTrue(benchmarks.is_locked(entry, "/common/data_access"))
        self.assertFalse(benchmarks.is_locked(entry, "/recording/number_of_neurons_or_sites"))


class TablesTests(unittest.TestCase):
    def test_null_number_with_description_is_stated(self):
        row = benchmarks.to_tables(card())["benchmarks"][0]
        field = row["fields"]["/stimulus_presentation/visual_degrees"]
        self.assertIsNone(field["value"])
        self.assertEqual(field["missing"], "stated")
        self.assertEqual(field["description"], "6-8 deg")
        self.assertEqual(field["status"], "verified")

    def test_access_status_from_the_data_access_assertion(self):
        row = benchmarks.to_tables(card())["benchmarks"][0]
        field = row["fields"]["/common/data_public"]
        self.assertEqual(field["value"], "no")
        self.assertEqual(field["status"], "verified")
        self.assertEqual(field["access"]["recorded_data"], "private")
        self.assertEqual(field["access_status"], "probable")

    def test_row_shape(self):
        row = benchmarks.to_tables(card())["benchmarks"][0]
        self.assertEqual(
            set(row),
            {
                "domain", "identifier", "score_identifier", "template", "dataset",
                "card_version", "summary", "overall_confidence", "has_card",
                "data_public", "recorded_data_access", "stimulus_access",
                "brainscore_access", "species", "brain_region", "tasks",
                "stimulus_count", "recording_sites", "fields",
            },
        )
        self.assertEqual(row["recording_sites"], "168 units")
        age = row["fields"]["/subjects/age"]
        self.assertEqual(age["missing"], "not_stated")
        self.assertEqual(age["status"], "undocumented")
        self.assertEqual(age["note"], "Dissent: one answer gives adult.")
        self.assertEqual([s["name"] for s in age["sources"]], ["dataset_paper"])
        self.assertEqual(age["sources"][0]["url"], "https://doi.org/10.1/x")
        self.assertNotIn("/subjects/sex", row["fields"])

    def test_missing_values_give_null_columns(self):
        doc = card()
        entry_of(doc)["subjects"]["species"] = "Not stated"
        entry_of(doc)["recording"]["number_of_neurons_or_sites"] = "N/A"
        row = benchmarks.to_tables(doc)["benchmarks"][0]
        self.assertIsNone(row["species"])
        self.assertIsNone(row["recording_sites"])
        self.assertEqual(row["fields"]["/subjects/species"]["value"], "Not stated")

    def test_missing(self):
        self.assertEqual(benchmarks.missing(None), "not_stated")
        self.assertEqual(benchmarks.missing(None, True), "stated")
        self.assertEqual(benchmarks.missing("Not stated (adult)"), "not_stated")
        self.assertEqual(benchmarks.missing("N/A"), "not_applicable")
        self.assertEqual(benchmarks.missing("Runtime only; x"), "runtime_only")
        self.assertEqual(benchmarks.missing("Not statedx"), "stated")
        self.assertEqual(benchmarks.missing(0), "stated")


if __name__ == "__main__":
    unittest.main()
