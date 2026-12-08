"""verified_changes, benchmark warnings and the cli for benchmark documents."""

import unittest
from copy import deepcopy

from brainscore_core.metadata import benchmarks, validate
from brainscore_core.metadata.policy import verified_changes
from brainscore_core.metadata.vocabularies import benchmark_warnings, vocabulary_warnings
from test_benchmark_contract import card, entry_of, minimum_record

PATHS = benchmarks.FIELD_SPECS
FIXED = benchmarks.FIXED_PATHS


def changes(before, after):
    return verified_changes(before, after, PATHS, FIXED)


class VerifiedChangesTests(unittest.TestCase):
    def test_change_of_a_verified_field(self):
        before = entry_of(card())
        after = deepcopy(before)
        after["subjects"]["number_of_subjects"] = 3
        self.assertEqual(changes(before, after), ["/subjects/number_of_subjects"])
        after = deepcopy(before)
        after["subjects"]["species_description"] = "Rhesus macaque"
        self.assertEqual(changes(before, after), ["/subjects/species"])

    def test_change_of_evidence_of_a_verified_field(self):
        before = entry_of(card())
        after = deepcopy(before)
        after["assertions"][2]["sources"] = []  # /subjects
        self.assertIn("/subjects/species", changes(before, after))
        self.assertNotIn("/subjects/age", changes(before, after))

    def test_self_certification(self):
        before = entry_of(card())
        after = deepcopy(before)
        after["assertions"][4]["status"] = "verified"  # /recording
        self.assertEqual(changes(before, after), ["/recording/number_of_neurons_or_sites"])
        # a new value under a verified section takes verified: a reviewer decides
        after = deepcopy(before)
        after["subjects"]["sex"] = "All male"
        self.assertEqual(changes(before, after), ["/subjects/sex"])
        # the editor form: a new value with its own probable assertion
        after["assertions"].append({"path": "/subjects/sex", "status": "probable", "sources": []})
        self.assertEqual(changes(before, after), [])

    def test_fixed_path(self):
        before = entry_of(card())
        after = deepcopy(before)
        after["common"]["data_access"]["stimulus_set"] = "restricted"
        self.assertEqual(changes(before, after), ["/common/data_access"])
        after = deepcopy(before)
        after["common"]["dataset"] = "Other2020"
        self.assertEqual(changes(before, after), ["/common/dataset"])

    def test_undocumented_field_with_a_paper_source_is_not_protected(self):
        before = entry_of(card())
        self.assertEqual(before["sources"]["dataset_paper"]["kind"], "paper")
        after = deepcopy(before)
        after["subjects"]["age"] = "5-8 years"
        self.assertEqual(changes(before, after), [])
        after["subjects"]["age_brainscore"] = "adult"
        self.assertEqual(changes(before, after), [])

    def test_removed_key_does_not_fail(self):
        before = entry_of(card())
        after = deepcopy(before)
        del after["subjects"]
        self.assertEqual(changes(before, after), ["/subjects/number_of_subjects", "/subjects/species"])
        after = deepcopy(before)
        del after["subjects"]["age"]
        self.assertEqual(changes(before, after), [])
        # an entry that leaves the file, with and without a verified field
        self.assertIn("/subjects/species", changes(before, None))
        self.assertEqual(changes(entry_of(minimum_record()), None), [])

    def test_no_change(self):
        before = entry_of(card())
        self.assertEqual(changes(before, deepcopy(before)), [])


class WarningTests(unittest.TestCase):
    def test_vocabulary_warnings_dispatch(self):
        self.assertEqual(vocabulary_warnings(validate(card())), [])
        self.assertEqual(benchmark_warnings(validate(minimum_record())), [])

    def test_each_warning(self):
        doc = card()
        entry = entry_of(doc)
        entry["subjects"]["species"] = "other"
        entry["subjects"]["task_during_recording"] = "Passive fixation"
        entry["subjects"]["task_during_recording_tags"] = ["passive-viewing", "eye-tracking"]
        entry["subjects"]["number_of_subjects_description"] = "2"
        entry["sources"]["unused"] = {"kind": "other", "citation": "x"}
        warnings = vocabulary_warnings(validate(doc))
        self.assertEqual(len(warnings), 4, warnings)
        for text in ("'other'", "'eye-tracking'", "number_of_subjects_description", "'unused'"):
            self.assertTrue(any(text in w for w in warnings), text)



if __name__ == "__main__":
    unittest.main()
