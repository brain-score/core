"""verified_changes, benchmark warnings and the cli for benchmark documents."""

import subprocess
import sys
import unittest
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

from brainscore_core.metadata import benchmarks, dump, validate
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


class CliTests(unittest.TestCase):
    def run_cli(self, document, base=None):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "metadata.yaml"
            path.write_text(document if isinstance(document, str) else dump(document))
            args = [sys.executable, "-m", "brainscore_core.metadata.cli", str(path), "--domain", "vision"]
            if base is not None:
                (Path(folder) / "base.yaml").write_text(dump(base))
                args += ["--base", str(Path(folder) / "base.yaml")]
            return subprocess.run(args, capture_output=True, text=True)

    def test_benchmark_document(self):
        result = self.run_cli(card())
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Metadata is valid.", result.stdout)

    def test_key_set_may_change_and_protected_changes_fail(self):
        after = card()
        after["benchmarks"].update(minimum_record()["benchmarks"])
        self.assertEqual(self.run_cli(after, base=card()).returncode, 0)
        after = card()
        entry_of(after)["subjects"]["number_of_subjects"] = 3
        result = self.run_cli(after, base=card())
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("/subjects/number_of_subjects", result.stderr)

    def test_document_kind_cannot_change(self):
        model = {"schema_version": "2.0", "domain": "vision", "models": {"m": {}}}
        result = self.run_cli(model, base=card())
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("document kind", result.stderr)

    def test_invalid_benchmark_document(self):
        doc = card()
        entry_of(doc)["common"]["benchmark_type"] = "engineering"
        result = self.run_cli(yaml_dump(doc))
        self.assertNotEqual(result.returncode, 0)


class ExportTests(unittest.TestCase):
    def test_benchmark_names_are_exported(self):
        import brainscore_core.metadata as metadata

        for name in (
            "benchmarks",
            "verified_changes",
            "benchmark_warnings",
            "BENCHMARK_TOKENS",
            "TASK_WORDS",
            "validate_sources",
            "validate_assertions",
        ):
            self.assertIn(name, metadata.__all__)
            self.assertTrue(hasattr(metadata, name), name)
        for name in ("FIELD_SPECS", "PATH_SETS", "COMPANIONS", "FILTER_PATHS",
                     "FIXED_PATHS", "validate", "is_locked", "missing", "to_tables"):
            self.assertTrue(hasattr(metadata.benchmarks, name), name)


def yaml_dump(document):
    import yaml

    return yaml.safe_dump(document, sort_keys=False)


if __name__ == "__main__":
    unittest.main()
