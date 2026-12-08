"""The PR check for benchmark metadata (design section 3.5, job C2)."""

import io
import json
import unittest
from contextlib import redirect_stdout
from copy import deepcopy
from unittest.mock import patch
from urllib.error import HTTPError

from brainscore_core.metadata import MetadataError, dump
from brainscore_core.metadata.review import check_pr, main, registered_identifiers
from test_benchmark_contract import card, entry_of, minimum_record

REPOSITORY = "brain-score/vision"
MODELS = "brainscore_vision/models"
BENCHMARKS = "brainscore_vision/benchmarks"
FOLDER = BENCHMARKS + "/example"
V2 = FOLDER + "/metadata.yaml"
V1 = FOLDER + "/metadata.yml"
INIT = FOLDER + "/__init__.py"
LEGACY = "benchmarks:\n  Example.IT-pls:\n    stimulus_set:\n      num_stimuli: 10\n"
REGISTRY = (
    "from brainscore_vision import benchmark_registry\n"
    "benchmark_registry['Example.IT-pls'] = lambda: None\n"
    "benchmark_registry['Marques2020_Ringach2002-circular_variance'] = lambda: None\n"
)
PR = {
    "base": {"repo": {"full_name": REPOSITORY}, "sha": "base"},
    "head": {"repo": {"full_name": "contributor/vision"}, "sha": "head"},
}


def model_document():
    return {"schema_version": "2.0", "domain": "vision", "models": {"example": {}}}


def both():
    """card() and the minimum record in one file."""
    document = card()
    document["benchmarks"].update(minimum_record()["benchmarks"])
    return document


def run(files, base=None, head=None, model_only=False):
    """Run check_pr on a fake GitHub. ``base`` and ``head`` map a path to its text."""
    base, head = base or {}, head or {}

    def fake_content(repository, path, ref):
        files_at = base if ref == "base" else head
        if path not in files_at:
            raise HTTPError(path, 404, "Not Found", None, None)
        return files_at[path]

    roots = MODELS if model_only else [("models", MODELS), ("benchmarks", BENCHMARKS)]
    with (
        patch("brainscore_core.metadata.review.api", return_value=PR),
        patch("brainscore_core.metadata.review.pages", return_value=files),
        patch("brainscore_core.metadata.review.content", side_effect=fake_content),
    ):
        return check_pr(REPOSITORY, 1, "vision", roots)


class RegistryTests(unittest.TestCase):
    def test_added_key_that_is_registered_passes(self):
        after = both()
        findings = run(
            [{"filename": V2, "status": "modified"}],
            base={V2: dump(card())},
            head={V2: dump(after), INIT: REGISTRY},
        )
        self.assertEqual(findings[-1]["status"], "valid")
        self.assertEqual(findings[-1]["benchmarks"], list(after["benchmarks"]))
        self.assertFalse(any("migration" in finding for finding in findings))

    def test_added_key_that_is_not_registered_fails(self):
        registry = REGISTRY.splitlines()[0] + "\n" + REGISTRY.splitlines()[1] + "\n"
        with self.assertRaisesRegex(MetadataError, "Marques2020_Ringach2002"):
            run(
                [{"filename": V2, "status": "modified"}],
                base={V2: dump(card())},
                head={V2: dump(both()), INIT: registry},
            )

    def test_new_file_needs_each_key_registered(self):
        with self.assertRaises(MetadataError):
            run([{"filename": V2, "status": "added"}], head={V2: dump(card())})
        findings = run(
            [{"filename": V2, "status": "added"}],
            head={V2: dump(card()), INIT: REGISTRY},
        )
        self.assertIn("migration", findings[0])
        self.assertEqual(findings[-1]["status"], "valid")

    def test_registry_reads_only_literal_keys(self):
        code = (
            "benchmark_registry['A'] = x\n"
            "benchmark_registry[name] = y\n"
            "benchmark_registry[f'B{1}'] = z\n"
            "other_registry['C'] = w\n"
            "registry = benchmark_registry\n"
        )
        self.assertEqual(registered_identifiers(code), {"A"})
        with self.assertRaises(MetadataError):
            registered_identifiers("benchmark_registry[")

    def test_removed_key_passes_without_registry(self):
        findings = run(
            [{"filename": V2, "status": "modified"}],
            base={V2: dump(both())},
            head={V2: dump(card())},
        )
        self.assertEqual(findings[-1]["status"], "valid")
        self.assertFalse(any("removed_benchmark" in finding for finding in findings))


class ProtectedChangeTests(unittest.TestCase):
    def test_protected_change_is_a_finding(self):
        after = card()
        entry_of(after)["subjects"]["number_of_subjects"] = 3
        findings = run(
            [{"filename": V2, "status": "modified"}],
            base={V2: dump(card())},
            head={V2: dump(after)},
        )
        self.assertEqual(
            findings[0],
            {
                "path": V2,
                "benchmark": "Example.IT-pls",
                "protected_fields": ["/subjects/number_of_subjects"],
            },
        )
        self.assertEqual(findings[-1]["status"], "valid")

    def test_undocumented_change_is_not_a_finding(self):
        after = card()
        entry_of(after)["subjects"]["age"] = "5-8 years"
        findings = run(
            [{"filename": V2, "status": "modified"}],
            base={V2: dump(card())},
            head={V2: dump(after)},
        )
        self.assertEqual(findings, [{"path": V2, "benchmarks": ["Example.IT-pls"], "status": "valid"}])

    def test_added_entry_with_verified_fields_in_a_v2_file_is_a_finding(self):
        before = minimum_record()
        findings = run(
            [{"filename": V2, "status": "modified"}],
            base={V2: dump(before)},
            head={V2: dump(both()), INIT: REGISTRY},
        )
        certified = [finding for finding in findings if "self_certified" in finding]
        self.assertEqual(len(certified), 1)
        self.assertEqual(certified[0]["benchmark"], "Example.IT-pls")
        self.assertIn("/subjects/species", certified[0]["self_certified"])
        self.assertNotIn("/subjects/age", certified[0]["self_certified"])
        self.assertEqual(findings[-1]["status"], "valid")

    def test_entries_of_a_new_file_with_verified_fields_give_a_count(self):
        findings = run(
            [{"filename": V2, "status": "added"}],
            head={V2: dump(both()), INIT: REGISTRY},
        )
        expected = len(run(
            [{"filename": V2, "status": "modified"}],
            base={V2: dump(minimum_record())},
            head={V2: dump(both()), INIT: REGISTRY},
        )[0]["self_certified"])
        counted = [finding for finding in findings if "self_certified_count" in finding]
        self.assertEqual(
            counted,
            [{"path": V2, "benchmark": "Example.IT-pls", "self_certified_count": expected}],
        )
        self.assertFalse(any("self_certified" in finding for finding in findings))
        self.assertEqual(findings[-1]["status"], "valid")

    def test_removed_entry_with_a_verified_field_is_a_finding(self):
        after = minimum_record()
        findings = run(
            [{"filename": V2, "status": "modified"}],
            base={V2: dump(both())},
            head={V2: dump(after)},
        )
        removed = [finding for finding in findings if "removed_benchmark" in finding]
        self.assertEqual(len(removed), 1)
        self.assertEqual(removed[0]["benchmark"], "Example.IT-pls")
        self.assertIn("/subjects/species", removed[0]["removed_benchmark"])


class FileRuleTests(unittest.TestCase):
    def test_deleted_legacy_file_passes(self):
        findings = run([{"filename": V1, "status": "removed"}], base={V1: LEGACY})
        self.assertEqual(findings, [{"path": V1, "legacy_removed": "a legacy file may be deleted"}])

    def test_legacy_yml_replaced_by_v2_yaml_passes(self):
        findings = run(
            [{"filename": V1, "status": "removed"}, {"filename": V2, "status": "added"}],
            base={V1: LEGACY},
            head={V2: dump(card()), INIT: REGISTRY},
        )
        self.assertIn("legacy_removed", findings[0])
        self.assertIn("migration", findings[1])
        self.assertEqual(findings[-1]["status"], "valid")

    def test_legacy_yml_renamed_to_v2_yaml_passes(self):
        findings = run(
            [{"filename": V2, "previous_filename": V1, "status": "renamed"}],
            base={V1: LEGACY},
            head={V2: dump(card()), INIT: REGISTRY},
        )
        self.assertEqual(findings[0], {"path": V1, "legacy_removed": "renamed to " + V2})
        self.assertIn("migration", findings[1])
        self.assertEqual(findings[-1]["status"], "valid")

    def test_legacy_file_renamed_to_another_folder_fails(self):
        other = BENCHMARKS + "/other"
        with self.assertRaisesRegex(MetadataError, "own folder"):
            run(
                [{"filename": other + "/metadata.yaml", "previous_filename": V1, "status": "renamed"}],
                base={V1: LEGACY},
                head={other + "/metadata.yaml": dump(card()), other + "/__init__.py": REGISTRY},
            )

    def test_unreadable_registration_names_the_init_file(self):
        def invalid(repository, path, ref):
            if path == INIT:
                raise MetadataError("Invalid metadata file")
            return dump(card())

        with (
            patch("brainscore_core.metadata.review.api", return_value=PR),
            patch("brainscore_core.metadata.review.pages", return_value=[{"filename": V2, "status": "added"}]),
            patch("brainscore_core.metadata.review.content", side_effect=invalid),
        ):
            with self.assertRaisesRegex(MetadataError, INIT):
                check_pr(REPOSITORY, 1, "vision", [("models", MODELS), ("benchmarks", BENCHMARKS)])

    def test_deleted_v2_file_fails(self):
        with self.assertRaisesRegex(MetadataError, "cannot be removed"):
            run([{"filename": V2, "status": "removed"}], base={V2: dump(card())})

    def test_renamed_v2_file_fails(self):
        with self.assertRaises(MetadataError):
            run(
                [{"filename": V1, "previous_filename": V2, "status": "renamed"}],
                base={V2: dump(card())},
                head={V1: dump(card())},
            )

    def test_downgrade_fails(self):
        with self.assertRaisesRegex(MetadataError, "downgraded"):
            run(
                [{"filename": V2, "status": "modified"}],
                base={V2: dump(card())},
                head={V2: LEGACY},
            )

    def test_file_one_folder_below_the_root(self):
        deep = FOLDER + "/benchmarks/metadata.yaml"
        with self.assertRaises(MetadataError):
            run([{"filename": deep, "status": "added"}], head={deep: dump(card())})

    def test_legacy_edit_is_skipped(self):
        self.assertEqual(
            run([{"filename": V1, "status": "modified"}], base={V1: LEGACY}, head={V1: LEGACY}),
            [],
        )

    def test_warnings_are_a_finding(self):
        after = card()
        entry_of(after)["subjects"]["species"] = "other"
        findings = run(
            [{"filename": V2, "status": "modified"}],
            base={V2: dump(card())},
            head={V2: dump(after)},
        )
        self.assertTrue(any("vocabulary_warnings" in finding for finding in findings))


class KindTests(unittest.TestCase):
    def test_benchmark_document_below_the_model_root_fails(self):
        path = MODELS + "/example/metadata.yaml"
        for model_only in (True, False):
            with self.subTest(model_only=model_only):
                with self.assertRaisesRegex(MetadataError, "benchmark root"):
                    run([{"filename": path, "status": "added"}], head={path: dump(card())}, model_only=model_only)

    def test_model_document_below_the_benchmark_root_fails(self):
        with self.assertRaisesRegex(MetadataError, "model root"):
            run([{"filename": V2, "status": "added"}], head={V2: dump(model_document())})

    def test_document_kind_cannot_change(self):
        with self.assertRaisesRegex(MetadataError, "document kind"):
            run(
                [{"filename": V2, "status": "modified"}],
                base={V2: dump(model_document())},
                head={V2: dump(card()), INIT: REGISTRY},
            )

    def test_benchmark_files_are_ignored_without_a_benchmark_root(self):
        self.assertEqual(
            run([{"filename": V2, "status": "removed"}], base={V2: dump(card())}, model_only=True),
            [],
        )


class ModelRootOnlyTests(unittest.TestCase):
    """A call with only the model root gives the findings of core bad94d8.

    The expected values are the results of check_pr at bad94d8 for the cases of
    test_review_regressions.py and test_metadata.py.
    """

    def model(self, parameter_count=10, kind="paper"):
        return {"schema_version": "2.0", "domain": "vision", "models": {"example": {
            "model": {"parameter_count": parameter_count},
            "sources": {"paper": {"kind": kind, "url": "https://example.org/paper"}},
            "assertions": [{"path": "/model/parameter_count", "status": "probable", "sources": ["paper"]}],
        }}}

    def test_new_v2_file(self):
        path = MODELS + "/example/metadata.yaml"
        findings = run([{"filename": path, "status": "added"}], head={path: dump(model_document())}, model_only=True)
        self.assertEqual(findings, [
            {"path": path, "migration": "initial v2 publication requires a merged PR"},
            {"path": path, "models": ["example"], "status": "valid"},
        ])

    def test_protected_change(self):
        path = MODELS + "/example/metadata.yaml"
        findings = run(
            [{"filename": path, "status": "modified"}],
            base={path: dump(self.model())},
            head={path: dump(self.model(20))},
            model_only=True,
        )
        self.assertEqual(findings, [
            {"path": path, "model": "example", "protected_fields": ["/model/parameter_count"]},
            {"path": path, "models": ["example"], "status": "valid"},
        ])

    def test_rejections(self):
        path = MODELS + "/example/metadata.yaml"
        for files, base, head in (
            ([{"filename": path, "status": "modified"}], {path: dump(model_document())}, {path: "models: {}"}),
            ([{"filename": "elsewhere/metadata.yaml", "previous_filename": path, "status": "renamed"}], {}, {}),
            ([{"filename": path, "status": "removed"}], {path: "models: {}\n"}, {}),
            ([{"filename": MODELS + "/a/b/metadata.yaml", "status": "added"}], {}, {}),
            ([{"filename": path, "status": "modified"}], {path: dump(model_document())},
             {path: dump({"schema_version": "2.0", "domain": "vision", "models": {"other": {}}})}),
        ):
            with self.subTest(files=files), self.assertRaises(MetadataError):
                run(files, base=base, head=head, model_only=True)

    def test_legacy_conversion_and_legacy_edit(self):
        path = MODELS + "/example/metadata.yml"
        self.assertEqual(
            run([{"filename": path, "status": "modified"}], base={path: "models: {}\n"}, head={path: "models: {}\n"}, model_only=True),
            [],
        )
        findings = run(
            [{"filename": path, "status": "modified"}],
            base={path: "models: {}\n"},
            head={path: dump(model_document())},
            model_only=True,
        )
        self.assertEqual(findings[0], {"path": path, "migration": "legacy-to-v2 conversion requires a merged PR"})


class CommandLineTests(unittest.TestCase):
    def call(self, *extra):
        argv = ["review", "--repository", REPOSITORY, "--pr", "1", "--domain", "vision",
                "--model-root", MODELS, *extra]
        with patch("sys.argv", argv), patch("brainscore_core.metadata.review.check_pr", return_value=[]) as check:
            with redirect_stdout(io.StringIO()) as out:
                main()
        return check, json.loads(out.getvalue())

    def test_benchmark_root_option(self):
        check, output = self.call("--benchmark-root", BENCHMARKS)
        self.assertEqual(output, [])
        self.assertEqual(check.call_args.kwargs["benchmark_root"], BENCHMARKS)
        check, _ = self.call()
        self.assertIsNone(check.call_args.kwargs["benchmark_root"])
        self.assertEqual(check.call_args.args[3], MODELS)


if __name__ == "__main__":
    unittest.main()
