"""Canonical vocabularies for schema 2.0 metadata.

Models: datasets and licenses. Benchmarks: the tokens of each controlled path
and the task words.

Unlisted values produce warnings, never validation errors, so existing plugin
metadata keeps loading. Use ``other`` with free text (dataset ``name``, or
``other: <text>`` for a license) when nothing listed fits.
"""

from .contract import get_path

OTHER = "other"
DATASET_PATHS = (
    "/data/training_datasets",
    "/eval/test_datasets",
    "/eval/validation_datasets",
)

# Aliases are identifiers already present in published metadata.
DATASETS = {
    "brain-score-benchmarks": {
        "name": "Brain-Score benchmark stimulus sets",
        "aliases": (
            "brain-score-benchmark-stimuli-sets-free",
            "brain-score-neural-behavioral-benchmark",
        ),
    },
    "geirhos-cue-conflict": {
        "name": "Geirhos cue-conflict stimuli",
        "aliases": (),
    },
    "ilsvrc-2010": {
        "name": "ImageNet LSVRC-2010",
        "aliases": (
            "imagenet-lsvrc-2010",
        ),
    },
    "imagenet-12k": {
        "name": "ImageNet-12k (timm 11,821-class subset)",
        "aliases": (
            "imagenet-12k-11-821-class-subset",
            "imagenet-12k-11-821-classes",
        ),
    },
    "imagenet-1k": {
        "name": "ImageNet-1k (ILSVRC-2012)",
        "aliases": (
            "imagenet-1k-1001-class-tf-slim-style-tr",
            "imagenet-1k-assumed-standard-classific",
            "imagenet-1k-full-per-scaling-law-study",
            "imagenet-1k-ilsvrc2012-full-training",
            "imagenet-1k-madrylab-robustness-library",
            "imagenet-1k-madrylab-style-adversarial",
            "imagenet-1k-only",
            "imagenet-1k-only-ilsvrc-2012-1000-clas",
            "imagenet-1k-only-no-separate-pretrainin",
            "imagenet-1k-original-tf-pnasnet-trainin",
            "imagenet-1k-standard-validation-split",
            "imagenet-1k-trained-directly",
            "imagenet-1k-val",
            "imagenet-1k-val-top-1-87-29-top-5-98",
            "imagenet-1k-val-top-1-87-86-top-5-98",
            "imagenet-1k-val-top-1-87-90-top-5-98",
            "imagenet-1k-val-top-1-88-16-top-5-98",
            "imagenet-1k-val-top-1-88-26-top-5-98",
            "imagenet-1k-validation-set",
            "imagenet-1k-validation-set-50k-images",
            "imagenet-1k-validation-set-presumed",
            "imagenet-1k-validation-set-presumed-st",
            "imagenet-1k-validation-set-same-split",
            "imagenet-1k-validation-set-same-split-u",
            "imagenet-1k-validatioon-set",
            "imagenet-1k-via-torchvision-imagenet1k",
            "imagenet-1k-via-torchvision-pretrained",
            "imagenet-ilsvrc-2012",
            "imagenet-ilsvrc-2012-validation-set",
            "imagenet-ilsvrc-full-training-set",
            "imagenet-ilsvrc2012",
            "imagenet-large-scale-visual-recognition",
            "imagenet-validation-set",
            "imagenet-validation-set-used-for-robust",
            "imagenet-validation-set-used-in-the-sou",
        ),
    },
    "imagenet-21k": {
        "name": "ImageNet-21k (also called ImageNet-22k)",
        "aliases": (
            "imagenet-22k",
        ),
    },
    "imagenet-a": {
        "name": "ImageNet-A",
        "aliases": (),
    },
    "imagenet-c": {
        "name": "ImageNet-C",
        "aliases": (),
    },
    "instagram-940m": {
        "name": "Instagram 940M hashtag images",
        "aliases": (),
    },
    "jft-300m": {
        "name": "JFT-300M",
        "aliases": (),
    },
    "laion-2b": {
        "name": "LAION-2B-en",
        "aliases": (
            "laion-2b-en-2-3b-pairs",
            "laion-2b-english-subset-of-laion-5b-vi",
        ),
    },
    "laion-aesthetic": {
        "name": "LAION-Aesthetic",
        "aliases": (),
    },
    "stylized-imagenet": {
        "name": "Stylized-ImageNet",
        "aliases": (
            "stylized-imagenet-sin-only",
        ),
    },
    "things-eeg2": {
        "name": "THINGS EEG2",
        "aliases": (
            "things-eeg2-held-out-test-set",
            "things-eeg2-held-out-test-set-novel-obj",
        ),
    },
    "wit-400m": {
        "name": "WIT-400M (OpenAI WebImageText)",
        "aliases": (
            "wit-400m-openai",
            "wit-400m-openai-400m-image-text-pairs",
            "wit-400m-openai-s-private-webimagetext",
        ),
    },
}

# SPDX identifiers, https://spdx.org/licenses/
LICENSES = {
    "Apache-2.0": "Apache License 2.0",
    "BSD-2-Clause": "BSD 2-Clause License",
    "BSD-3-Clause": "BSD 3-Clause License",
    "CC-BY-4.0": "Creative Commons Attribution 4.0",
    "CC-BY-NC-4.0": "Creative Commons Attribution Non Commercial 4.0",
    "CC-BY-NC-SA-4.0": "Creative Commons Attribution Non Commercial Share Alike 4.0",
    "GPL-3.0-only": "GNU General Public License v3.0 only",
    "GPL-3.0-or-later": "GNU General Public License v3.0 or later",
    "MIT": "MIT License",
}
LICENSE_ALIASES = {
    "Apache 2.0": "Apache-2.0",
    "CC-BY-NC 4.0": "CC-BY-NC-4.0",
    "GNU GPL 3.0+": "GPL-3.0-or-later",
    "GNU GPL v3+": "GPL-3.0-or-later",
}


def canonical_dataset(value):
    """Return the listed dataset ID for an ID or alias, else None."""
    key = (value or "").strip().lower()
    for identifier, spec in DATASETS.items():
        if key == identifier or key in spec["aliases"]:
            return identifier
    return None


def canonical_license(value):
    """Return the SPDX ID for a listed ID or alias, else None."""
    value = (value or "").strip()
    return value if value in LICENSES else LICENSE_ALIASES.get(value)


def is_other(value):
    return value == OTHER or (value or "").startswith(OTHER + ":")


def vocabulary_warnings(document):
    """List unlisted dataset and license values; never raises for them.

    A benchmark document gets the warnings of ``benchmark_warnings``.
    """
    if "benchmarks" in document:
        return benchmark_warnings(document)
    warnings = []
    for model, entry in document["models"].items():
        for path in DATASET_PATHS:
            for item in get_path(entry, path) or []:
                identifier = item.get("identifier")
                if identifier in DATASETS or identifier == OTHER:
                    continue
                hint = canonical_dataset(identifier)
                warnings.append(
                    f"{model} {path}: dataset {identifier or item['name']!r} is not listed; "
                    + (f"use {hint!r}" if hint else "use a listed ID or 'other'")
                )
        license = get_path(entry, "/legal/license")
        if license is None or license in LICENSES or is_other(license):
            continue
        hint = canonical_license(license)
        warnings.append(
            f"{model} /legal/license: {license!r} is not an SPDX ID from the list; "
            + (f"use {hint!r}" if hint else "use a listed ID or 'other: <text>'")
        )
    return warnings


# Benchmark tokens (design section 2.4). Each vocabulary also accepts ``other``,
# which validates and gives a warning. The language additions are in the same
# set: one vocabulary for each path serves both domains.
BENCHMARK_TOKENS = {
    "/common/benchmark_type": ("neural", "behavioral"),
    "/common/data_public": ("yes", "partial", "no"),
    "/common/data_normalized": ("yes", "no", "unclear"),
    "/common/overall_confidence": ("high", "medium", "low"),
    "/subjects/species": ("human", "macaque"),
    "/subjects/species_of_subject": ("human", "macaque"),
    "/subjects/awake_or_anesthetized": ("awake", "anesthetized"),
    "/subjects/subject_expertise": ("naive",),
    "/recording/brain_region": ("v1", "v2", "v4", "it", "language_network"),
    "/recording/hemisphere": ("both", "left"),
    "/experimental_paradigm/feedback": ("yes", "no", "practice_only"),
    "/reliability/ceiling/correction": (
        "spearman_brown",
        "none",
        "divide_by_sqrt_split_half_r",
        "subject_extrapolation",
    ),
    "/reliability/ceiling/unit_of_reliability": (
        "voxel",
        "vertex",
        "voxel_vertex",
        "unit",
        "animal",
        "subject",
        "subject_pair",
        "trial",
        "triplet",
        "population_distribution",
        "froi",
    ),
    "/evaluation/data_splits/train_test_overlap": ("none", "partial"),
}

# Task words of the leaderboard task filter: the Tag dictionary rows of the two
# task paths in the vision (2026-11-24) and language (2026-11-30) workbooks.
# A word that is not listed gives a warning, never an error.
TASK_WORDS = {
    "/subjects/task_during_recording": (
        "anesthetized",
        "button-press",
        "categorization",
        "comprehension-questions",
        "continuous-recognition",
        "fixation",
        "listening",
        "match-to-sample",
        "oddball-detection",
        "passive-viewing",
        "probe-task",
        "reading",
        "reward",
    ),
    "/experimental_paradigm/paradigm": (
        "2afc",
        "categorization",
        "free-naming",
        "masked",
        "match-to-sample",
        "nafc",
        "no-paper",
        "odd-one-out",
        "self-paced-reading",
        "visual-search",
    ),
}


def benchmark_warnings(document):
    """List the warnings of a validated benchmark document; never raises for them."""
    from .benchmarks import FIELD_SPECS, companion, has_key

    warnings = []
    for identifier, entry in document["benchmarks"].items():
        for path in FIELD_SPECS:
            if not has_key(entry, path):
                continue
            value = get_path(entry, path)
            if path in BENCHMARK_TOKENS and value == OTHER:
                warnings.append(
                    f"{identifier} {path}: 'other' is not a listed word; "
                    "add the word to the vocabulary or explain it in the description"
                )
            if path in TASK_WORDS:
                for word in companion(entry, path, "tags") or []:
                    if word not in TASK_WORDS[path]:
                        warnings.append(
                            f"{identifier} {path}_tags: task word {word!r} is not listed"
                        )
            description = companion(entry, path, "description")
            if (
                value is not None
                and description is not None
                and description.strip() == str(value).strip()
            ):
                warnings.append(
                    f"{identifier} {path}_description: equal to its value; remove it"
                )
        used = {
            ref
            for assertion in entry.get("assertions", [])
            for ref in assertion.get("sources", [])
        }
        for name in entry.get("sources", {}):
            if name not in used:
                warnings.append(
                    f"{identifier} sources: {name!r} is not used by an assertion"
                )
    return warnings
