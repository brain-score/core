"""Data-only metadata contract shared by the website and domain repositories.

Included in the core distribution; importing it does not load scoring modules.
Model rules are in ``contract``, ``policy`` and ``storage``; benchmark rules are
in ``benchmarks`` (``benchmarks.FIELD_SPECS``, ``PATH_SETS``, ``COMPANIONS``,
``FILTER_PATHS``, ``FIXED_PATHS``, ``validate``, ``is_locked``, ``missing``,
``to_tables``). ``load`` and ``validate`` accept both document kinds.
"""

from .contract import (
    FIELD_SPECS,
    LIST_PATHS,
    MetadataError,
    load,
    validate,
    dump,
    validate_sources,
    validate_assertions,
)
from .policy import editability, protected_changes, verified_changes
from .vocabularies import (
    DATASETS,
    LICENSES,
    OTHER,
    vocabulary_warnings,
    BENCHMARK_TOKENS,
    TASK_WORDS,
    benchmark_warnings,
)
from . import benchmarks

__all__ = [
    "FIELD_SPECS",
    "LIST_PATHS",
    "MetadataError",
    "load",
    "validate",
    "dump",
    "validate_sources",
    "validate_assertions",
    "editability",
    "protected_changes",
    "verified_changes",
    "DATASETS",
    "LICENSES",
    "OTHER",
    "vocabulary_warnings",
    "BENCHMARK_TOKENS",
    "TASK_WORDS",
    "benchmark_warnings",
    "benchmarks",
]
