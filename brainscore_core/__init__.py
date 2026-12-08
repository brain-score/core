from .metrics import Metric, Score
from .benchmarks import Benchmark
from .contract import (
    TaskContext,
    Subject,
)
from .events import (
    Selection,
    Perturbation,
    StateChange,
    PerturbationApplied,
)
from .compatibility import (
    CompatibilityError, CompatibilityWarning, ExecutionNotFeasibleError, check_compatibility,
)
from .memory import MemoryError, check_memory
from . import io_catalog
from .io_catalog import CatalogEntry
from . import environment_check

__all__ = [
    'Metric', 'Score', 'Benchmark', 'TaskContext', 'Subject', 'Selection', 'Perturbation', 'StateChange',
    'PerturbationApplied', 'CompatibilityError', 'CompatibilityWarning', 'ExecutionNotFeasibleError',
    'check_compatibility', 'MemoryError', 'check_memory',
    'io_catalog', 'CatalogEntry',
]

# Warn about dependency drift before scoring.
environment_check.warn_on_drift()
