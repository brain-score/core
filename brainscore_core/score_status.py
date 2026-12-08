"""The N/A result of ``score()`` for a pair that is not applicable.

A score has four states:

- compatible and scored: the benchmark's actual score;
- compatible but failed: an error; never silently converted to 0;
- not applicable (N/A): the declarations show that the subject cannot take
  part (:func:`~brainscore_core.compatibility.check_compatibility` raises
  :class:`~brainscore_core.compatibility.CompatibilityError`), or, on an old
  benchmark that states no requested output, the subject refuses its task or
  recording before any input of the benchmark reached it (the legacy facade
  raises ``CompatibilityError``). This is known before any compute;
- poor but compatible: the actual score, including a genuine 0.0.

Every ``score()`` entry point (``brainscore``, ``brainscore_vision``,
``brainscore_language``) wraps the declaration check, and the benchmark run when
it received the legacy facade, in ``except CompatibilityError: return na_score(error)``. Any other refusal when the
run starts (a subject that refuses a session after an input, a benchmark's own check) raises
:class:`~brainscore_core.compatibility.ExecutionNotFeasibleError`; it, a
malformed declaration (``ValueError``) and a memory-check failure are errors.
"""

import numpy as np

from brainscore_core.compatibility import CompatibilityError
from brainscore_core.metrics import Score

__all__ = [
    'STATUS_NA', 'na_score',
]


STATUS_NA = "N/A"


def na_score(error: CompatibilityError) -> Score:
    """The N/A result for an incompatible pair: NaN, never zero.

    ``attrs`` carry ``status`` (``'N/A'``), ``reason`` (the error message) and
    ``missing_channels`` (the channels that make the pair N/A, sorted).
    """
    score = Score(np.nan)
    score.attrs["status"] = STATUS_NA
    score.attrs["reason"] = str(error)
    score.attrs["missing_channels"] = sorted(error.channels)
    return score
