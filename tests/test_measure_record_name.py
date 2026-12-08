"""The context variable of the score's record keeps its name: two unified callers run work outside the record
(the layer-width probe of ``VoxelBenchmark``, by this name; the grid game calibration, in an empty context) with
no public name for it (owner, 2026-12-07, Q4: a stated limit at the callers and this test)."""


def test_the_record_of_a_score_is_found_by_the_name_measure_record():
    from brainscore_core._evaluation.measures import _active
    assert _active.name == 'measure_record'
