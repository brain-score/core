"""The memory estimate of a plan: the item size of the probed response, the baseline after the probe, and the
benchmark's own arrays (data_bytes, data_peak_bytes, part_copy_bytes)."""
import logging
import re
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from brainscore_core import Subject
from brainscore_core import memory
from brainscore_core.execution_plan import ExecutionPlan
from brainscore_core.session_drivers import drive_neural_session
from brainscore_core.supported_data_standards.brainio.assemblies import NeuroidAssembly
from brainscore_core.supported_data_standards.brainio.stimuli import StimulusSet

ROWS = 10 ** 9                       # images in the plan: the estimate is then in GB
WIDTHS = {'early': 3, 'late': 2}     # two layers, 5 units


class Layered(Subject):
    identifier = 'layered'
    in_channels, out_channels, required_channels = {'vision:image'}, {'neural:cortex'}, set()

    def __init__(self, dtype='float32', on_answer=None, time_bins=0):
        self.dtype, self.on_answer, self.time_bins = dtype, on_answer, time_bins

    def _layer(self, ids, name):
        width = WIDTHS[name]
        layer = NeuroidAssembly(np.zeros((len(ids), width), dtype=self.dtype), dims=['presentation', 'neuroid'],
                                coords={'stimulus_id': ('presentation', ids), 'image': ('presentation', ids),
                                        'neuroid_id': ('neuroid', [f'{name}.{i}' for i in range(width)]),
                                        'layer': ('neuroid', [name] * width)})
        if self.time_bins:      # the time bins as the last axis: (presentation, neuroid, time_bin)
            layer = layer.expand_dims(time_bin=[f'{t}' for t in range(self.time_bins)], axis=2)
        return layer

    def participate(self, session):
        if self.on_answer:
            self.on_answer()

        def runner(stimuli, *_):
            ids = list(stimuli['stimulus_id'])
            if session.layers_per_pass is None:
                return {'neural:cortex': xr.concat([self._layer(ids, n) for n in WIDTHS], dim='neuroid')}
            return {'neural:cortex': iter([(n, self._layer(ids, n)) for n in WIDTHS])}
        drive_neural_session(self, session, channel_runner=runner)

    def reset(self):
        pass


def _stimuli():
    stimuli = StimulusSet(pd.DataFrame({'stimulus_id': ['a'], 'image_path': ['a.png']}))
    stimuli.identifier = 'one'
    return stimuli


def _benchmark(**fields):
    plan = ExecutionPlan(n_extraction_presentations=ROWS, metric_observations=1000, metric_category='ridge',
                         runs_ceiling_metric=False,
                         probe_stimuli=_stimuli(), **fields)
    return SimpleNamespace(identifier='made-up', execution_plan=plan, requested_output_channels={'neural:cortex'})


def _estimate(subject, benchmark, caplog, rss=lambda: 10 ** 9):
    def process(*args, **kwargs):
        mock = MagicMock()
        mock.memory_info.return_value.rss = rss()
        return mock
    with caplog.at_level(logging.INFO, logger='brainscore_core.memory'), \
            patch('brainscore_core.memory.get_host_available_memory', return_value=10 ** 15), \
            patch('psutil.Process', side_effect=process):
        memory.check_memory(subject, benchmark)
    line = next(r.getMessage() for r in reversed(caplog.records) if r.getMessage().startswith('Memory estimate'))
    return float(re.search(r'\]: ([\d.]+) GB peak', line).group(1)), line


def test_a_plan_without_the_new_fields_gives_the_estimate_of_before(caplog):
    peak, line = _estimate(Layered(), _benchmark(), caplog)
    held = ROWS * 5 * 4                                   # float32, as the fixed 4 bytes of before
    metric = memory.estimate_metric_memory(_benchmark(), n_features=5, n_stimuli=1000, category='ridge') * 1.2
    assert peak == round((10 ** 9 + max(1.5 * held, held + metric)) / 1e9, 1)
    assert 'data:' not in line and 'copy of the largest part' not in line and 'reading of the data' not in line


def test_a_smaller_probed_item_size_counts_only_when_the_plan_states_its_copies(caplog):
    _, line = _estimate(Layered(dtype='float16'), _benchmark(part_copy_bytes=8), caplog)
    assert 'held activations: 10.0 GB' in line             # 10^9 x 5 units x 2 bytes: the copies are stated
    _, line = _estimate(Layered(dtype='float16'), _benchmark(), caplog)
    assert 'held activations: 20.0 GB' in line             # no statement: 4 bytes, as before


def test_a_larger_probed_item_size_always_counts(caplog):
    _, line = _estimate(Layered(dtype='float64'), _benchmark(), caplog)
    assert 'held activations: 40.0 GB' in line


@pytest.mark.parametrize('dtype', ['float16', 'float64'])
def test_a_plan_s_own_item_size_is_not_replaced_by_the_probe(caplog, dtype):
    _, line = _estimate(Layered(dtype=dtype), _benchmark(activation_dtype_bytes=12, part_copy_bytes=8), caplog)
    assert 'held activations: 60.0 GB' in line


def test_the_message_says_when_no_width_probe_ran(caplog):
    _, line = _estimate(Layered(), _benchmark(feature_width=5), caplog)
    assert 'no width probe: the width was declared' in line and 'after the width probe' not in line


def test_a_numpy_zero_is_a_count_of_bytes():
    assert ExecutionPlan(n_extraction_presentations=1, data_bytes=np.int64(0)).data_bytes == 0


def test_the_baseline_is_read_after_the_width_probe(caplog):
    state = {'probed': False}
    subject = Layered(on_answer=lambda: state.update(probed=True))
    _, line = _estimate(subject, _benchmark(), caplog, rss=lambda: (3 if state['probed'] else 1) * 10 ** 9)
    assert 'process at the check, after the width probe: 3.0 GB' in line


def test_the_data_of_the_benchmark_is_held_beside_the_response(caplog):
    plain, _ = _estimate(Layered(), _benchmark(), caplog)
    held_data, line = _estimate(Layered(), _benchmark(data_bytes=7 * 10 ** 9), caplog)
    assert held_data == pytest.approx(plain + 7.0) and 'data: 7.0 GB' in line


def test_the_reading_of_the_data_is_a_peak_of_its_own(caplog):
    peak, line = _estimate(Layered(), _benchmark(data_peak_bytes=500 * 10 ** 9), caplog)
    assert peak == 501.0 and 'bottleneck: data' in line


def test_the_copy_of_the_largest_layer_is_counted_with_its_width(caplog):
    peak, line = _estimate(Layered(), _benchmark(part_copy_bytes=8), caplog)
    # the widest layer (3 units) in float64 beside the held response (5 units in float32)
    assert 'copy of the largest part: 24.0 GB' in line and peak == pytest.approx(1 + 20 + 24, abs=0.1)


@pytest.mark.parametrize('fields', [{'data_bytes': -1}, {'data_peak_bytes': 1.5}, {'part_copy_bytes': 0},
                                    {'data_bytes': True}])
def test_the_new_fields_are_counts_of_bytes(fields):
    with pytest.raises(ValueError):
        ExecutionPlan(n_extraction_presentations=1, **fields)


@pytest.mark.parametrize('layers_per_pass, held', [(None, 40.0), (1, 24.0)])
def test_the_held_response_counts_the_time_bins_of_each_neuroid(layers_per_pass, held, caplog):
    # 5 neuroids in 2 layers (the widest 3), 2 time bins as the last axis: 10^9 x neuroids x 2 bins x 4 bytes.
    _, line = _estimate(Layered(time_bins=2), _benchmark(layers_per_pass=layers_per_pass), caplog)
    assert f'held activations: {held} GB' in line


def test_a_declared_width_with_parts_is_the_width_of_one_part_as_a_probe_finds_it(caplog):
    # The widest part (one layer of 3 units) in float32: declared or probed, the same held response.
    _, probed = _estimate(Layered(), _benchmark(layers_per_pass=1), caplog)
    _, declared = _estimate(Layered(), _benchmark(layers_per_pass=1, feature_width=3), caplog)
    assert 'held activations: 12.0 GB' in probed and 'held activations: 12.0 GB' in declared


def test_a_declared_width_skips_the_probe_and_bounds_the_copy_of_the_largest_layer(caplog):
    # The declared width (5) is the whole answer and skips every probe: the subject never takes part, and the
    # float64 copy counts the declared width (an upper bound of the widest layer), not a probed layer.
    def refuse():
        raise AssertionError('a declared width must not probe the subject')
    _, line = _estimate(Layered(on_answer=refuse), _benchmark(part_copy_bytes=8, feature_width=5), caplog)
    assert 'copy of the largest part: 40.0 GB' in line and 'held activations: 20.0 GB' in line
    assert not any('could NOT run' in record.getMessage() for record in caplog.records)


class OneEvent(Subject):
    """A subject that does not split its layers: 12 layers of 40,000 units in one event, parts asked or not."""
    identifier = 'one-event'
    in_channels, out_channels, required_channels = {'vision:image'}, {'neural:cortex'}, set()

    def participate(self, session):
        def runner(stimuli, *_):
            ids = list(stimuli['stimulus_id'])
            layers = np.repeat([f'l{i}' for i in range(12)], 40_000)
            return {'neural:cortex': NeuroidAssembly(
                np.zeros((len(ids), layers.size), dtype='float32'), dims=['presentation', 'neuroid'],
                coords={'stimulus_id': ('presentation', ids), 'neuroid_id': ('neuroid', np.arange(layers.size)),
                        'layer': ('neuroid', layers)})}
        drive_neural_session(self, session, channel_runner=runner)

    def reset(self):
        pass


@pytest.mark.parametrize('layers_per_pass', [None, 1])
def test_the_copy_of_a_subject_that_does_not_split_is_counted_by_its_widest_layer(layers_per_pass):
    # 10^9 rows x one layer of 40,000 units x 8 bytes = 320,000 GB, not the 12 layers (3,840,000 GB).
    with pytest.raises(memory.MemoryError, match=re.escape('copy of the largest part: 320000.0 GB')), \
            patch('psutil.Process', side_effect=lambda *_: MagicMock(**{'memory_info.return_value.rss': 0})):
        memory.check_memory(OneEvent(), _benchmark(part_copy_bytes=8, layers_per_pass=layers_per_pass))


@pytest.mark.parametrize('fit_rows, metric_gb', [(10 ** 6, 16.0), (None, 0.0)])
def test_a_behavioral_plan_that_states_the_rows_of_its_fit_counts_a_readout_fit(fit_rows, metric_gb, caplog):
    # 8 bytes x 1000 features x (2 copies of 10**6 fit rows + 2 labels) = 16.0 GB; no fit rows stated: no fit.
    plan = ExecutionPlan(n_extraction_presentations=10 ** 6, feature_width=1000, metric_observations=fit_rows,
                         metric_category='behavioral', runs_ceiling_metric=False, n_targets=2)
    benchmark = SimpleNamespace(identifier='made-up', execution_plan=plan, requested_output_channels={'neural:IT'})
    _, line = _estimate(Layered(), benchmark, caplog)
    assert float(re.search(r'metric: ([\d.]+) GB', line).group(1)) == metric_gb
