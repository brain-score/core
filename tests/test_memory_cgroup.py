"""The available host memory is bounded by the memory limit of the process's control group (v1 and v2)."""
import logging
from pathlib import Path

import psutil
import pytest

from brainscore_core import memory

LIMIT = 2 * 2 ** 20          # 2 MiB: below the free memory of any test machine


def _tree(tmp_path, monkeypatch, cgroup_line, files):
    proc = tmp_path / 'cgroup'
    proc.write_text(cgroup_line + '\n')
    root = tmp_path / 'sys'
    for relative, text in files.items():
        (root / relative).parent.mkdir(parents=True, exist_ok=True)
        (root / relative).write_text(text)
    monkeypatch.setattr(memory, '_PROC_CGROUP', proc)
    monkeypatch.setattr(memory, '_CGROUP_ROOT', root)


def test_a_v2_limit_bounds_the_available_memory(tmp_path, monkeypatch):
    _tree(tmp_path, monkeypatch, '0::/job', {'job/memory.max': str(LIMIT), 'job/memory.current': str(2 ** 20),
                                              'job/memory.stat': f'anon 1\ninactive_file {2 ** 19}\n'})
    assert memory.get_host_available_memory() == LIMIT - (2 ** 20 - 2 ** 19)


def test_a_v2_limit_at_the_root_of_a_container_counts(tmp_path, monkeypatch):
    # In a container /proc/self/cgroup names the host's path, which is not under the container's mount.
    _tree(tmp_path, monkeypatch, '0::/kubepods/pod1/abc', {'memory.max': str(LIMIT), 'memory.current': '0'})
    assert memory.get_host_available_memory() == LIMIT


def test_a_v1_limit_bounds_the_available_memory(tmp_path, monkeypatch):
    _tree(tmp_path, monkeypatch, '9:memory:/docker/abc\n4:cpu,cpuacct:/docker/abc',
          {'memory/docker/abc/memory.limit_in_bytes': str(LIMIT),
           'memory/docker/abc/memory.usage_in_bytes': str(2 ** 20),
           'memory/docker/abc/memory.stat': 'total_inactive_file 0\n'})
    assert memory.get_host_available_memory() == LIMIT - 2 ** 20


@pytest.mark.parametrize('cgroup_line, files', [
    ('0::/job', {'job/memory.max': 'max', 'job/memory.current': '5'}),                    # v2, no limit
    ('9:memory:/', {'memory/memory.limit_in_bytes': str(2 ** 63 - 4096),                  # v1, no limit
                    'memory/memory.usage_in_bytes': '5'}),
    ('0::/job', {}),                                                                       # no file to read
])
def test_no_limit_leaves_the_host_available_memory(tmp_path, monkeypatch, cgroup_line, files):
    _tree(tmp_path, monkeypatch, cgroup_line, files)
    assert memory._cgroup_available() is None


def test_no_control_group_file_leaves_the_host_available_memory(monkeypatch, tmp_path):
    monkeypatch.setattr(memory, '_PROC_CGROUP', tmp_path / 'absent')
    assert memory._cgroup_available() is None
    available = memory.get_host_available_memory()
    assert abs(available - psutil.virtual_memory().available) < 2 ** 30      # the host's, as before


def test_a_limit_on_an_ancestor_group_counts(tmp_path, monkeypatch):
    # The job's own group has no limit; its parent has one, and the grandparent a larger one.
    _tree(tmp_path, monkeypatch, '0::/batch/job', {
        'batch/job/memory.max': 'max', 'batch/job/memory.current': str(2 ** 20),
        'batch/memory.max': str(LIMIT), 'batch/memory.current': str(2 ** 20),
        'memory.max': str(4 * LIMIT), 'memory.current': str(2 ** 20)})
    assert memory._cgroup_limit() == (LIMIT - 2 ** 20, LIMIT, 2 ** 20)
    assert memory.get_host_available_memory() == LIMIT - 2 ** 20


def _refusal_and_estimate(monkeypatch, caplog, group):
    from unittest.mock import patch
    from tests.test_memory import FakeBenchmark, FakeModel, _mock_memory
    monkeypatch.setattr(memory, '_cgroup_limit', lambda: group)
    with caplog.at_level(logging.INFO, logger='brainscore_core.memory'), \
            patch('brainscore_core.memory.get_host_available_memory', return_value=300_000_000), \
            _mock_memory(500_000_000, 700_000_000), pytest.raises(memory.MemoryError) as refusal:
        memory.check_memory(FakeModel(n_features=20000), FakeBenchmark(identifier='test-ridge', n_stimuli=1000))
    with caplog.at_level(logging.INFO, logger='brainscore_core.memory'), \
            patch('brainscore_core.memory.get_host_available_memory', return_value=300_000_000), \
            _mock_memory(100, 200):
        memory.check_memory(FakeModel(), FakeBenchmark(n_stimuli=10))
    estimate = next(r.getMessage() for r in caplog.records if r.getMessage().startswith('Memory estimate'))
    return str(refusal.value), estimate


def test_the_messages_say_when_the_control_group_limits_the_memory(monkeypatch, caplog):
    refusal, estimate = _refusal_and_estimate(monkeypatch, caplog, (300_000_000, 1_000_000_000, 700_000_000))
    said = 'The control group of this process limits it: limit 1.0 GB, working set 0.7 GB, room 0.3 GB'
    assert said in refusal and said in estimate


def test_the_messages_are_as_before_with_no_limit(monkeypatch, caplog):
    refusal, estimate = _refusal_and_estimate(monkeypatch, caplog, None)
    assert 'Available host RAM: 0.8 GB. This DECLARED-grounded estimate' in refusal or \
        'Available host RAM: 0.8 GB. This APPROXIMATE estimate' in refusal
    assert 'control group' not in refusal and 'control group' not in estimate
    assert 'utilization). ' in estimate


def test_the_available_memory_without_cuda_counts_the_control_group_limit(tmp_path, monkeypatch):
    try:
        import torch
        monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    except ImportError:
        pass
    _tree(tmp_path, monkeypatch, '0::/job', {'job/memory.max': str(LIMIT), 'job/memory.current': str(2 ** 20)})
    assert memory.get_available_memory() == memory.get_host_available_memory() == LIMIT - 2 ** 20
