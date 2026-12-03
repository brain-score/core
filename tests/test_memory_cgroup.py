"""The available host memory is bounded by the memory limit of the process's control group (v1 and v2)."""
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
