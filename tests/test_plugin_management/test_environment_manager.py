import shutil
import subprocess

import pytest

from brainscore_core.plugin_management import environment_manager as em
from brainscore_core.plugin_management.environment_manager import EnvironmentManager, env_backend

requires_conda = pytest.mark.skipif(shutil.which('conda') is None, reason="conda is not installed")


@requires_conda
def test_get_conda_base():
    environment_manager = EnvironmentManager()
    conda_base = environment_manager.get_conda_base()
    assert 'conda' in conda_base


@requires_conda
def test_teardown():
    environment_manager = EnvironmentManager()
    subprocess.run(f"conda create -n {environment_manager.env_name} python=3.8 -y", shell=True)
    assert environment_manager.env_path.is_dir()
    environment_manager.teardown()
    assert not environment_manager.env_path.is_dir()


class TestBackendSelection:
    @pytest.mark.parametrize('backend', ['conda', 'uv'])
    def test_explicit(self, monkeypatch, backend):
        monkeypatch.setenv('BS_ENV_BACKEND', backend)
        assert env_backend() == backend

    def test_explicit_invalid(self, monkeypatch):
        monkeypatch.setenv('BS_ENV_BACKEND', 'virtualenv')
        with pytest.raises(AssertionError):
            env_backend()

    @pytest.mark.parametrize('available, expected', [
        ({'conda', 'uv'}, 'conda'),  # conda keeps precedence, preserving the original behavior
        ({'conda'}, 'conda'),
        ({'uv'}, 'uv'),
    ])
    def test_auto_detect(self, monkeypatch, available, expected):
        monkeypatch.delenv('BS_ENV_BACKEND', raising=False)
        monkeypatch.setattr(em.shutil, 'which', lambda tool: f'/bin/{tool}' if tool in available else None)
        assert env_backend() == expected

    def test_auto_detect_none(self, monkeypatch):
        monkeypatch.delenv('BS_ENV_BACKEND', raising=False)
        monkeypatch.setattr(em.shutil, 'which', lambda tool: None)
        with pytest.raises(RuntimeError):
            env_backend()


class TestUvBackend:
    @pytest.fixture(autouse=True)
    def uv_backend(self, monkeypatch, tmp_path):
        monkeypatch.setenv('BS_ENV_BACKEND', 'uv')
        monkeypatch.setenv('BS_ENVS_DIR', str(tmp_path))
        self.envs_dir = tmp_path

    def test_init_does_not_call_conda(self, monkeypatch):
        def fail(*args, **kwargs):
            raise AssertionError("conda must not be called")
        monkeypatch.setattr(em.subprocess, 'check_output', fail)
        environment_manager = EnvironmentManager()
        assert environment_manager.envs_dir == self.envs_dir

    def test_env_path_follows_env_name(self):
        environment_manager = EnvironmentManager()
        environment_manager.env_name = 'renamed_by_subclass'
        assert environment_manager.env_path == self.envs_dir / 'renamed_by_subclass'

    def test_run_in_env_passes_backend_and_env_path(self, monkeypatch):
        calls = []
        monkeypatch.setattr(em.subprocess, 'run', lambda *args, **kwargs: calls.append((args, kwargs)))
        environment_manager = EnvironmentManager()
        environment_manager.run_in_env('echo hello')
        (args, kwargs), = calls
        assert args == ('echo hello',)
        assert kwargs['env']['BS_ENV_BACKEND'] == 'uv'
        assert kwargs['env']['BS_ENV_PATH'] == str(environment_manager.env_path)

    def test_teardown(self):
        environment_manager = EnvironmentManager()
        environment_manager.env_path.mkdir()
        (environment_manager.env_path / 'pyvenv.cfg').touch()
        (environment_manager.env_path / em.ENV_MARKERS['uv']).touch()  # created by brainscore
        completed_process = environment_manager.teardown()
        assert completed_process.returncode == 0
        assert not environment_manager.env_path.exists()

    def test_teardown_missing_env(self):
        environment_manager = EnvironmentManager()
        assert environment_manager.teardown().returncode == 0


class TestCondaBackendLazy:
    def test_init_does_not_call_conda(self, monkeypatch):
        monkeypatch.setenv('BS_ENV_BACKEND', 'conda')
        calls = []
        monkeypatch.setattr(em.subprocess, 'check_output', lambda *args, **kwargs: calls.append(args) or b'/opt/conda')
        environment_manager = EnvironmentManager()
        assert calls == []
        assert environment_manager.env_path == em.Path('/opt/conda/envs') / environment_manager.env_name
        assert len(calls) == 1
