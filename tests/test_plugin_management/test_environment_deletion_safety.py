"""
Environment directories are deleted on teardown (and, with uv, before being re-created).
These tests point the deletion logic at decoy directories holding data, and ensure that only actual environments
are ever removed -- however the environment name, environment path, or environments directory are (mis)configured.
All paths are inside pytest's temporary directory. As a safety net in case the guards under test ever regress,
`shutil.rmtree` (Python) and `rm` (shell scripts) are wrapped to refuse deleting anything outside of that directory.
"""
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

from brainscore_core.plugin_management import environment_manager as em
from brainscore_core.plugin_management.environment_manager import EnvironmentManager, validate_env_name

SCRIPTS_DIR = Path(em.__file__).parent

ESCAPING_NAMES = ['', '.', '..', '/', '/home/me', '../precious', 'a/b', '..\\precious', 'a\0b']
VALID_NAMES = ['brainscore_123', 'models__alexnet', 'alexnet_less_variation_iteration=1_MajajHong2015.IT-pls',
               'convnext_tiny:in12k_ft_in1k_Rajalingham2018-i2n', '..hidden', '-dash']


@pytest.fixture(autouse=True)
def refuse_deletion_outside_tmp_path(monkeypatch, tmp_path):
    real_rmtree = shutil.rmtree
    root = tmp_path.resolve()

    def guarded_rmtree(path, *args, **kwargs):
        if not Path(path).absolute().resolve().is_relative_to(root):
            raise AssertionError(f"test safety net: refusing to delete {path} outside of {root}")
        return real_rmtree(path, *args, **kwargs)
    monkeypatch.setattr(em.shutil, 'rmtree', guarded_rmtree)


def make_decoy(path: Path) -> Path:
    path.mkdir(parents=True)
    (path / 'thesis.txt').write_text('irreplaceable')
    return path


def assert_intact(path: Path):
    assert (path / 'thesis.txt').read_text() == 'irreplaceable'


def make_env(path: Path, marker: str = 'pyvenv.cfg') -> Path:
    path.mkdir(parents=True)
    if marker == 'conda-meta':
        (path / marker).mkdir()
    else:
        (path / marker).write_text('home = /usr/bin\n')
    (path / 'lib').mkdir()
    return path


class TestEnvNameValidation:
    @pytest.mark.parametrize('name', ESCAPING_NAMES)
    def test_rejected(self, name):
        with pytest.raises(ValueError):
            validate_env_name(name)

    @pytest.mark.parametrize('name', VALID_NAMES)
    def test_accepted(self, name):
        assert validate_env_name(name) == name


@pytest.fixture
def uv_manager(monkeypatch, tmp_path):
    monkeypatch.setenv('BS_ENV_BACKEND', 'uv')
    monkeypatch.setenv('BS_ENVS_DIR', str(tmp_path / 'envs'))
    manager = EnvironmentManager()
    manager.env_name = 'models__dummy'
    return manager


class TestUvTeardown:
    @pytest.mark.parametrize('name', ESCAPING_NAMES)
    def test_escaping_name_deletes_nothing(self, uv_manager, tmp_path, name):
        decoy = make_decoy(tmp_path / 'precious')
        uv_manager.env_name = name
        with pytest.raises(ValueError):
            uv_manager.teardown()
        assert_intact(decoy)

    def test_absolute_name_deletes_nothing(self, uv_manager, tmp_path):
        decoy = make_env(tmp_path / 'outside')  # even an actual environment outside of the envs directory
        uv_manager.env_name = str(decoy)
        with pytest.raises(ValueError):
            uv_manager.teardown()
        assert (decoy / 'pyvenv.cfg').is_file()

    def test_non_environment_directory_is_kept(self, uv_manager):
        decoy = make_decoy(uv_manager.env_path)
        with pytest.warns(UserWarning, match='not a virtual environment'):
            completed_process = uv_manager.teardown()
        assert completed_process.returncode != 0
        assert_intact(decoy)

    def test_conda_environment_is_kept(self, uv_manager):
        conda_env = make_env(uv_manager.env_path, marker='conda-meta')
        with pytest.warns(UserWarning, match='not a virtual environment'):
            uv_manager.teardown()
        assert (conda_env / 'conda-meta').is_dir()

    def test_symlink_to_environment_is_kept(self, uv_manager, tmp_path):
        target = make_env(tmp_path / 'linked_env')
        (target / 'thesis.txt').write_text('irreplaceable')
        uv_manager.envs_dir.mkdir(parents=True)
        uv_manager.env_path.symlink_to(target, target_is_directory=True)
        with pytest.warns(UserWarning, match='not a virtual environment'):
            uv_manager.teardown()
        assert_intact(target)

    def test_environment_is_removed(self, uv_manager):
        env = make_env(uv_manager.env_path)
        assert uv_manager.teardown().returncode == 0
        assert not env.exists()

    def test_missing_environment(self, uv_manager):
        assert uv_manager.teardown().returncode == 0

    @pytest.mark.parametrize('name', ESCAPING_NAMES)
    def test_run_in_env_rejects_escaping_name(self, uv_manager, monkeypatch, name):
        def fail(*args, **kwargs):
            raise AssertionError("command must not run")
        monkeypatch.setattr(em.subprocess, 'run', fail)
        uv_manager.env_name = name
        with pytest.raises(ValueError):
            uv_manager.run_in_env('echo hello')


class TestUvEnvsDir:
    def test_empty_means_default_not_working_directory(self, monkeypatch):
        monkeypatch.setenv('BS_ENV_BACKEND', 'uv')
        monkeypatch.setenv('BS_ENVS_DIR', '')
        assert EnvironmentManager().envs_dir == Path(tempfile.gettempdir()).absolute() / 'brainscore_envs'

    def test_tilde_is_expanded(self, monkeypatch, tmp_path):
        monkeypatch.setenv('BS_ENV_BACKEND', 'uv')
        monkeypatch.setenv('HOME', str(tmp_path))
        monkeypatch.setenv('BS_ENVS_DIR', '~/bs_envs')
        assert EnvironmentManager().envs_dir == tmp_path / 'bs_envs'

    def test_relative_is_made_absolute(self, monkeypatch, tmp_path):
        monkeypatch.setenv('BS_ENV_BACKEND', 'uv')
        monkeypatch.setenv('BS_ENVS_DIR', 'relative_envs')
        monkeypatch.chdir(tmp_path)
        envs_dir = EnvironmentManager().envs_dir
        assert envs_dir.is_absolute() and envs_dir == tmp_path / 'relative_envs'


@pytest.fixture
def conda_manager(monkeypatch, tmp_path):
    """conda backend whose `conda env remove` fails, so that the directory-removal fallback is used"""
    monkeypatch.setenv('BS_ENV_BACKEND', 'conda')
    monkeypatch.setattr(EnvironmentManager, 'get_conda_base', lambda self: str(tmp_path / 'conda'))
    calls = []

    def failing_conda(command, **kwargs):
        calls.append(command)
        return subprocess.CompletedProcess(args=command, returncode=1)
    monkeypatch.setattr(em.subprocess, 'run', failing_conda)
    manager = EnvironmentManager()
    manager.env_name = 'models__dummy'
    manager.conda_calls = calls
    return manager


class TestCondaFallbackTeardown:
    def test_non_environment_directory_is_kept(self, conda_manager):
        decoy = make_decoy(conda_manager.env_path)
        with pytest.warns(UserWarning, match='not a conda environment'):
            conda_manager.teardown()
        assert_intact(decoy)

    def test_symlink_to_environment_is_kept(self, conda_manager, tmp_path):
        target = make_env(tmp_path / 'linked_env', marker='conda-meta')
        (target / 'thesis.txt').write_text('irreplaceable')
        conda_manager.envs_dir.mkdir(parents=True)
        conda_manager.env_path.symlink_to(target, target_is_directory=True)
        with pytest.warns(UserWarning, match='not a conda environment'):
            conda_manager.teardown()
        assert_intact(target)

    def test_environment_is_removed(self, conda_manager):
        env = make_env(conda_manager.env_path, marker='conda-meta')
        assert conda_manager.teardown().returncode == 0
        assert not env.exists()

    @pytest.mark.parametrize('name', ESCAPING_NAMES)
    def test_escaping_name_deletes_nothing(self, conda_manager, tmp_path, name):
        decoy = make_decoy(tmp_path / 'precious')
        conda_manager.env_name = name
        with pytest.raises(ValueError):
            conda_manager.teardown()
        assert_intact(decoy)
        assert conda_manager.conda_calls == []


STUBS = {
    # records its calls; `uv venv <path>` creates a minimal virtual environment
    'uv': '''echo "uv $*" >> "$STUB_LOG"
if [ "$1" = venv ]; then mkdir -p "$2/bin" && touch "$2/bin/activate" && echo "home = /usr/bin" > "$2/pyvenv.cfg"; fi''',
    'conda': 'echo "conda $*" >> "$STUB_LOG"',
    'pip': 'echo "pip $*" >> "$STUB_LOG"',
    'pytest': 'echo "pytest $*" >> "$STUB_LOG"',
    'junitparser': 'echo "junitparser $*" >> "$STUB_LOG"',
    # safety net: only deletes inside the test's temporary directory
    'rm': '''for arg in "$@"; do
  case "$arg" in -*) continue ;; esac
  resolved=$("$REAL_PYTHON" -c 'import os, sys; print(os.path.realpath(sys.argv[1]))' "$arg")
  case "$resolved/" in "$TEST_ROOT"/*) ;; *) echo "test safety net: refusing to rm $arg" >&2; exit 1 ;; esac
done
exec /bin/rm "$@"''',
    'python': '''if [ "$1" = -c ]; then echo 3.11.0; exit 0; fi
echo "python $*" >> "$STUB_LOG"
if [ "$2" = brainscore_core.plugin_management.import_plugin ]; then echo plugin_dir; fi''',
}


@pytest.fixture
def stubbed_env(tmp_path):
    """environment variables for running the scripts with stub tools that only record their calls"""
    bash = shutil.which('bash')
    if bash is None:
        pytest.skip("bash is not available")
    bin_dir = tmp_path / 'stub_bin'
    bin_dir.mkdir()
    for name, body in STUBS.items():
        stub = bin_dir / name
        stub.write_text(f'#!{bash}\n{body}\nexit 0\n')
        stub.chmod(0o755)
    log = tmp_path / 'stub.log'
    log.touch()
    return {'PATH': f'{bin_dir}:/usr/bin:/bin', 'HOME': str(tmp_path), 'STUB_LOG': str(log),
            'TEST_ROOT': str(tmp_path.resolve()), 'REAL_PYTHON': sys.executable, 'BS_ENV_BACKEND': 'uv'}


def run_test_plugin_sh(env: dict, tmp_path: Path, env_path: Path) -> subprocess.CompletedProcess:
    plugin_dir = tmp_path / 'library' / 'brainscore_dummy' / 'models' / 'dummy'
    plugin_dir.mkdir(parents=True, exist_ok=True)
    (plugin_dir / 'test.py').touch()
    return subprocess.run(['bash', str(SCRIPTS_DIR / 'test_plugin.sh'), str(plugin_dir), 'models__dummy', 'False',
                           str(tmp_path / 'library'), 'False'],
                          env={**env, 'BS_ENV_PATH': str(env_path)}, cwd=tmp_path, capture_output=True, text=True)


def stub_calls(env: dict) -> list:
    return Path(env['STUB_LOG']).read_text().splitlines()


class TestTestPluginScript:
    def test_creates_and_removes_its_environment(self, stubbed_env, tmp_path):
        env_path = tmp_path / 'envs' / 'models__dummy'
        completed_process = run_test_plugin_sh(stubbed_env, tmp_path, env_path)
        assert completed_process.returncode == 0, completed_process.stdout + completed_process.stderr
        assert any(call.startswith(f'uv venv {env_path}') for call in stub_calls(stubbed_env))
        assert not env_path.exists()
        assert not any(call.startswith('conda') for call in stub_calls(stubbed_env))

    def test_replaces_existing_environment(self, stubbed_env, tmp_path):
        env_path = make_env(tmp_path / 'envs' / 'models__dummy')
        (env_path / 'stale').touch()
        completed_process = run_test_plugin_sh(stubbed_env, tmp_path, env_path)
        assert completed_process.returncode == 0, completed_process.stdout + completed_process.stderr
        assert not env_path.exists()

    def test_refuses_non_environment_directory(self, stubbed_env, tmp_path):
        decoy = make_decoy(tmp_path / 'precious')
        completed_process = run_test_plugin_sh(stubbed_env, tmp_path, decoy)
        assert completed_process.returncode != 0
        assert 'is not a virtual environment' in completed_process.stdout
        assert_intact(decoy)
        assert not any(call.startswith('uv venv') for call in stub_calls(stubbed_env))

    def test_refuses_symlink_to_environment(self, stubbed_env, tmp_path):
        target = make_env(tmp_path / 'linked_env')
        (target / 'thesis.txt').write_text('irreplaceable')
        link = tmp_path / 'envs' / 'models__dummy'
        link.parent.mkdir()
        link.symlink_to(target, target_is_directory=True)
        completed_process = run_test_plugin_sh(stubbed_env, tmp_path, link)
        assert completed_process.returncode != 0
        assert_intact(target)
        assert link.is_symlink()

    def test_refuses_file(self, stubbed_env, tmp_path):
        decoy_file = tmp_path / 'notes.txt'
        decoy_file.write_text('irreplaceable')
        completed_process = run_test_plugin_sh(stubbed_env, tmp_path, decoy_file)
        assert completed_process.returncode != 0
        assert decoy_file.read_text() == 'irreplaceable'

    def test_refuses_home_directory(self, stubbed_env, tmp_path):
        home = Path(stubbed_env['HOME'])
        (home / 'thesis.txt').write_text('irreplaceable')
        completed_process = run_test_plugin_sh(stubbed_env, tmp_path, home)
        assert completed_process.returncode != 0
        assert_intact(home)


class TestCondaScoreScript:
    def run(self, env: dict, tmp_path: Path, envs_dir: Path, env_name: str) -> subprocess.CompletedProcess:
        library_dir = tmp_path / 'library' / 'brainscore_dummy'
        library_dir.mkdir(parents=True, exist_ok=True)
        (library_dir / 'requirements.txt').touch()
        return subprocess.run(['bash', str(SCRIPTS_DIR / 'conda_score.sh'), str(tmp_path / 'library'),
                               'brainscore_dummy', 'dummy-model', 'dummy-benchmark', env_name, str(envs_dir)],
                              env=env, cwd=tmp_path, capture_output=True, text=True)

    def test_creates_environment(self, stubbed_env, tmp_path):
        completed_process = self.run(stubbed_env, tmp_path, tmp_path / 'envs', 'dummy-model_dummy-benchmark')
        assert completed_process.returncode == 0, completed_process.stdout + completed_process.stderr
        assert (tmp_path / 'envs' / 'dummy-model_dummy-benchmark' / 'pyvenv.cfg').is_file()
        assert not any(call.startswith('conda') for call in stub_calls(stubbed_env))

    def test_refuses_non_environment_directory(self, stubbed_env, tmp_path):
        decoy = make_decoy(tmp_path / 'envs' / 'dummy-model_dummy-benchmark')
        completed_process = self.run(stubbed_env, tmp_path, tmp_path / 'envs', 'dummy-model_dummy-benchmark')
        assert completed_process.returncode != 0
        assert 'is not a virtual environment' in completed_process.stdout
        assert_intact(decoy)
        assert not any(call.startswith('uv venv') for call in stub_calls(stubbed_env))
