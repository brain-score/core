import os
import random
import shutil
import subprocess
import tempfile
import warnings
from pathlib import Path

BACKEND_ENV_VAR = 'BS_ENV_BACKEND'
ENVS_DIR_ENV_VAR = 'BS_ENVS_DIR'
ENV_PATH_ENV_VAR = 'BS_ENV_PATH'
BACKENDS = ('conda', 'uv')
# Files marking a directory as an environment; only directories carrying the marker are ever deleted.
# uv environments are marked by test_plugin.sh / conda_score.sh, which only create them where nothing (or an empty
# directory) was, so that e.g. a project folder containing an in-place virtual environment is never deleted.
# conda environments always live in conda's own envs directory.
ENV_MARKERS = {'uv': '.brainscore_env', 'conda': 'conda-meta'}


def validate_env_name(env_name: str) -> str:
    """
    Ensure the environment name is a single path component, so that the environment path cannot point outside of
    the environments directory (environment directories get deleted on teardown).
    Model and benchmark identifiers (which can be part of the name) are otherwise unrestricted, e.g. `=` and `:` occur.
    """
    if not isinstance(env_name, str) or env_name in ('', '.', '..') or any(
            separator in env_name for separator in ('/', '\\', '\0')):
        raise ValueError(f"Invalid environment name {env_name!r}: "
                         "must be non-empty, not '.' or '..', and must not contain path separators")
    return env_name


def env_backend() -> str:
    """
    Tool used to create isolated plugin environments: `conda` or `uv`.
    Set explicitly with the `BS_ENV_BACKEND` environment variable; otherwise conda is used if it is on the PATH
    (preserving the original behavior), and uv if not.
    """
    backend = os.getenv(BACKEND_ENV_VAR)
    if backend:
        assert backend in BACKENDS, f"{BACKEND_ENV_VAR} value {backend} not recognized. Must be one of {BACKENDS}."
        return backend
    if shutil.which('conda'):
        return 'conda'
    if shutil.which('uv'):
        return 'uv'
    raise RuntimeError("Neither conda nor uv was found. Please install one of them "
                       "(https://docs.conda.io/projects/conda/en/latest/user-guide/install/index.html or "
                       "https://docs.astral.sh/uv/getting-started/installation/).")


class EnvironmentManager:
    """ Runs plugins in isolated environments, created with conda or uv (see :func:`env_backend`) """

    def __init__(self):
        self.env_name = f'brainscore_{str(random.randint(100, 999))}'
        self._backend = None
        self._envs_dir = None

    @property
    def backend(self) -> str:
        if self._backend is None:
            self._backend = env_backend()
        return self._backend

    @property
    def envs_dir(self) -> Path:
        """
        directory containing the environments: conda's `envs` directory for conda, and for uv,
        `BS_ENVS_DIR` if set or else `brainscore_envs` in the temporary directory
        """
        if self._envs_dir is None:
            if self.backend == 'conda':
                self._envs_dir = Path(self.get_conda_base()) / 'envs'
            else:  # an empty BS_ENVS_DIR counts as unset (it would otherwise mean the working directory)
                envs_dir = os.getenv(ENVS_DIR_ENV_VAR) or Path(tempfile.gettempdir()) / 'brainscore_envs'
                self._envs_dir = Path(envs_dir).expanduser().absolute()
        return self._envs_dir

    @property
    def env_path(self) -> Path:
        env_path = self.envs_dir / validate_env_name(self.env_name)
        if env_path.parent != self.envs_dir:
            raise ValueError(f"environment path {env_path} is outside of {self.envs_dir}")
        return env_path

    def _is_environment(self, path: Path) -> bool:
        """whether `path` is an environment of the current backend (and not e.g. a symlink to one)"""
        return path.is_dir() and not path.is_symlink() and (path / ENV_MARKERS[self.backend]).exists()

    def get_conda_base(self) -> str:
        """ return location of conda directory """
        try:
            return subprocess.check_output("conda info --base", shell=True).strip().decode('utf-8')
        except Exception as e:
            warnings.warn(f"{e}. Please ensure that conda is properly installed "
                          "(https://docs.conda.io/projects/conda/en/latest/user-guide/install/index.html).")
            raise e

    def run_in_env(self, run_command: str) -> 'subprocess.CompletedProcess[bytes]':
        """
        run specified command in bash shell
        tests a plugin or scores a model in an isolated environment.
        The backend and environment path are passed to the command as the
        `BS_ENV_BACKEND` and `BS_ENV_PATH` environment variables.
        """
        env = {**os.environ, BACKEND_ENV_VAR: self.backend, ENV_PATH_ENV_VAR: str(self.env_path)}
        completed_process = subprocess.run(run_command, shell=True, env=env)

        return completed_process

    def teardown(self) -> 'subprocess.CompletedProcess[bytes]':
        """ 
        delete environment after use
        for conda, shutil removal if deletion fails (not uncommon if build was interrupted)
        """
        env_path = self.env_path  # validates the environment name before anything is deleted
        if self.backend == 'uv':
            if not env_path.exists() and not env_path.is_symlink():
                return subprocess.CompletedProcess(args=[], returncode=0)
            if not self._is_environment(env_path):
                warnings.warn(f"Not removing {env_path}: it is not an environment created by brainscore")
                return subprocess.CompletedProcess(args=[], returncode=1)
            shutil.rmtree(env_path, ignore_errors=True)
            return subprocess.CompletedProcess(args=[], returncode=0)

        completed_process = subprocess.run(f"output=`conda env remove -n {self.env_name} --yes 2>&1` || echo $output",
                                           shell=True, timeout=5 * 60)
        if completed_process.returncode != 0:  # directly remove env dir if conda fails
            if env_path.exists() and not self._is_environment(env_path):
                warnings.warn(f"Not removing {env_path}: it is not a conda environment")
                return completed_process
            try:
                shutil.rmtree(env_path)
                completed_process.returncode = 0
            except Exception:
                warnings.warn(f"conda env {self.env_name} removal failed and must be manually deleted.")

        return completed_process
