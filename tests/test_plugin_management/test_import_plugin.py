import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

from brainscore_core.plugin_management.import_plugin import import_plugin, ImportPlugin


@pytest.mark.parametrize('python_flags', [[], ['-O']], ids=['normal', 'optimized'])
@pytest.mark.parametrize(('identifier', 'expected_message'), [
    ('available', None),
    ('missing', "No plugin registered for 'missing' in 'lookup_test_domain.models'. "
                "Check the plugin ID and that the plugin is installed."),
    ('duplicate', "Multiple plugins registered for 'duplicate' in 'lookup_test_domain.models'. "
                  "Matching directories are primary, secondary."),
])
def test_plugin_registration(tmp_path, python_flags, identifier, expected_message):
    domain = tmp_path / 'lookup_test_domain'
    primary = domain / 'models' / 'primary'
    secondary = domain / 'models' / 'secondary'
    primary.mkdir(parents=True)
    secondary.mkdir()
    (domain / '__init__.py').write_text('model_registry = {}\n', encoding='utf-8')
    (primary / '__init__.py').write_text(
        "from lookup_test_domain import model_registry\n"
        "model_registry['available'] = 'primary'\n"
        "model_registry['duplicate'] = 'primary'\n", encoding='utf-8')
    (secondary / '__init__.py').write_text(
        "from lookup_test_domain import model_registry\n"
        "model_registry['duplicate'] = 'secondary'\n", encoding='utf-8')

    script = (
        "import sys\n"
        "from brainscore_core.plugin_management.import_plugin import import_plugin\n"
        "from lookup_test_domain import model_registry\n"
        "identifier = sys.argv[1]\n"
        "import_plugin('lookup_test_domain', 'models', identifier)\n"
        "print(model_registry[identifier])\n"
    )
    result = subprocess.run(
        [sys.executable, *python_flags, '-c', script, identifier],
        cwd=Path(__file__).resolve().parents[2],
        env=dict(os.environ, PYTHONPATH=str(tmp_path), PYTHONOPTIMIZE='0', BS_INSTALL_DEPENDENCIES='no'),
        capture_output=True, text=True,
    )
    if expected_message is None:
        assert result.returncode == 0, result.stderr
        assert result.stdout.strip() == 'primary'
    else:
        assert result.returncode != 0, result.stdout
        assert result.stderr.splitlines()[-1] == f'AssertionError: {expected_message}'


class TestImportPlugin:
    dummy_container_dirpath = Path(tempfile.mkdtemp("brainscore-dummy"))
    current_dependencies_pref = os.getenv('BS_INSTALL_DEPENDENCIES')

    def setup_method(self):
        sys.path.append(str(TestImportPlugin.dummy_container_dirpath))
        local_resource = Path(__file__).parent / 'test_import_plugin__brainscore_dummy'  # dummy-library scripts
        shutil.copytree(local_resource / 'brainscore_dummy',
                        TestImportPlugin.dummy_container_dirpath / 'brainscore_dummy')

    def teardown_method(self):
        model_registry = self._model_registry()
        for model_id in list(model_registry.keys()):
            del model_registry[model_id]
        subprocess.run(f'pip uninstall pyaztro pyfiglet --yes', shell=True)
        shutil.rmtree(TestImportPlugin.dummy_container_dirpath)
        if TestImportPlugin.current_dependencies_pref:  # value was set
            os.environ['BS_INSTALL_DEPENDENCIES'] = TestImportPlugin.current_dependencies_pref
        sys.path.remove(str(TestImportPlugin.dummy_container_dirpath))

    def _model_registry(self):
        # this basically runs `from brainscore_dummy import model_registry`
        # but because `brainscore_dummy` is dynamically generated in the setup method,
        # we do a string import so that the linter does not complain
        brainscore_dummy = __import__('brainscore_dummy')
        return brainscore_dummy.model_registry

    def test_yes_dependency_installation(self):
        os.environ['BS_INSTALL_DEPENDENCIES'] = 'yes'
        model_registry = self._model_registry()
        assert 'dummy-model' not in model_registry
        import_plugin('brainscore_dummy', 'models', 'dummy-model')
        assert 'dummy-model' in model_registry

    def test_no_dependency_installation(self):
        os.environ['BS_INSTALL_DEPENDENCIES'] = 'no'
        model_registry = self._model_registry()
        assert 'dummy-model' not in model_registry
        try:
            print("importing plugin")
            import_plugin('brainscore_dummy', 'models', 'dummy-model')
        except Exception as e:
            assert "No module named 'pyaztro'" in str(e)

    def test_dependency_install_from_setup_py(self):
        os.environ['BS_INSTALL_DEPENDENCIES'] = 'yes'
        model_registry = self._model_registry()
        assert 'dummy-model-setup-py' not in model_registry
        import_plugin('brainscore_dummy', 'models', 'dummy-model-setup-py')
        assert 'dummy-model-setup-py' in model_registry

    def test_dependency_install_from_setup_py_with_requirements_txt(self):
        os.environ['BS_INSTALL_DEPENDENCIES'] = 'yes'
        model_registry = self._model_registry()
        assert 'dummy-model-requirements-and-setup' not in model_registry
        import_plugin('brainscore_dummy', 'models', 'dummy-model-requirements-and-setup')
        assert 'dummy-model-requirements-and-setup' in model_registry


class TestRegistryPrefix:
    dummy_container_dirpath = Path(tempfile.mkdtemp("brainscore-dummy-registryprefix"))

    def setup_method(self):
        sys.path.append(str(TestRegistryPrefix.dummy_container_dirpath))
        local_resource = Path(__file__).parent / 'test_import_plugin__brainscore_dummy_registryprefix'
        shutil.copytree(local_resource / 'brainscore_dummy_registryprefix',
                        TestRegistryPrefix.dummy_container_dirpath / 'brainscore_dummy_registryprefix')

    def teardown_method(self):
        shutil.rmtree(TestRegistryPrefix.dummy_container_dirpath)
        sys.path.remove(str(TestRegistryPrefix.dummy_container_dirpath))

    def test_stimulus_set(self):
        importer = ImportPlugin(library_root='brainscore_dummy_registryprefix',
                                plugin_type='data', identifier='dummy-stimulus_set',
                                registry_prefix='stimulus_set')
        assert importer.plugin_dirname == 'dummy_stimulus_set'
