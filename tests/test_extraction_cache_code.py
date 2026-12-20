"""The code part of the activation cache key: each key from a new process, a toy package in ``tmp_path``."""
import os
import subprocess
import sys
import textwrap

import pytest

from brainscore_core.extraction_cache import implementation_config


def _keys(folder, files, statement):
    """Write ``files`` (name: text) below ``folder``, then print what ``statement`` prints in a new process
    that has ``folder`` first on its path: one line for each key."""
    for name, text in files.items():
        path = folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(textwrap.dedent(text))
        os.utime(path, (0, 0))      # older than the new process
    code = 'from brainscore_core.extraction_cache import *\n' + textwrap.dedent(statement)
    path = os.pathsep.join(item for item in (str(folder), os.environ.get('PYTHONPATH')) if item)
    output = subprocess.check_output([sys.executable, '-c', code], text=True,
                                     env={**os.environ, 'PYTHONPATH': path, 'PYTHONDONTWRITEBYTECODE': '1'})
    return output.split()


def _variants(tmp_path, base_files, edits, statement):
    """The keys of each variant: ``edits`` maps a variant name to (file name, old text, new text) or None."""
    keys = {}
    for name, edit in edits.items():
        files = {file: textwrap.dedent(text) for file, text in base_files.items()}
        if edit is not None:
            file, old, new = edit
            assert old in files[file], (name, old)
            files[file] = files[file].replace(old, new)
        keys[name] = _keys(tmp_path / name, files, statement)
    return keys


VERSIONED = '''
    class Extractor:
        """Extract values."""
        _VERSION = 1

        def run(self, x):
            return x + 1  # one more
    '''

SUBCLASS = '''
    from toy.extractor import Extractor


    class Special(Extractor):
        def run(self, x):
            return super().run(x) * 2
    '''


def test_a_class_with_a_stated_version_is_keyed_by_it_and_not_by_its_source(tmp_path):
    keys = _variants(tmp_path, {'toy/__init__.py': '', 'toy/extractor.py': VERSIONED}, {
        'plain': None,
        'comment': ('toy/extractor.py', '# one more', '# add one'),
        'docstring': ('toy/extractor.py', 'Extract values.', 'Extract the values.'),
        'body': ('toy/extractor.py', 'return x + 1', 'return 1 + x'),
        'raise': ('toy/extractor.py', '_VERSION = 1', '_VERSION = 2'),
    }, 'import toy.extractor as m; print(fingerprint(implementation_config(m.Extractor)))')
    assert keys['plain'] == keys['comment'] == keys['docstring'] == keys['body']
    assert keys['raise'] != keys['plain']


def test_a_stated_version_holds_no_source():
    class Extractor:
        _VERSION = 3

        def run(self, x):
            return x

    assert implementation_config(Extractor)[:-1] == [(f'{__name__}.{Extractor.__qualname__}', {'version': 3})]


def test_a_stated_version_is_not_inherited(tmp_path):
    """A subclass with no version of its own is keyed by its code; its versioned base by the version."""
    keys = _variants(tmp_path, {'toy/__init__.py': '', 'toy/extractor.py': VERSIONED, 'toy/special.py': SUBCLASS}, {
        'plain': None,
        'base body': ('toy/extractor.py', 'return x + 1', 'return 1 + x'),
        'base raise': ('toy/extractor.py', '_VERSION = 1', '_VERSION = 2'),
        'subclass body': ('toy/special.py', '* 2', '* 3'),
    }, 'import toy.special as m; print(fingerprint(implementation_config(m.Special)))')
    assert keys['base body'] == keys['plain']
    assert keys['base raise'] != keys['plain']
    assert keys['subclass body'] != keys['plain']


PLAIN = '''
    """A module of extraction code."""
    ORDER = 'C'


    def flatten(values, order=ORDER):
        return values.reshape(-1, order=order)


    ORDER = 'F'
    FACTOR = 2


    class Reader:
        """Read values."""

        def read(self, values):
            # scale, then flatten
            return flatten(values) * FACTOR
    '''


def test_a_class_with_no_version_is_keyed_by_the_syntax_of_its_file(tmp_path):
    """Comments, docstrings and format keep the key; the body, a module constant and the order of
    definitions (a default reads the value of its time) change it."""
    keys = _variants(tmp_path, {'toy/__init__.py': '', 'toy/reader.py': PLAIN}, {
        'plain': None,
        'comment': ('toy/reader.py', '# scale, then flatten', '# flatten and scale'),
        'docstring': ('toy/reader.py', 'Read values.', 'Read the values.'),
        'module docstring': ('toy/reader.py', 'A module of extraction code.', 'Extraction code.'),
        'format': ('toy/reader.py', 'flatten(values) * FACTOR', '(flatten(values)\n                    * FACTOR)'),
        'body': ('toy/reader.py', 'flatten(values) * FACTOR', 'flatten(values) * FACTOR + 1'),
        'constant': ('toy/reader.py', 'FACTOR = 2', 'FACTOR = 3'),
        'order': ('toy/reader.py', "ORDER = 'C'\n", "ORDER = 'F'\n"),
    }, 'import toy.reader as m; print(fingerprint(implementation_config(m.Reader)))')
    assert keys['plain'] == keys['comment'] == keys['docstring'] == keys['module docstring'] == keys['format']
    assert len({str(keys[name]) for name in ('plain', 'body', 'constant', 'order')}) == 4


PLUGIN = {
    'toy/__init__.py': '',
    'toy/models/__init__.py': '',
    'toy/models/net/__init__.py': 'from .model import Net\n',
    'toy/models/net/model.py': '''
        from .helpers import scale


        class Net:
            def forward(self, x):
                return scale(x)
        ''',
    'toy/models/net/helpers.py': '''
        def scale(x):
            return 2 * x
        ''',
    'toy/models/net/test.py': '''
        def test_net():
            assert True
        ''',
}


def test_a_class_in_a_plugin_folder_is_keyed_by_each_file_of_the_folder_but_its_test(tmp_path):
    keys = _variants(tmp_path, PLUGIN, {
        'plain': None,
        'test': ('toy/models/net/test.py', 'assert True', 'assert 1'),
        'helper': ('toy/models/net/helpers.py', '2 * x', '3 * x'),
        'class': ('toy/models/net/model.py', 'return scale(x)', 'return scale(x) + 1'),
    }, 'import toy.models.net as m; print(fingerprint(implementation_config(m.Net)))')
    assert keys['test'] == keys['plain']
    assert len({str(keys[name]) for name in ('plain', 'helper', 'class')}) == 3


def test_a_class_of_a_library_is_keyed_by_its_package_and_version(tmp_path):
    library = {'lib/__init__.py': "__version__ = '1.0'\nfrom .layer import Layer\n",
               'lib/layer.py': 'class Layer:\n    def forward(self, x):\n        return x\n'}
    keys = _variants(tmp_path, library, {
        'plain': None,
        'body': ('lib/layer.py', 'return x', 'return -x'),
        'release': ('lib/__init__.py', "'1.0'", "'1.1'"),
    }, 'import lib; print(fingerprint(implementation_config(lib.Layer)))')
    assert keys['body'] == keys['plain'] != keys['release']
    _keys(tmp_path / 'form', library, '''
        import lib
        assert implementation_config(lib.Layer)[:-1] == [('lib.layer.Layer', {'package': 'lib', 'version': '1.0'})]
        ''')


def test_code_with_no_file_is_keyed_by_its_members_and_a_file_modified_later_is_refused(tmp_path, monkeypatch):
    """A class made by exec or type(): each member by the function rule and each data value; a class
    whose file was modified after the process started: the refusal, never a key with less code."""
    from brainscore_core.extraction_cache import UncacheableConfiguration, extraction_fingerprint, fingerprint
    namespace = {}
    exec('class Made:\n    def run(self, x):\n        return x + 1\n', namespace)
    assert implementation_config(namespace['Made'])[0][1]['loaded'] == {'run': [namespace['Made'].run]}
    exec("Typed = type('Typed', (), {'factor': 2})\nOther = type('Typed', (), {'factor': 3})", notebook := {
        '__name__': 'notebook'})
    namespace.update(notebook)
    assert implementation_config(namespace['Typed'])[0][1]['loaded'] == {'factor': 2}
    typed, other = (fingerprint(implementation_config(namespace[name])) for name in ('Typed', 'Other'))
    assert typed != other
    # made by type() in a module that has a file, which does not define it: the refusal
    assert type(implementation_config(type('Typed', (), {'factor': 2}))[0][1]) is UncacheableConfiguration

    (tmp_path / 'late_toy.py').write_text('class Late:\n    def run(self, x):\n        return x\n')
    monkeypatch.syspath_prepend(str(tmp_path))
    import late_toy
    assert type(implementation_config(late_toy.Late)[0][1]) is UncacheableConfiguration  # written after the start
    assert extraction_fingerprint(implementation_config(late_toy.Late)) is None
    os.utime(tmp_path / 'late_toy.py', (0, 0))
    assert implementation_config(late_toy.Late)[0][1]['syntax']
    os.utime(tmp_path / 'late_toy.py')
    assert extraction_fingerprint(implementation_config(late_toy.Late)) is None


def test_a_method_that_another_file_defines_adds_its_loaded_code_to_the_digest(tmp_path, monkeypatch):
    (tmp_path / 'host_toy.py').write_text('class Host:\n    def run(self, x):\n        return x\n')
    (tmp_path / 'guest_toy.py').write_text('def run(self, x):\n    return -x\n')
    for path in tmp_path.iterdir():
        os.utime(path, (0, 0))
    monkeypatch.syspath_prepend(str(tmp_path))
    import guest_toy
    import host_toy
    code = implementation_config(host_toy.Host)[0][1]
    assert 'syntax' in code and code['loaded'] == {}
    monkeypatch.setattr(host_toy.Host, 'run', guest_toy.run)
    patched = implementation_config(host_toy.Host)[0][1]
    assert patched['syntax'] == code['syntax'] and patched['loaded'] == {'run': [guest_toy.run]}


def test_a_method_that_a_library_decorator_wraps_is_keyed_by_the_file_of_the_class(tmp_path):
    """A store decorator gives a wrapper defined in the library; the wrapped body is in the class file."""
    files = {'deco/__init__.py': """
                 __version__ = '1.0'


                 def stored(function):
                     def wrapper(*args):
                         return function(*args)
                     return wrapper
                 """,
             'toy/__init__.py': '',
             'toy/reader.py': """
                 from deco import stored


                 class Reader:
                     @stored
                     def read(self, x):
                         return x + 1
                 """}
    keys = _variants(tmp_path, files, {'plain': None, 'body': ('toy/reader.py', 'x + 1', 'x + 2')}, """
        import toy.reader as m
        assert 'syntax' in implementation_config(m.Reader)[0][1]
        print(fingerprint(implementation_config(m.Reader)))
        """)
    assert keys['body'] != keys['plain']


def _function(text):
    namespace = {}
    exec(textwrap.dedent(text), namespace)
    return namespace['f']


def test_a_function_is_keyed_without_its_docstring():
    from brainscore_core.extraction_cache import fingerprint
    plain = _function('def f(x, factor=2):\n    """Scale."""\n    return x * factor\n')
    edited = 'def f(x, factor=2):\n    """Scale x."""\n    return x * factor\n'
    assert fingerprint(plain) == fingerprint(_function(edited))
    assert fingerprint(plain) == fingerprint(_function('def f(x, factor=2):\n    return x * factor\n'))
    assert fingerprint(plain) != fingerprint(_function('def f(x, factor=2):\n    """Scale."""\n    return x * 2\n'))
    default = 'def f(x, factor=3):\n    """Scale."""\n    return x * factor\n'
    assert fingerprint(plain) != fingerprint(_function(default))


@pytest.mark.skipif(sys.version_info[:2] != (3, 11), reason='the syntax tree depends on the Python minor version')
def test_the_syntax_digest_of_a_fixed_text_does_not_change():
    """A change here resets every stored activation of code with no version."""
    from brainscore_core.extraction_cache import _syntax_digest
    text = 'class A:\n    """Doc."""\n    def f(self, x=1):  # one\n        return [x, *range(2)]\n'
    assert _syntax_digest(text) == _syntax_digest('class A:\n  def f(self, x = 1): return [x, *range(2)]\n')
    assert _syntax_digest(text) == '7526f47e361bcdd81d595d5b2c6ca1778744fdc48631fd12f3ca63f30b4b181f'


TORCH_PLUGIN = {
    'toy/__init__.py': '',
    'toy/models/__init__.py': '',
    'toy/models/net/__init__.py': 'from .model import Net\n',
    'toy/models/net/model.py': '''
        import torch


        class Net(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = torch.nn.Linear(2, 2)

            def forward(self, x):
                return self.linear(x) * 2  # double
        ''',
    'toy/patch.py': '''
        def forward(self, x):
            return self.weight @ x
        ''',
}

MODEL_KEY = '''
    import types
    import torch
    import toy.models.net, toy.patch
    torch.manual_seed(0)
    net = toy.models.net.Net()
    print(fingerprint(model_config(net)))
    plain = torch.nn.Sequential(torch.nn.Linear(2, 2))
    plain[0].forward = types.MethodType(toy.patch.forward, plain[0])
    print(fingerprint(model_config(plain)))
    '''


def test_the_code_of_the_model_modules_is_in_the_key(tmp_path):
    """The class of a plugin module by the syntax of its folder; a forward stored on a module instance
    by its function (an instance forward was not in the key before)."""
    keys = _variants(tmp_path, TORCH_PLUGIN, {
        'plain': None,
        'comment': ('toy/models/net/model.py', '# double', '# twice'),
        'class forward': ('toy/models/net/model.py', '* 2', '* 3'),
        'instance forward': ('toy/patch.py', 'self.weight @ x', 'self.weight @ x + 1'),
    }, MODEL_KEY)
    assert keys['comment'] == keys['plain']
    assert keys['class forward'][0] != keys['plain'][0] and keys['class forward'][1] == keys['plain'][1]
    assert keys['instance forward'][0] == keys['plain'][0] and keys['instance forward'][1] != keys['plain'][1]


def test_a_library_module_is_keyed_by_its_package_and_version():
    import torch
    from brainscore_core.extraction_cache import model_config
    version = {'package': 'torch', 'version': torch.__version__}
    assert model_config(torch.nn.Linear(2, 2))['module_code'] == [
        ('torch.nn.modules.linear.Linear', version), ('torch.nn.modules.module.Module', version)]


def _bound_forward(self, x):
    return self.weight @ x


def test_a_method_bound_to_its_module_is_keyed_by_its_function():
    import types
    import torch
    from brainscore_core.extraction_cache import extraction_fingerprint, model_config
    model = torch.nn.Sequential(torch.nn.Linear(2, 2))
    model[0].forward = types.MethodType(_bound_forward, model[0])
    assert model_config(model)['module_functions'] == [('0', 'forward', '0', _bound_forward)]
    assert extraction_fingerprint(model_config(model)) is not None


def test_a_function_that_holds_its_model_is_refused_inside_the_catch(caplog):
    """Probe E: building the configuration does not raise; the key is None with one warning, so the
    extraction runs and nothing is stored."""
    import logging
    import torch
    from brainscore_core.extraction_cache import extraction_fingerprint, model_config
    model = torch.nn.Sequential(torch.nn.Linear(2, 2))
    forward = model.forward

    def autocast_forward(*args):
        return forward(*args)
    model.forward = autocast_forward
    configuration = {'implementation': implementation_config(torch.nn.Sequential), 'model': model_config(model)}
    with caplog.at_level(logging.WARNING, logger='brainscore_core.extraction_cache'):
        assert extraction_fingerprint(configuration) is None
    assert [record.getMessage() for record in caplog.records] == [
        'Activation cache bypassed: test_a_function_that_holds_its_model_is_refused_inside_the_catch.<locals>.'
        'autocast_forward on a model module holds the model; store a function that takes the module as an argument']
    assert torch.equal(model(torch.ones(1, 2)), forward(torch.ones(1, 2)))


def test_the_versions_of_the_numeric_libraries_are_in_the_key(monkeypatch):
    """One row for each installed library (opencv under one name, whatever its distribution); an absent
    library has no row; a release gives another key."""
    from importlib import metadata
    from brainscore_core import extraction_cache as cache
    versions = {'numpy': '1.0', 'pillow': '2.0', 'opencv-python-headless': '4.0', 'scikit-learn': '1.7'}

    def version(distribution):
        if distribution not in versions:
            raise metadata.PackageNotFoundError(distribution)
        return versions[distribution]
    monkeypatch.setattr(cache.metadata, 'version', version)
    cache._numeric_libraries.cache_clear()
    try:
        rows = (('numpy', '1.0'), ('opencv', '4.0'), ('pillow', '2.0'), ('scikit-learn', '1.7'))
        assert implementation_config(int)[-1] == ('numeric libraries', rows)
        assert cache.model_config(type('Model', (), {})())['numeric_libraries'] == rows
        before = cache.fingerprint(implementation_config(int))
        versions['scikit-learn'] = '1.8'
        cache._numeric_libraries.cache_clear()
        assert cache.fingerprint(implementation_config(int)) != before
    finally:
        cache._numeric_libraries.cache_clear()


def _layer_store(calls):
    import numpy as np
    import xarray as xr
    from brainscore_core.extraction_cache import store_xarray

    class Extractor:
        @store_xarray(identifier_ignore=['layers'], combine_fields={'layers': 'layer'})
        def activations(self, identifier, layers, extraction_fingerprint):
            calls.append(list(layers))
            return xr.DataArray(np.zeros((1, len(layers)), dtype='float32'), dims=['presentation', 'neuroid'],
                                coords={'neuroid': list(layers), 'layer': ('neuroid', list(layers))})
    return Extractor()


def test_each_write_appends_one_record_beside_its_store_entry(tmp_path, monkeypatch):
    import json
    monkeypatch.setenv('RESULTCACHING_HOME', str(tmp_path))
    monkeypatch.delenv('RESULTCACHING_DISABLE', raising=False)
    calls, key = [], 'v2-' + 'a' * 64
    extractor = _layer_store(calls)
    extractor.activations(identifier='m', layers=['a'], extraction_fingerprint=key)
    extractor.activations(identifier='m', layers=['a', 'b'], extraction_fingerprint=key)
    extractor.activations(identifier='m', layers=['b', 'a'], extraction_fingerprint=key)      # a hit: no write
    assert calls == [['a'], ['b']]
    [record_file] = tmp_path.rglob('*.writes.jsonl')
    assert record_file.name.endswith('.pkl.writes.jsonl') and record_file.with_suffix('').with_suffix('').is_file()
    first, second = [json.loads(line) for line in record_file.read_text().splitlines()]
    assert (first['layers'], first['shape'], first['dtype']) == (['a'], [1, 1], 'float32')
    assert (second['layers'], second['shape']) == (['a', 'b'], [1, 2])
    assert {'time', 'software', 'code_commits'} <= set(second) and second['software']['python']
    record_file.unlink()        # no read uses the record
    assert extractor.activations(identifier='m', layers=['a'], extraction_fingerprint=key).shape == (1, 1)
    assert calls == [['a'], ['b']]


def test_a_failed_write_record_warns_and_keeps_the_result(tmp_path, monkeypatch, caplog):
    from brainscore_core import environment_check
    monkeypatch.setenv('RESULTCACHING_HOME', str(tmp_path))
    monkeypatch.delenv('RESULTCACHING_DISABLE', raising=False)

    def fail():
        raise OSError('disk full')
    monkeypatch.setattr(environment_check, '_score_environment', fail)
    calls = []
    result = _layer_store(calls).activations(identifier='m', layers=['a'], extraction_fingerprint='v2-' + 'b' * 64)
    assert result.shape == (1, 1) and len(list(tmp_path.rglob('*.pkl'))) == 1
    assert not list(tmp_path.rglob('*.writes.jsonl'))
    assert any('No write record' in record.getMessage() and 'disk full' in record.getMessage()
               for record in caplog.records)


STORE_RUN = '''
    import types
    import numpy as np
    import torch
    import xarray as xr
    import toy.extractor, toy.models.net, toy.patch
    torch.manual_seed(0)
    model = torch.nn.Sequential(toy.models.net.Net())
    model[0].linear.forward = types.MethodType(toy.patch.forward, model[0].linear)


    class Store:
        @store_xarray(identifier_ignore=['layers'], combine_fields={'layers': 'layer'})
        def activations(self, identifier, layers, extraction_fingerprint):
            print('computed')
            return xr.DataArray(np.zeros((1, len(layers))), dims=['presentation', 'neuroid'],
                                coords={'neuroid': list(layers), 'layer': ('neuroid', list(layers))})


    key = extraction_fingerprint({'implementation': implementation_config(toy.extractor.Extractor),
                                  'model': model_config(model)})
    Store().activations(identifier='toy', layers=['a'], extraction_fingerprint=key)
    print(key)
    '''


def test_a_second_process_reuses_the_store_after_a_refactor_and_computes_again_after_a_code_edit(
        tmp_path, monkeypatch):
    """Each run is a new process on the same store: equal code (a comment, a refactor of a versioned
    class) is a hit; a raise of the version, an edit of the plugin class or of a forward stored on a
    module instance is a miss and computes again."""
    monkeypatch.setenv('RESULTCACHING_HOME', str(tmp_path / 'store'))
    monkeypatch.delenv('RESULTCACHING_DISABLE', raising=False)
    files = {**TORCH_PLUGIN, 'toy/extractor.py': VERSIONED}
    runs = _variants(tmp_path / 'code', files, {
        'first': None,
        'comment': ('toy/models/net/model.py', '# double', '# twice'),
        'refactor': ('toy/extractor.py', 'return x + 1', 'return 1 + x'),
        'raise': ('toy/extractor.py', '_VERSION = 1', '_VERSION = 2'),
        'plugin edit': ('toy/models/net/model.py', '* 2', '* 3'),
        'instance forward': ('toy/patch.py', 'self.weight @ x', 'self.weight @ x + 1'),
    }, STORE_RUN)
    computed = {name: output[0] == 'computed' for name, output in runs.items()}
    assert computed == {'first': True, 'comment': False, 'refactor': False, 'raise': True, 'plugin edit': True,
                        'instance forward': True}
    assert len({runs[name][-1] for name in ('first', 'raise', 'plugin edit', 'instance forward')}) == 4


def _pooled_export(token_pool=None):
    class Export:
        def hook(self, activity):
            return activity if token_pool is None else activity[::token_pool]
    return Export


def test_a_setting_only_in_a_closure_of_a_method_is_not_in_the_key():
    """Stated limit (probe D): the class is keyed by its file, not by the values its methods close over.
    State such a setting as a field of ``cache_config()`` or in the store identifier."""
    from brainscore_core.extraction_cache import fingerprint
    assert fingerprint(implementation_config(_pooled_export(None))) == fingerprint(
        implementation_config(_pooled_export(4)))


def test_a_dataclass_in_a_plugin_folder_keeps_the_digest_of_the_folder(tmp_path):
    """A member with no file (the generated ``__init__``) does not drop the digest of the folder."""
    plugin = {**PLUGIN, 'toy/models/net/model.py': '''
        import dataclasses
        from .helpers import scale


        @dataclasses.dataclass
        class Net:
            factor: int = 1

            def forward(self, x):
                return scale(x)
        '''}
    keys = _variants(tmp_path, plugin, {
        'plain': None,
        'helper': ('toy/models/net/helpers.py', '2 * x', '3 * x'),
    }, '''
        import toy.models.net as m
        assert 'syntax' in implementation_config(m.Net)[0][1]
        print(fingerprint(implementation_config(m.Net)))
        ''')
    assert keys['helper'] != keys['plain']


def test_a_local_file_does_not_take_the_version_of_an_installed_distribution(tmp_path):
    """A local ``pytest.py`` first on the path is not the installed pytest: it is keyed by its syntax."""
    keys = _variants(tmp_path, {'pytest.py': 'class Net:\n    def forward(self, x):\n        return 2 * x\n'}, {
        'plain': None,
        'body': ('pytest.py', '2 * x', '3 * x'),
    }, '''
        import pytest
        assert not hasattr(pytest, '__version__')
        print(fingerprint(implementation_config(pytest.Net)))
        ''')
    assert keys['body'] != keys['plain']


def test_a_class_of_an_installed_distribution_with_no_version_attribute_is_keyed_by_its_version():
    from importlib import metadata
    import result_caching
    assert not hasattr(result_caching, '__version__')
    assert implementation_config(result_caching.NotCachedError)[0] == (
        'result_caching.NotCachedError', {'package': 'result_caching', 'version': metadata.version('result_caching')})


def test_a_method_bound_to_another_module_of_the_model_is_keyed_with_its_receiver():
    import torch
    from brainscore_core.extraction_cache import fingerprint, model_config
    model = torch.nn.Sequential(torch.nn.Identity(), torch.nn.LeakyReLU(0.2), torch.nn.LeakyReLU(0.5))
    keys = []
    for receiver in (1, 2):
        model[0].forward = model[receiver].forward
        keys.append(fingerprint(model_config(model)))
    assert keys[0] != keys[1]


def test_a_docstring_that_the_code_also_reads_stays_in_the_key():
    """On Python 3.11 the compiler reuses the docstring constant for an equal literal in the body."""
    from brainscore_core.extraction_cache import fingerprint
    two = _function('def f(x):\n    "2"\n    return x * int("2")\n')
    three = _function('def f(x):\n    "3"\n    return x * int("3")\n')
    assert (two(1), three(1)) == (2, 3)
    assert fingerprint(two) != fingerprint(three)


def _options_forward(module, options, holds_module):
    if holds_module:
        original = module.forward
        return lambda x: original(x) * options.scale
    return lambda x: x * options.scale


@pytest.mark.parametrize('holds_module', [True, False])
def test_a_captured_value_with_any_attribute_lookup_does_not_raise(holds_module, caplog):
    """Probe E with a captured mapping whose attribute lookup raises KeyError: the configuration is
    built; the key is refused with one warning if the function holds the module, else it is a key."""
    import logging
    import torch
    from brainscore_core.extraction_cache import extraction_fingerprint, model_config

    class Options(dict):
        __getattr__ = dict.__getitem__
    model = torch.nn.Identity()
    model.forward = _options_forward(model, Options(scale=2), holds_module)
    assert model(torch.tensor(1.)) == 2
    with caplog.at_level(logging.WARNING, logger='brainscore_core.extraction_cache'):
        key = extraction_fingerprint(model_config(model))
    assert (key is None) == holds_module and len(caplog.records) == int(holds_module)


def test_a_class_attribute_with_an_attribute_hook_keeps_the_digest_of_the_folder(tmp_path):
    """A member is read by its type only: a mapping whose attribute lookup raises does not drop the
    digest of the plugin folder."""
    plugin = {**PLUGIN, 'toy/models/net/__init__.py': '''
        from .helpers import scale


        class Options(dict):
            __getattr__ = dict.__getitem__


        class Other:
            options = Options()

            def forward(self, x):
                return scale(x)
        '''}
    keys = _variants(tmp_path, plugin, {
        'plain': None,
        'helper': ('toy/models/net/helpers.py', '2 * x', '3 * x'),
    }, 'import toy.models.net as m; print(fingerprint(implementation_config(m.Other)))')
    assert keys['helper'] != keys['plain']


def test_a_class_member_is_classified_by_its_type_and_an_unknown_callable_is_refused(tmp_path, monkeypatch):
    from brainscore_core.extraction_cache import UncacheableConfiguration
    host = 'class Host:\n    limit = {"a": 1}\n\n    def run(self, x):\n        return x\n'
    (tmp_path / 'typed_host.py').write_text(host)
    (tmp_path / 'typed_guest.py').write_text('def scale(x):\n    return -x\n\n\nclass Tool:\n    def __call__(self):\n'
                                             '        return 1\n')
    for path in tmp_path.iterdir():
        os.utime(path, (0, 0))
    monkeypatch.syspath_prepend(str(tmp_path))
    import typed_guest
    import typed_host
    monkeypatch.setattr(typed_host.Host, 'helper', staticmethod(typed_guest.scale), raising=False)
    monkeypatch.setattr(typed_host.Host, 'value', property(typed_guest.scale), raising=False)
    code = implementation_config(typed_host.Host)[0][1]
    assert code['syntax'] and code['loaded'] == {'helper': [typed_guest.scale], 'value': [typed_guest.scale]}
    monkeypatch.setattr(typed_host.Host, 'tool', typed_guest.Tool(), raising=False)
    assert type(implementation_config(typed_host.Host)[0][1]) is UncacheableConfiguration


def _slot_model():
    import torch

    class Slot(torch.nn.Module):
        __slots__ = ('forward',)
    return Slot()


def test_a_function_in_an_instance_slot_is_in_the_key():
    from brainscore_core.extraction_cache import fingerprint, model_config
    model, keys = _slot_model(), []
    for text in ('def f(x):\n    "2"\n    return x * int("2")\n', 'def f(x):\n    "3"\n    return x * int("3")\n'):
        model.forward = _function(text)
        keys.append(fingerprint(model_config(model)))
    assert model(1) == 3 and keys[0] != keys[1]


def test_a_function_in_an_instance_slot_that_holds_its_model_is_refused(caplog):
    import logging
    from brainscore_core.extraction_cache import extraction_fingerprint, model_config
    model = _slot_model()
    model.forward = lambda x: x + len(model._modules)
    with caplog.at_level(logging.WARNING, logger='brainscore_core.extraction_cache'):
        assert extraction_fingerprint(model_config(model)) is None
    assert len(caplog.records) == 1 and 'holds the model' in caplog.records[0].getMessage()


def _with_an_empty_cell():
    def inner():
        return later
    return inner
    later = 1       # never runs: ``later`` stays an empty closure cell of ``inner``


def test_a_function_with_an_empty_closure_cell_is_refused_inside_the_catch(caplog):
    import logging
    from brainscore_core.extraction_cache import extraction_fingerprint
    with caplog.at_level(logging.WARNING, logger='brainscore_core.extraction_cache'):
        assert extraction_fingerprint({'preprocessing': _with_an_empty_cell()}) is None
    assert len(caplog.records) == 1


def _private_slot_model():
    import torch

    class Base(torch.nn.Module):
        __slots__ = ('shared',)

    class Private(Base):
        __slots__ = ('__fn', 'shared')

        def forward(self, x):
            return self.__fn(x)
    return Private()


def test_a_function_in_a_private_slot_is_in_the_key_and_a_closure_over_its_model_is_refused(caplog):
    """A slot named ``__fn`` is stored as ``_Private__fn``; two slots of one name in two classes are both read."""
    import logging
    from brainscore_core.extraction_cache import extraction_fingerprint, fingerprint, model_config
    model, keys = _private_slot_model(), []
    for factor in (2, 3):
        model._Private__fn = _function(f'def f(x):\n    return x * {factor}\n')
        keys.append(fingerprint(model_config(model)))
    assert model(1) == 3 and keys[0] != keys[1]
    type(model).__mro__[1].__dict__['shared'].__set__(model, _bound_forward)
    model.shared = _function('def f(x):\n    return x\n')
    assert len(model_config(model)['module_functions']) == 3
    model._Private__fn = lambda x: x + len(model._modules)
    with caplog.at_level(logging.WARNING, logger='brainscore_core.extraction_cache'):
        assert extraction_fingerprint(model_config(model)) is None
    assert len(caplog.records) == 1 and 'holds the model' in caplog.records[0].getMessage()


def test_a_file_edited_after_the_process_started_is_refused(tmp_path):
    """The file is edited after its class was imported and before the cache module is: the first process
    refuses (its loaded code is not the file), a new process keys the new file."""
    keys = _keys(tmp_path, {'early.py': 'class Net:\n    def forward(self, x):\n        return x * 2\n'}, '''
        import sys
        del sys.modules['brainscore_core.extraction_cache']     # imported again after the edit below
        import early, pathlib
        path = pathlib.Path(early.__file__)
        path.write_text(path.read_text().replace('x * 2', 'x * 30'))
        from brainscore_core.extraction_cache import extraction_fingerprint, implementation_config
        print(extraction_fingerprint(implementation_config(early.Net)))
        ''')
    assert keys == ['None']
    os.utime(tmp_path / 'early.py', (0, 0))
    statement = 'import early; print(extraction_fingerprint(implementation_config(early.Net)))'
    assert _keys(tmp_path, {}, statement)[0] != 'None'


class _HookedCallable:
    __slots__ = ()

    def __getattr__(self, key):
        raise KeyError(key)

    def __call__(self, x):
        return x * 2


def test_an_unclassified_callable_on_a_module_is_refused_inside_the_catch(caplog):
    import logging
    import torch
    from brainscore_core.extraction_cache import extraction_fingerprint, model_config
    model = torch.nn.Identity()
    model.forward = _HookedCallable()
    assert model(1) == 2
    with caplog.at_level(logging.WARNING, logger='brainscore_core.extraction_cache'):
        assert extraction_fingerprint(model_config(model)) is None
    assert len(caplog.records) == 1


def test_a_cycle_of_wrapped_functions_is_refused(tmp_path, monkeypatch):
    from brainscore_core.extraction_cache import UncacheableConfiguration
    (tmp_path / 'cycle_host.py').write_text('class Host:\n    def run(self, x):\n        return x\n')
    os.utime(tmp_path / 'cycle_host.py', (0, 0))
    monkeypatch.syspath_prepend(str(tmp_path))
    import cycle_host
    first, second = _function('def f(x):\n    return x\n'), _function('def f(x):\n    return -x\n')
    first.__wrapped__, second.__wrapped__ = second, first
    monkeypatch.setattr(cycle_host.Host, 'run', first)
    assert type(implementation_config(cycle_host.Host)[0][1]) is UncacheableConfiguration


def test_unreadable_numeric_metadata_is_refused(monkeypatch):
    from brainscore_core import extraction_cache as cache

    def broken(distribution):
        raise RuntimeError('broken metadata')
    monkeypatch.setattr(cache.metadata, 'version', broken)
    cache._numeric_libraries.cache_clear()
    try:
        assert cache.extraction_fingerprint(implementation_config(int)) is None
    finally:
        cache._numeric_libraries.cache_clear()


def test_an_unreadable_class_namespace_is_refused():
    from brainscore_core.extraction_cache import UncacheableConfiguration
    assert type(implementation_config(type('Odd', (), {'__module__': 3}))[0][1]) is UncacheableConfiguration


def test_a_wrapper_from_another_local_file_is_in_the_key(tmp_path):
    """``forward`` is wrapped with ``functools.wraps`` by a decorator in ``transform.py``: its multiplier is code
    that the process runs, so a new multiplier gives a new key."""
    files = {'network.py': '''
        import torch
        from transform import wrap

        class Net(torch.nn.Module):
            @wrap
            def forward(self, x):
                return x
        ''', 'transform.py': '''
        from functools import wraps

        def wrap(fn):
            @wraps(fn)
            def wrapped(*a, **kw):
                return 2 * fn(*a, **kw)
            return wrapped
        '''}
    keys = _variants(tmp_path, files, {'two': None, 'three': ('transform.py', '2 * fn', '3 * fn')}, '''
        import torch, network
        print(float(network.Net()(torch.tensor(1.))), extraction_fingerprint(model_config(network.Net())))
        ''')
    assert keys['two'][0] == '2.0' and keys['three'][0] == '3.0'
    assert 'None' not in keys['two'] + keys['three'] and keys['two'][1] != keys['three'][1]


def _buffer_model(names, values=(2., 3.)):
    import torch

    class Scale(torch.nn.Module):
        def forward(self, x):
            return x * self.a
    model = Scale()
    for name, value in zip(names, values):
        model.register_buffer(name, torch.tensor(value))
    return model


def test_each_tensor_is_keyed_with_its_name():
    """Equal values under exchanged names run other code paths; registration order alone may give another key
    (a miss is safe)."""
    import torch
    from brainscore_core.extraction_cache import extraction_fingerprint, model_config
    keys, outputs = [], []
    for names in ('ab', 'ba'):
        model = _buffer_model(names)
        outputs.append(float(model(torch.tensor(1.))))
        keys.append(extraction_fingerprint(model_config(model)))
    assert outputs == [2., 3.] and None not in keys and keys[0] != keys[1]
    first, second = _buffer_model('ab'), _buffer_model('ba', (3., 2.))
    assert float(second(torch.tensor(1.))) == 2.
    assert None not in (extraction_fingerprint(model_config(first)), extraction_fingerprint(model_config(second)))


def test_a_builtin_bound_to_an_object_on_a_module_is_refused(caplog):
    """A bound builtin, also inside a partial, drops its receiver in the key: the refusal (reviews 4 and 5)."""
    import functools
    import logging
    import torch
    from brainscore_core.extraction_cache import extraction_fingerprint, model_config
    for names in ('ab', 'ba'):
        model = torch.nn.Identity()
        for name, value in zip(names, (2., 3.)):
            model.register_buffer(name, torch.tensor(value))
        for function in (model.a.mul, functools.partial(model.a.add, alpha=2),
                         functools.partial(functools.partial(model.b.add), alpha=2)):
            model.forward = function
            caplog.clear()
            with caplog.at_level(logging.WARNING, logger='brainscore_core.extraction_cache'):
                assert extraction_fingerprint(model_config(model)) is None
            assert len(caplog.records) == 1
    model.forward = functools.partial(_function('def f(x, factor):\n    return x * factor\n'), factor=model.a)
    assert extraction_fingerprint(model_config(model)) is not None


def test_a_class_or_a_method_bound_to_a_class_on_a_module_is_keyed_by_the_class_code(tmp_path):
    """``Config.scale`` reads ``cls.FACTOR``: a new factor in the file of the class gives a new key, also in a
    partial; other callable forms that the key cannot hold are refused."""
    files = {'network.py': '''
        class Config:
            FACTOR = 2

            @classmethod
            def scale(cls, x, offset=0):
                return x * cls.FACTOR + offset
        '''}
    keys = _variants(tmp_path, files, {'two': None, 'three': ('network.py', 'FACTOR = 2', 'FACTOR = 3')}, '''
        import functools, operator, torch, network
        model = torch.nn.Identity()
        for function in (network.Config.scale, functools.partial(network.Config.scale, offset=1), network.Config):
            model.forward = function
            print(extraction_fingerprint(model_config(model)))
        for function in (operator.methodcaller('mul', 2), operator.attrgetter('T'), (3).__add__):
            model.forward = function
            print(extraction_fingerprint(model_config(model)))
        ''')
    assert keys['two'][3:] == keys['three'][3:] == ['None'] * 3
    assert 'None' not in keys['two'][:3] + keys['three'][:3]
    assert all(two != three for two, three in zip(keys['two'][:3], keys['three'][:3]))


def test_each_registered_path_is_keyed_in_registration_order():
    """``next(self.buffers())`` reads the first registered buffer; a second name of a shared tensor is read too."""
    import torch
    from brainscore_core.extraction_cache import extraction_fingerprint, model_config

    class Scale(torch.nn.Module):
        def forward(self, x):
            return x * next(self.buffers())

    class Shared(torch.nn.Module):
        def forward(self, x):
            return x * self.c
    for build in ('order', 'shared'):
        keys, outputs = [], []
        for names in ('ab', 'ba'):
            model = torch.nn.Identity()
            if build == 'order':
                model.forward = Scale.forward.__get__(model)
                for name in names:
                    model.register_buffer(name, torch.tensor(2. if name == 'a' else 3.))
            else:
                model.forward = Shared.forward.__get__(model)
                model.register_buffer('a', torch.tensor(2.))
                model.register_buffer('b', torch.tensor(3.))
                model.register_buffer('c', getattr(model, names[0]))
            outputs.append(float(model(torch.tensor(1.))))
            keys.append(extraction_fingerprint(model_config(model)))
        assert outputs == [2., 3.] and None not in keys and keys[0] != keys[1], build


def test_the_linux_start_time_is_read_from_recorded_proc_texts():
    """Texts as Linux gives them (proc(5)); the process name holds spaces and parentheses. Started 1234.56 s after
    boot, which was 2000.5 s before ``now``: 765.94 s before ``now``, less the 0.1 s margin."""
    from brainscore_core.extraction_cache import _linux_start
    stat = ('4242 (py (x) y) S 1 4242 4242 0 -1 4194560 2000 0 0 0 10 5 0 0 20 0 1 0 123456 1000000 500 '
            '18446744073709551615 1 1 0 0 0 0 0 16781312 2 0 0 0 17 3 0 0 0 0 0\n')
    assert _linux_start(stat, '2000.50 7000.00\n', 10000.0, 100) == pytest.approx(10000.0 - 765.94 - 0.1)
    assert _linux_start(stat, '2000.50 7000.00\n', 10000.0, 100) == _linux_start(stat, '2000.50 1.00\n', 10000.0, 100)
