"""The code part of the activation cache key: each key from a new process, a toy package in ``tmp_path``."""
import os
import subprocess
import sys
import textwrap

from brainscore_core.extraction_cache import implementation_config


def _keys(folder, files, statement):
    """Write ``files`` (name: text) below ``folder``, then print what ``statement`` prints in a new process
    that has ``folder`` first on its path: one line for each key."""
    for name, text in files.items():
        path = folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(textwrap.dedent(text))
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

    assert implementation_config(Extractor) == [(f'{__name__}.{Extractor.__qualname__}', {'version': 3})]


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
