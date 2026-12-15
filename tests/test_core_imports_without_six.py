"""Core imports without the undeclared package ``six``.

``six`` is not a dependency of core. It came only with ``python-dateutil`` 2.x,
and ``python-dateutil`` 4 no longer requires it. Other installed packages can
still import ``six`` themselves, so a full block of ``six`` fails for reasons
outside core. The check runs in a new process and refuses ``six`` only to
imports made by modules of ``brainscore_core``.
"""
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import brainscore_core

SCRIPT = textwrap.dedent('''
    import builtins

    real_import = builtins.__import__

    def guarded_import(name, globals=None, locals=None, fromlist=(), level=0):
        importer = (globals or {}).get('__name__') or ''
        if level == 0 and name.split('.')[0] == 'six' and importer.split('.')[0] == 'brainscore_core':
            raise ImportError(f'{importer} imports six, which core does not declare')
        return real_import(name, globals, locals, fromlist, level)

    builtins.__import__ = guarded_import

    import brainscore_core
    import brainscore_core.supported_data_standards.brainio.fetch
''')


def test_core_imports_without_six():
    core_parent = str(Path(brainscore_core.__file__).parent.parent)
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(
        [core_parent] + [p for p in os.environ.get('PYTHONPATH', '').split(os.pathsep) if p]))
    result = subprocess.run([sys.executable, '-c', SCRIPT], env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
