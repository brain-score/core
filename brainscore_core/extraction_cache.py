"""Deterministic provenance for activation extraction (no framework imports).

Wrappers declare their extraction settings; custom stateful objects can expose
``cache_config()`` returning immutable configuration, excluding counters and lazy
memoization. Unsupported or cyclic state bypasses caching, never falls back to a
name-only key. File contents are checked at each lookup. Tensor hashes can be
reused within a scoring scope while tracked tensor state remains unchanged.
"""

import ast
import dataclasses
import dis
import functools
import hashlib
import inspect
import json
import logging
import os
import struct
import sys
import threading
import time
import types
import weakref
from collections.abc import Mapping
from contextlib import contextmanager, suppress
from contextvars import ContextVar
from importlib import metadata
from pathlib import Path

import numpy as np
from result_caching import store_xarray as _store_xarray, is_enabled

__all__ = [
    'weight_fingerprint_scope', 'store_enabled', 'activation_cache_disabled', 'UncacheableConfiguration',
    'FileContent', 'file_inputs', 'fingerprint', 'extraction_fingerprint', 'model_config', 'wrapper_config',
    'implementation_config', 'store_xarray',
]

logger = logging.getLogger('brainscore_core.extraction_cache')
_weight_hashes = ContextVar('brainscore_weight_hashes', default=None)
_HASH_CHUNK_BYTES = 4 * 1024 * 1024
_BRAINSCORE_PACKAGES = frozenset({'brainscore_core', 'brainscore_vision', 'brainscore_language', 'brainscore'})
_file_digests = {}
# Libraries whose release can move the values of preprocessing or reduction: (name, distribution).
_NUMERIC_LIBRARIES = (('numpy', 'numpy'), ('pillow', 'pillow'), ('torchvision', 'torchvision'),
                      ('scikit-learn', 'scikit-learn'), ('opencv', 'opencv-python'),
                      ('opencv', 'opencv-python-headless'), ('opencv', 'opencv-contrib-python'),
                      ('opencv', 'opencv-contrib-python-headless'))


@contextmanager
def weight_fingerprint_scope():
    """Reuse unchanged weight hashes within one scoring run, never across runs.

    Normal tensor edits and storage replacement invalidate entries. Writes via
    .data aliases or NumPy bypass version counters and must occur between runs.
    Outside this scope every lookup reads the full tensor contents. A scope
    opened inside an active one reuses it, so a session in a scored run shares
    the run's hashes.
    """
    if _weight_hashes.get() is not None:
        yield
        return
    token = _weight_hashes.set({})
    try:
        yield
    finally:
        _weight_hashes.reset(token)


def store_enabled(identifier: str) -> bool:
    """Whether the activation store serves the entry ``identifier`` now.

    The one reader of ``RESULTCACHING_DISABLE`` in core, vision and unified: every store
    of the three packages asks it. The rule is that of the ``result_caching`` decorators,
    which read the variable themselves: ``'1'`` turns every store off, an empty value
    or ``'0'`` none, any other value the entries whose name starts with one of its
    comma-separated prefixes. A list with an empty item, such as ``','``, turns every
    store off, because every name starts with the empty prefix. Ask with the entry name the store builds, or with the longest part of it
    that is known (``''`` asks whether any store can be on).
    """
    return is_enabled(identifier)


def _store_state() -> str:
    """The activation store state now, for the provenance of a session: ``'on'``, ``'off'``,
    or ``'off for: <prefixes>'``."""
    if not store_enabled(''):
        return 'off'
    value = os.environ.get('RESULTCACHING_DISABLE', '0')
    return 'on' if value in ('', '0') else f'off for: {value}'


# The process-wide activation cache switch while a subject's intervention is
# active. Known gap (Contract Rule 4.4): the legacy vision store reads only the
# RESULTCACHING_DISABLE variable, so the switch is that variable.
_cache_disable_depth = 0
_cache_disable_prev = None
_cache_disable_lock = threading.Lock()


@contextmanager
def activation_cache_disabled():
    """Bypass result_caching for the duration. Used when an intervention makes the
    cached (unchanged) activations invalid but the cache key cannot see it.

    Reentrancy- and thread-safe via a lock-guarded depth counter: nested,
    interleaved, or concurrent contexts only restore the original
    ``RESULTCACHING_DISABLE`` when the outermost/last one exits (a plain
    save/restore would clear the flag early; an unlocked counter would race)."""
    global _cache_disable_depth, _cache_disable_prev
    with _cache_disable_lock:
        if _cache_disable_depth == 0:
            _cache_disable_prev = os.environ.get('RESULTCACHING_DISABLE')
            os.environ['RESULTCACHING_DISABLE'] = '1'
        _cache_disable_depth += 1
    try:
        yield
    finally:
        with _cache_disable_lock:
            _cache_disable_depth -= 1
            if _cache_disable_depth == 0:
                if _cache_disable_prev is None:
                    os.environ.pop('RESULTCACHING_DISABLE', None)
                else:
                    os.environ['RESULTCACHING_DISABLE'] = _cache_disable_prev


class UncacheableConfiguration(ValueError):
    pass


@dataclasses.dataclass(frozen=True)
class FileContent:
    """An input file whose bytes, not only its path, affect extraction."""

    path: str


def file_inputs(paths):
    """Declare file-backed inputs without reading them when caching is disabled."""
    return [FileContent(str(path)) for path in paths]


def _tensor_chunks(value, max_elements):
    """Yield bounded, logical-order slices without flattening the whole tensor."""
    if value.numel() <= max_elements:
        yield value
    elif value.is_contiguous():
        flat = value.view(-1)
        for start in range(0, flat.numel(), max_elements):
            yield flat[start:start + max_elements]
    else:
        row_elements = value[0].numel()
        if row_elements > max_elements:
            for index in range(value.shape[0]):
                yield from _tensor_chunks(value[index], max_elements)
        else:
            rows = max(1, max_elements // max(1, row_elements))
            for start in range(0, value.shape[0], rows):
                yield value[start:start + rows]


def _hash_tensor(tensor):
    """Read tensor bytes in bounded chunks; no memoization in this function."""
    torch = sys.modules['torch']
    digest = hashlib.sha256()
    chunk = max(1, _HASH_CHUNK_BYTES // tensor.element_size())
    for part in _tensor_chunks(tensor.detach(), chunk):
        # Transfer before resolving views so temporary copies stay bounded.
        data = part.cpu().resolve_conj().resolve_neg().contiguous().reshape(-1)
        if data.stride(0) != 1:
            # A one-element view can be "contiguous" while retaining a stride.
            data = data.clone(memory_format=torch.contiguous_format)
        digest.update(data.view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def _tensor_content(tensor):
    torch = sys.modules['torch']
    if tensor.device.type == 'meta' or tensor.layout != torch.strided or tensor.is_quantized:
        raise UncacheableConfiguration('tensor storage cannot be fingerprinted safely')
    cache = _weight_hashes.get()
    try:
        version = tensor._version
    except RuntimeError:
        # Inference tensors do not have version counters: never memoize them.
        cache, version = None, None
    key = (tensor.data_ptr(), version, tuple(tensor.shape), tuple(tensor.stride()),
           str(tensor.dtype), str(tensor.device), tensor.storage_offset(),
           tensor.is_conj(), tensor.is_neg())
    storage = tensor.untyped_storage()
    entry = cache.get(id(tensor)) if cache is not None else None
    if (entry is not None and entry[0]() is tensor and entry[1]() is storage
            and entry[2] == key):
        digest = entry[3]
    else:
        digest = _hash_tensor(tensor)
        if cache is not None:
            cache[id(tensor)] = (weakref.ref(tensor), weakref.ref(storage), key, digest)
    return {'shape': list(tensor.shape), 'dtype': str(tensor.dtype),
            'sha256': digest}


def _name(value):
    cls = value if isinstance(value, type) else type(value)
    return f'{cls.__module__}.{cls.__qualname__}'


def _version(value):
    package = type(value).__module__.split('.')[0]
    return getattr(sys.modules.get(package), '__version__', None)


def _canonical(value, active):
    if len(active) > 64:
        raise UncacheableConfiguration('the state is too deeply nested; define cache_config()')
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    if isinstance(value, np.generic):
        return {'numpy_scalar': str(value.dtype), 'value': _canonical(value.item(), active)}
    if isinstance(value, Path):
        return {'path': str(value)}
    if isinstance(value, FileContent):
        digest = hashlib.sha256()
        try:
            with open(value.path, 'rb') as handle:
                for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b''):
                    digest.update(chunk)
        except OSError as error:
            raise UncacheableConfiguration(f'cannot read input file {value.path}: {error}') from error
        return {'path': value.path, 'sha256': digest.hexdigest()}
    torch = sys.modules.get('torch')
    if torch is not None and isinstance(value, torch.Tensor):
        return _tensor_content(value)
    if torch is not None and isinstance(value, torch.dtype):
        return {'torch_dtype': str(value)}
    if isinstance(value, np.dtype):
        return {'dtype': str(value)}
    if isinstance(value, bytes):
        return {'bytes': value.hex()}
    if value is Ellipsis:
        return {'ellipsis': True}
    if isinstance(value, types.ModuleType):
        return {'module': value.__name__, 'version': getattr(value, '__version__', None)}
    if isinstance(value, type):
        return {'class': _name(value)}
    if isinstance(value, UncacheableConfiguration):     # a refusal found while the configuration was built
        raise value
    if id(value) in active:
        raise UncacheableConfiguration(f'cyclic state in {_name(value)}; define cache_config()')
    active = active | {id(value)}
    convert = lambda item: _canonical(item, active)
    if dataclasses.is_dataclass(value):
        return {'class': _name(value), 'fields': convert({
            field.name: getattr(value, field.name) for field in dataclasses.fields(value)})}
    if isinstance(value, Mapping):
        pairs = [(convert(k), convert(v)) for k, v in value.items()]
        return {'mapping': sorted(pairs, key=lambda pair: json.dumps(pair[0], sort_keys=True))}
    if isinstance(value, (list, tuple)):
        return {type(value).__name__: [convert(item) for item in value]}
    if isinstance(value, (set, frozenset)):
        return {'set': sorted((convert(item) for item in value), key=lambda x: json.dumps(x, sort_keys=True))}
    if isinstance(value, np.ndarray):
        if value.dtype.hasobject:
            return {'shape': list(value.shape), 'dtype': str(value.dtype), 'values': convert(value.tolist())}
        return {'shape': list(value.shape), 'dtype': str(value.dtype),
                'sha256': hashlib.sha256(value.tobytes()).hexdigest()}
    if type(value).__name__ == 'AddedToken' and type(value).__module__ == 'tokenizers':
        return {'added_token': convert({key: getattr(value, key) for key in
                ('content', 'single_word', 'lstrip', 'rstrip', 'normalized', 'special')})}
    if isinstance(value, types.CodeType):
        # Exclude paths, line numbers, and debug tables, which vary by checkout.
        return convert((value.co_code, value.co_consts, value.co_names,
                        value.co_varnames, value.co_freevars, value.co_cellvars,
                        value.co_argcount, value.co_kwonlyargcount, value.co_flags))
    if isinstance(value, functools.partial):
        return {'partial': convert(value.func), 'args': convert(value.args),
                'kwargs': convert(value.keywords)}
    if inspect.ismethod(value):
        return {'method': convert(value.__func__), 'owner': convert(value.__self__)}
    if inspect.isfunction(value):
        try:
            closure, code = inspect.getclosurevars(value), value.__code__
        except ValueError as error:     # an empty closure cell: the refusal (FAIL SAFE c)
            raise UncacheableConfiguration(f'{value.__qualname__}: {error}') from error
        if (code.co_consts[:1] == (value.__doc__,) and isinstance(value.__doc__, str) and not any(
                op.opcode in dis.hasconst and op.arg == 0 for op in dis.get_instructions(code))):
            code = code.replace(co_consts=(None,) + code.co_consts[1:])     # a docstring that no code reads
        return {'function': value.__qualname__, 'code': convert(code),
                'defaults': convert(value.__defaults__), 'kwdefaults': convert(value.__kwdefaults__),
                'closure': convert(closure.nonlocals), 'globals': convert(closure.globals)}
    if inspect.isbuiltin(value):
        if not (value.__self__ is None or issubclass(type(value.__self__), (types.ModuleType, type))):
            raise UncacheableConfiguration(f'{value.__qualname__} is bound to an object that the key cannot hold')
        return {'builtin': f'{value.__module__}.{value.__qualname__}'}
    if inspect.getattr_static(value, 'cache_config', None) is not None:
        return {'class': _name(value), 'config': convert(value.cache_config())}
    # Tokenizer backend padding/truncation are mutated by each encode call.
    # Their *requested* settings live on the tokenizer, not in that runtime state.
    if inspect.getattr_static(value, 'get_vocab', None) is not None:
        backend = getattr(value, 'backend_tokenizer', None)
        backend = json.loads(backend.to_str()) if backend is not None else None
        if backend is not None:
            backend.pop('padding', None)
            backend.pop('truncation', None)
        return {'class': _name(value), 'version': _version(value), 'vocab': convert(value.get_vocab()),
                'backend': convert(backend),
                'bpe_ranks': convert(getattr(value, 'bpe_ranks', None)),
                'settings': convert({key: getattr(value, key, None) for key in (
                    'init_kwargs', 'special_tokens_map', 'padding_side', 'truncation_side',
                    'model_max_length', 'clean_up_tokenization_spaces', 'split_special_tokens',
                    'add_prefix_space', 'do_lower_case', 'do_basic_tokenize', 'strip_accents', 'errors')})}
    if inspect.getattr_static(value, 'to_dict', None) is not None:
        # ProcessorMixin.to_dict() may omit its tokenizer/image processor.
        components = {key: getattr(value, key) for key in (
            'tokenizer', 'image_processor', 'feature_extractor', 'video_processor', 'chat_template')
                      if getattr(value, key, None) is not None}
        return {'class': _name(value), 'version': _version(value), 'config': convert(value.to_dict()),
                'components': convert(components)}
    if hasattr(value, '__dict__') and callable(value):
        return {'class': _name(value), 'call': convert(type(value).__call__),
                'state': convert(vars(value))}
    raise UncacheableConfiguration(f'unsupported {_name(value)}; define cache_config()')


def _digest(canonical):
    payload = json.dumps(canonical, sort_keys=True, separators=(',', ':'), ensure_ascii=True)
    return 'v2-' + hashlib.sha256(payload.encode('utf-8')).hexdigest()


def fingerprint(configuration):
    """Return a stable, versioned key; never use repr() or object addresses."""
    return _digest(_canonical(configuration, set()))


def extraction_fingerprint(configuration, *, cache_identifier=None, part=None):
    """Fail closed for opaque third-party objects, leaving extraction runnable.

    With ``part`` (a key of the ``configuration`` mapping), returns a pair: the
    fingerprint of the whole configuration and the fingerprint of that part,
    both from one traversal, so no tensor is read twice. The part's value equals
    ``fingerprint(configuration[part])``. ``(None, None)`` where the whole is None.
    """
    if cache_identifier is not None and not store_enabled(cache_identifier):
        return None if part is None else (None, None)
    try:
        if part is None:
            return fingerprint(configuration)
        canonical = _canonical(configuration, set())
        value = next(item for key, item in canonical['mapping'] if key == part)
        return _digest(canonical), _digest(value)
    except Exception as error:      # FAIL SAFE (c): any error while the key is read is the refusal
        logger.warning('Activation cache bypassed: %s', error)
        return None if part is None else (None, None)


# FAIL SAFE, the rule of the code part of the key (model_config to implementation_config): (a) read a member,
# a slot or a loaded module by its type, without attribute hooks (type(), class and module __dict__, slot
# descriptors), never by getattr on an arbitrary value; (b) never return a key with less code than the normal
# path (a file or folder digest is never dropped); (c) a member, storage form or callable that the code cannot
# classify gives the refusal (UncacheableConfiguration, raised inside the catch: one warning, no store).
def model_config(model):
    """Model metadata and state, including installed perturbation hooks.

    Tensor contents are hashed during fingerprinting, not while building this
    description. Runtime eval/train flags are omitted: extraction calls eval().
    """
    if model is None:
        return None
    modules = list(model.named_modules()) if hasattr(model, 'named_modules') else []
    named = {kind: list(getattr(model, f'named_{kind}')(remove_duplicate=False)) if hasattr(model, f'named_{kind}')
             else [] for kind in ('parameters', 'buffers')}      # each registered path, in registration order
    tensors = [tensor for items in named.values() for _, tensor in items]
    torch = sys.modules.get('torch')
    paths = {id(module): name for name, module in modules}
    return {
        'class': _name(model),
        'config': getattr(model, 'config', None),
        'custom_config': (model.cache_config()
                          if inspect.getattr_static(model, 'cache_config', None) is not None else None),
        'structure': [(name, _name(module), module.extra_repr() if hasattr(module, 'extra_repr') else None)
                      for name, module in modules],
        'tensor_layout': {kind: [(name, tuple(tensor.shape), str(tensor.dtype), str(tensor.device))
                                 for name, tensor in items] for kind, items in named.items()},
        'tensor_contents': named,
        'dtypes': sorted({str(tensor.dtype) for tensor in tensors}),
        'devices': sorted({str(tensor.device) for tensor in tensors}),
        'torch_version': getattr(torch, '__version__', None),
        'implementation_version': _version(model),
        'matmul_precision': torch.get_float32_matmul_precision() if torch is not None else None,
        'hooks': [(name, list(getattr(module, kind, {}).values()))
                  for name, module in modules
                  for kind in ('_forward_pre_hooks', '_forward_hooks')
                  if getattr(module, kind, {})],
        'numeric_libraries': _numeric_libraries(),
        'module_code': [(_name(cls), _class_code(cls)) for cls in dict.fromkeys(
            base for _, module in modules for base in type(module).__mro__ if base is not object)],
        'module_functions': [(name, attribute, *_module_function(value, paths)) for name, module in modules
                             for attribute, value in _instance_values(module).items() if callable(value)],
    }


def _instance_values(module):
    """The values in the ``__dict__`` and in the slots of a model module, read without its attribute hooks."""
    values = {}
    with suppress(AttributeError):      # a module with slots only
        values.update(object.__getattribute__(module, '__dict__'))
    for base in type(module).__mro__:       # each slot descriptor (a private name is stored mangled)
        for slot, descriptor in vars(base).items():
            if type(descriptor) is types.MemberDescriptorType:
                with suppress(AttributeError):      # an empty slot
                    values[f'{_name(base)}.{slot}'] = descriptor.__get__(module)
    return values


def _module_function(value, modules):
    """(receiver, function) of a callable on a model module: a method bound to a module of the model by that module's
    path and its function; a function that holds a module of the model (state not in the key): the refusal. A
    builtin bound to an object, also in a partial, is refused by ``_canonical``."""
    inner = value
    while type(inner) is functools.partial:
        inner = inner.func
    owner = inner.__self__ if type(inner) is types.MethodType else inner
    if issubclass(type(owner), type):       # a class, or a method bound to one (also in a partial): by its code
        return {'class': _name(owner), 'code': _class_code(owner)}, value
    receiver = modules.get(id(value.__self__)) if type(value) is types.MethodType else None
    function = value if receiver is None else value.__func__
    if type(function) is not types.FunctionType:    # a class, builtin, partial or method by its rule; else refused
        known = (issubclass(type(function), type)
                 or type(function) in (*_BUILTIN_CODE, functools.partial, types.MethodType))
        return receiver, function if known else UncacheableConfiguration(
            f'a callable of type {_name(type(function))} on a model module')
    try:
        held = ([cell.cell_contents for cell in function.__closure__ or ()] + list(function.__defaults__ or ())
                + list((function.__kwdefaults__ or {}).values()))
        if not any(id(item) in modules or item is function
                   or (type(item) is types.MethodType and id(item.__self__) in modules) for item in held):
            return receiver, function
        reason = 'holds the model; store a function that takes the module as an argument'
    except Exception as error:      # an empty closure cell, or another error: refused inside the catch
        reason = f'cannot be read: {error!r}'
    return receiver, UncacheableConfiguration(f'{function.__qualname__} on a model module {reason}')


def wrapper_config(wrapper, fields):
    """Read settings at lookup time, so post-construction edits also invalidate."""
    return {'implementation': implementation_config(type(wrapper)),
            'settings': {field: getattr(wrapper, field) for field in fields},
            'input_device': str(getattr(wrapper, '_device', None)),
            'model': model_config(wrapper._model)}


def _syntax_digest(source):
    """sha256 of the syntax tree in file order, without comments, docstrings, format and line numbers."""
    tree = ast.parse(source)
    for node in ast.walk(tree):
        body = getattr(node, 'body', None)
        if (isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and body
                and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant)
                and isinstance(body[0].value.value, str)):
            node.body = body[1:]
    return hashlib.sha256(ast.dump(tree).encode('utf-8')).hexdigest()


def _linux_start(stat, uptime, now, ticks_per_second):
    """The start time from the texts of /proc/self/stat (field 22: clock ticks after boot; the name in field 2
    can hold spaces and parentheses) and /proc/uptime, 0.1 s early (the uptime has two decimals)."""
    return now - float(uptime.split()[0]) + int(stat.rsplit(')', 1)[1].split()[19]) / ticks_per_second - 0.1


def _process_start():
    """The start time of this process, or None. Linux reads /proc, macOS asks sysctl: once, under 1 ms."""
    try:
        if sys.platform.startswith('linux'):
            with open('/proc/self/stat') as stat, open('/proc/uptime') as uptime:
                return _linux_start(stat.read(), uptime.read(), time.time(), os.sysconf('SC_CLK_TCK'))
        if sys.platform == 'darwin':
            import ctypes
            mib, size = (ctypes.c_int * 4)(1, 14, 1, os.getpid()), ctypes.c_size_t(1024)    # KERN_PROC_PID
            buffer = ctypes.create_string_buffer(size.value)
            if ctypes.CDLL(None).sysctl(mib, 4, buffer, ctypes.byref(size), None, ctypes.c_size_t(0)) == 0:
                seconds, microseconds = struct.unpack_from('qi', buffer)     # kinfo_proc starts with p_starttime
                return seconds + microseconds / 1e6
    except Exception:       # no start time: no file digest (FAIL SAFE b)
        return None


_START = _process_start()


def _file_digest(path):
    """The syntax digest of a file not modified after the process started (FAIL SAFE b; no start time: none)."""
    if _START is None or os.stat(path).st_mtime > _START:
        raise OSError(f'{path} may differ from the code that the process loaded')
    if path not in _file_digests:
        with open(path, 'rb') as handle:
            _file_digests[path] = _syntax_digest(handle.read())
    return _file_digests[path]


_BUILTIN_CODE = (types.BuiltinFunctionType, types.WrapperDescriptorType, types.MethodDescriptorType,
                 types.MethodWrapperType, types.ClassMethodDescriptorType, types.GetSetDescriptorType,
                 types.MemberDescriptorType)


def _namespace(module):
    return object.__getattribute__(module, '__dict__') if issubclass(type(module), types.ModuleType) else {}


def _code_files(cls):
    """(name, path) of the files that hold a class: each ``.py`` file of its plugin folder
    (``<package>.models.<name>``) except ``test.py``, else its own file; none for a class with no file."""
    try:
        path = inspect.getsourcefile(cls)
    except TypeError:       # the module of the class has no file (a notebook, exec): its members
        return []
    inspect.getsource(cls)          # raises if the file does not define the class: the refusal
    path = Path(path)
    parts = cls.__module__.split('.')
    plugin = sys.modules.get('.'.join(parts[:3])) if len(parts) > 2 and parts[1] == 'models' else None
    folders = list(_namespace(plugin).get('__path__', ()))
    if folders:
        root = Path(folders[0])
        return sorted((file.relative_to(root).as_posix(), file) for file in root.rglob('*.py')
                      if file.name != 'test.py')
    return [(path.name, path)]


def _member_functions(value):
    """The functions of a class member by its type: None for data, [] for builtin code, else the refusal."""
    kind = type(value)
    if kind is types.FunctionType:
        return [value]
    if kind in (staticmethod, classmethod, functools.partial, functools.partialmethod, functools.cached_property):
        return _member_functions(value.__func__ if kind in (staticmethod, classmethod) else value.func)
    if kind is property:
        return [function for part in (value.fget, value.fset, value.fdel) if part is not None
                for function in _member_functions(part)]
    if kind in _BUILTIN_CODE:
        return []
    if issubclass(kind, type) or not any('__get__' in vars(base) or '__call__' in vars(base) for base in kind.__mro__):
        return None
    raise UncacheableConfiguration(f'cannot tell the code of a class member of type {_name(kind)}')


def _held(function, held):
    """Whether ``held`` files hold the code of a function and of each wrapper on its ``__wrapped__`` chain (each
    wrapper before what it wraps); a wrapper of a library decorator by the functions it wraps."""
    result = True
    for _ in range(64):     # a longer chain, or a cycle, of __wrapped__ ends in the refusal below
        if type(function) is not types.FunctionType:
            break
        if os.path.realpath(function.__code__.co_filename) not in held:
            cells = [cell.cell_contents for cell in function.__closure__ or ()]
            wrapped = [item for item in cells if type(item) is types.FunctionType]
            package = (function.__module__ or '').split('.')[0]
            result = result and package not in _BRAINSCORE_PACKAGES and _library_version(package) is not None and bool(
                wrapped) and all(_held(item, held) for item in wrapped)     # False: the key holds it by its code
        if '__wrapped__' not in function.__dict__:
            return result
        function = function.__dict__['__wrapped__']
    raise UncacheableConfiguration(f'cannot tell the code that a {_name(type(function))} wraps')


@functools.lru_cache(maxsize=None)
def _library_version(package):
    """``__version__`` of ``package``, else that of the distribution that holds its file, else None (source rule)."""
    namespace = _namespace(sys.modules.get(package))
    if type(namespace.get('__version__')) is str:
        return namespace['__version__']
    try:
        distribution = metadata.distribution(package)
        path = Path(namespace['__file__']).resolve().relative_to(Path(distribution.locate_file('')).resolve())
        return distribution.version if path.as_posix() in {str(file) for file in distribution.files or ()} else None
    except Exception:       # no such distribution, no file, or a file outside it: the stronger source rule
        return None


def _class_code(cls):
    """The ``_VERSION`` in the class body (never inherited); a library class: its package and version; else the
    syntax of its files and the members they do not hold (with no file: each member and data value). A file
    modified after the process started, or a member it cannot classify: the refusal."""
    try:
        if '_VERSION' in vars(cls):
            return {'version': vars(cls)['_VERSION']}
        package = cls.__module__.split('.')[0]
        if package not in _BRAINSCORE_PACKAGES and _library_version(package) is not None:
            return {'package': package, 'version': _library_version(package)}
        files = _code_files(cls)
        held, members = {os.path.realpath(file) for _, file in files}, {}
        for name, value in vars(cls).items():
            functions = _member_functions(value)
            if ((functions is None or type(value) is functools.partial) and not files
                    and not (name.startswith('__') and name.endswith('__'))):
                members[name] = value
            elif functions and not all(_held(function, held) for function in functions):
                members[name] = functions
        return {'syntax': [(name, _file_digest(file)) for name, file in files],
                'python': '%d.%d' % sys.version_info[:2], 'loaded': members}
    except Exception as error:      # (b), (c): never a weaker key
        return UncacheableConfiguration(f'the code of {_name(cls)} cannot be keyed: {error}')


def implementation_config(cls):
    """Include inherited extraction code, including notebook-defined subclasses."""
    return ([(_name(base), _class_code(base)) for base in cls.__mro__ if base is not object]
            + [('numeric libraries', _numeric_libraries())])


@functools.lru_cache(maxsize=None)
def _numeric_libraries():
    """The installed numeric libraries and their versions; an absent one has no row."""
    rows = set()
    try:
        for name, distribution in _NUMERIC_LIBRARIES:
            with suppress(metadata.PackageNotFoundError):       # an absent library has no row
                rows.add((name, metadata.version(distribution)))
        return tuple(sorted(rows))
    except Exception as error:      # unreadable metadata: the refusal (FAIL SAFE c)
        return UncacheableConfiguration(f'cannot read the numeric library versions: {error!r}')


_NAME_LIMIT = 255   # bytes of one path component; a file system with a lower limit is not served


def _name_that_fits(identifier):
    """The store identifier, or, when the file name it gives is longer than one path component
    may be, its folder with a hash of the whole name. The limit counts the '.pkl.filepart' that
    the store adds while it saves. A name that fits is not changed, so its entry stays readable."""
    folder, name = os.path.split(identifier)
    if len((name + '.pkl.filepart').encode()) <= _NAME_LIMIT:
        return identifier
    short = os.path.join(folder, 'name_sha256=' + hashlib.sha256(name.encode()).hexdigest())
    logger.info('The store file name is too long for the file system; the entry is %s for %s', short, identifier)
    return short


class store_xarray(_store_xarray):
    """Existing xarray layer merging, with visible unversioned-cache misses, entry names
    that fit the file system and a record of each write."""

    def get_function_identifier(self, function, call_args):
        name = super().get_function_identifier(function, call_args)
        if not store_enabled(name):     # the store then neither reads nor writes this name
            return name
        identifier = _name_that_fits(name)
        if (call_args.get('extraction_fingerprint') and store_enabled(identifier)
                and not self.is_stored(identifier)):
            old_args = {k: v for k, v in call_args.items() if k != 'extraction_fingerprint'}
            old_identifier = super().get_function_identifier(function, old_args)
            if self.is_stored(old_identifier):
                logger.info('Skipping unversioned activation cache; recomputing with configuration fingerprint: %s',
                            old_identifier)
            else:
                logger.info('Activation cache miss: %s; unversioned entries are retained but cannot be reused',
                            identifier)
        return identifier

    def save(self, result, function_identifier):
        """Save, then append one line to ``<entry>.writes.jsonl`` beside the entry: the time, the code and
        software that wrote it, and its layers, dtype and shape after the write. No read uses the file."""
        super().save(result, function_identifier)
        path = function_identifier
        try:
            import result_caching
            path = self.storage_path(function_identifier)
            if os.path.isfile(path) and not getattr(result_caching, 's3_enabled', bool)():     # S3: no record
                from brainscore_core.environment_check import _score_environment
                coords = getattr(result, 'coords', {})
                layers = list(dict.fromkeys(map(str, coords['layer'].values))) if 'layer' in coords else None
                record = {'time': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), **_score_environment(),
                          'layers': layers, 'dtype': str(getattr(result, 'dtype', None)),
                          'shape': list(getattr(result, 'shape', ()))}
                with open(path + '.writes.jsonl', 'a') as handle:
                    handle.write(json.dumps(record, sort_keys=True, default=str) + '\n')
        except Exception as error:      # the record is for audit only: keep the result
            logger.warning('No write record for the store entry %s: %s', path, error)
