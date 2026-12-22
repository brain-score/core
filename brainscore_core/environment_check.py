"""Runtime check that installed dependencies fall within UMI's compatibility bounds.

Public API: ``check_env_bounds`` (drift messages only), ``describe_env`` (one
row per checked package, passing or not), ``warn_on_drift`` (the warning
``import brainscore_core`` emits), ``environment_fingerprint`` (the hash of
the installed package list that every score's ``software`` carries),
``bit_for_bit_differences`` (why two scores may not be compared bit for bit; empty
when they may) and
``code_commit`` (the commit of the checkout that holds a package folder).
``python -m brainscore.doctor`` prints ``describe_env`` as a table and the
fingerprint.

These are the version ranges scoring is *verified against* — deliberately looser
than any single install pin (that's the environment file's job). Drift outside
them silently breaks scoring. This module warns loudly at import rather than
letting a scored run be silently wrong.

``scikit-learn`` moved from 1.5 to 1.7.2 on 2026-09-10, matching the version
``language/environment_lock.yml`` already locked. The 1.5 pin had made four
registered benchmarks unrunnable — ``Pereira2018.{243,384}sentences-ridge``,
``Blank2014-ridge`` and ``Fedorenko2016-ridge`` all route through
``kfold='group'``, and upstream calls ``GroupKFold(shuffle=..., random_state=...)``,
parameters that only exist from 1.6.

The bump is score-neutral, which was checked rather than assumed:
``LogisticRegression(multi_class='multinomial')`` is still honoured in 1.7.2 and
returns bit-identical probabilities to 1.5.1 for both binary and multiclass
fits. sklearn's own warning says removal was planned for 1.7; it actually
slipped to **1.8**, which is why the upper bound is ``<1.8``. At 1.8 the
argument disappears and binary problems become proper binary logistic fits
(as if ``multi_class='ovr'``), which does move probabilities — measured on a
seeded 400x30 binary fit, mid-range values shift from 0.0019 to 0.0076.
Multiclass is unaffected. Crossing into 1.8 therefore needs the behavioral
readouts re-measured, and is a deliberate step rather than a version bump.

``transformers`` 5 is now supported. The two things that blocked it are handled:
``DynamicCache.to_legacy_cache`` was removed, so the KV sliding window selects a
cache API by shape (``slice_kv_cache``), and the image-processor class names were
rebound so the default moved from PIL to torchvision, which registrations pin
explicitly (``hf_compat.pin_image_processor``). Both were checked against 5.14:
GPT-2 features are bit-identical across the two majors, and the one model whose
processor default actually moved shifts its score by 0.038%.

Uses only ``importlib.metadata`` so ``brainscore_core`` stays free of heavy
dependencies (no torch/transformers import).
"""
import functools
import hashlib
import json
import os
import platform
import re
import sys
from importlib.metadata import version, PackageNotFoundError
from pathlib import Path
from typing import Collection, Dict, List, Optional, Tuple

__all__ = ["UNAVAILABLE", "bit_for_bit_differences", "check_env_bounds", "code_commit", "describe_env",
           "environment_distributions", "environment_fingerprint", "math_threads", "warn_on_drift"]

# (distribution name, ok(version_tuple) -> bool, human-readable bound)
_BOUNDS = [
    ("transformers", lambda v: (4, 57) <= (v[0], v[1]) < (6, 0), ">=4.57,<6"),
    ("scikit-learn", lambda v: (1, 7) <= (v[0], v[1]) < (1, 8), ">=1.7,<1.8"),
    ("numpy", lambda v: (1, 21) <= (v[0], v[1]) < (2, 0), ">=1.21,<2"),
    ("xarray", lambda v: (v[0], v[1], v[2]) == (2022, 3, 0), "==2022.3.0"),
]


def _parse(s):
    """Leading-numeric version tuple, padded to 3 fields. '5.5.0' -> (5, 5, 0)."""
    parts = []
    for field in s.split(".")[:3]:
        num = ""
        for ch in field:
            if ch.isdigit():
                num += ch
            else:
                break
        parts.append(int(num) if num else 0)
    while len(parts) < 3:
        parts.append(0)
    return tuple(parts)


def check_env_bounds() -> List[str]:
    """Return human-readable drift messages (empty if all bounds hold)."""
    drift = []
    for pkg, ok, expected in _BOUNDS:
        try:
            installed = version(pkg)
        except PackageNotFoundError:
            continue  # package not installed in this (e.g. core-only) env
        try:
            if not ok(_parse(installed)):
                drift.append(
                    f"{pkg}=={installed} is outside the UMI runtime "
                    f"compatibility bound ({expected})")
        except Exception:
            continue  # unparseable version string: don't block import
    return drift


def warn_on_drift() -> None:
    """Emit a RuntimeWarning if any dependency is outside its compatibility bound."""
    drift = check_env_bounds()
    if drift:
        import warnings
        warnings.warn(
            "Installed dependencies are outside UMI's runtime compatibility "
            "bounds (these are the versions scoring is verified against; the exact "
            "install pin is the environment file's job):\n  - "
            + "\n  - ".join(drift)
            + "\nScoring may be SILENTLY WRONG: for example, scikit-learn 1.8 drops "
            "LogisticRegression(multi_class=...), so binary behavioral-readout "
            "scores move without erroring. To fix, install with the pinned "
            "versions: run unified/install/setup.sh, or pip install with "
            "-c unified/install/v2-constraints.txt (see the unified README).",
            RuntimeWarning,
            stacklevel=2,
        )


def describe_env() -> List[Tuple[str, Optional[str], str, Optional[bool]]]:
    """Per-dependency status, including the ones that are fine.

    ``check_env_bounds`` reports only problems, which is what a warning needs.
    A user asking "is my environment right?" needs to see the passing rows too,
    otherwise silence is indistinguishable from nothing having been checked.

    :return: rows of ``(package, installed or None, expected, ok)`` where ``ok``
        is None for a package that is absent or has an unparseable version
    """
    rows = []
    for pkg, ok, expected in _BOUNDS:
        try:
            installed = version(pkg)
        except PackageNotFoundError:
            rows.append((pkg, None, expected, None))
            continue
        try:
            rows.append((pkg, installed, expected, bool(ok(_parse(installed)))))
        except Exception:
            rows.append((pkg, installed, expected, None))
    return rows


# The libraries whose versions can change the numbers of a score, and the four
# Brain-Score packages. Every key of ``software`` is the installed distribution
# name, as the package metadata spells it ("scikit-learn", "brainscore-core",
# "brainscore_vision"), never the import name. Read from the installed metadata:
# nothing is imported, so torch is never loaded here.
_SCORE_LIBRARIES = ("numpy", "torch", "transformers", "scikit-learn", "xarray")
_BRAINSCORE_PACKAGES = (("brainscore_core", "brainscore-core"), ("brainscore", "brainscore"),
                        ("brainscore_vision", "brainscore_vision"),
                        ("brainscore_language", "brainscore_language"))


def _normalized(name: str) -> str:
    """A distribution name in its normalized form (PEP 503): lower case, runs of ``-_.`` as ``-``."""
    return re.sub(r"[-_.]+", "-", name).lower()


UNAVAILABLE = "unavailable: "


def _source(distribution) -> str:
    """The source identity the installer recorded (``direct_url.json``, PEP 610), or ``''``.

    The commit of a package installed from a repository (``commit=<id>``); the
    location of an editable install (``editable=<url>``). A package from an index
    or a wheel file records neither.
    """
    text = distribution.read_text("direct_url.json")
    if not text:
        return ""
    record = json.loads(text)
    commit = (record.get("vcs_info") or {}).get("commit_id")
    if commit:
        return f" commit={commit}"
    if (record.get("dir_info") or {}).get("editable"):
        return f" editable={record.get('url')}"
    return ""


# The PYTHONPATH entries made absolute when this module is first imported (the start of a
# process, in practice), so a later change of the current directory does not move them.
_STARTUP_PYTHONPATH = [os.path.abspath(entry) for entry in os.environ.get("PYTHONPATH", "").split(os.pathsep) if entry]


def _key(path: str) -> str:
    return os.path.normcase(os.path.abspath(path))


def _pth_folders(site_folder: str) -> List[str]:
    """The folders named by the plain path lines of the ``.pth`` files in ``site_folder``.

    As ``site`` reads them at start: files in name order, blank and ``#`` lines skipped.
    A line that starts with ``import`` is neither run nor read.
    """
    import glob
    folders = []
    for pth in sorted(glob.glob(os.path.join(site_folder, "*.pth"))):
        try:
            with open(pth, encoding="utf-8", errors="replace") as file:
                lines = file.read().splitlines()
        except OSError:
            continue
        folders += [os.path.join(site_folder, line.rstrip()) for line in lines
                    if line.strip() and not line.startswith(("#", "import ", "import\t"))]
    return folders


def _environment_locations() -> List[str]:
    """The ``sys.path`` entries an import reads distributions from, in ``sys.path`` order.

    Only entries known at start count: the ``PYTHONPATH`` entries (``_STARTUP_PYTHONPATH``),
    the interpreter's site-packages folders, the user site when it is on, and the folders
    the plain path lines of their ``.pth`` files name. The order of ``sys.path`` is Python's
    own precedence (a virtual environment before the user site). An entry need not be a
    folder: an archive on ``PYTHONPATH`` is read as ``importlib.metadata`` reads it. Entries
    that code adds to ``sys.path`` later (a vendor folder inside a package, a test's folder)
    are not read, so the value does not depend on what was imported before.
    """
    import site
    sites = list(site.getsitepackages()) + ([site.getusersitepackages()] if site.ENABLE_USER_SITE else [])
    known = {_key(path) for path in _STARTUP_PYTHONPATH + sites + [f for s in sites for f in _pth_folders(s)]}
    seen, located = set(), []
    for entry in sys.path:
        if entry and _key(entry) in known and _key(entry) not in seen:
            seen.add(_key(entry))
            located.append(entry)
    return located


class _Unreadable(Exception):
    """Metadata of a distribution that cannot be read; the message is the reason."""


def environment_distributions() -> Dict[str, tuple]:
    """``{normalized name: (version, distribution)}`` of the distributions an import uses.

    The distributions of ``_environment_locations()``; for a name found more than once,
    the first in ``sys.path`` order counts, as an import uses it. The one inventory of the
    environment fingerprint and the doctor's lock section. Raises ``_Unreadable`` when the
    metadata of a distribution cannot be read or has no name.
    """
    from importlib.metadata import distributions
    first: Dict[str, tuple] = {}
    for distribution in distributions(path=_environment_locations()):
        try:
            name, version = distribution.metadata["Name"], distribution.version
        except Exception as error:
            raise _Unreadable(f"the metadata of a distribution cannot be read ({type(error).__name__}: {error})")
        if not name:
            raise _Unreadable(f"a distribution has no name (at {distribution.locate_file('')})")
        first.setdefault(_normalized(name), (version, distribution))
    return first


@functools.lru_cache(maxsize=1)
def environment_fingerprint() -> str:
    """SHA-256 of the sorted lines that name the Python, the platform and the distributions an import uses.

    One line ``python==<three numbers>``, one ``platform==<system> <machine>``, and per
    distribution ``<normalized name>==<version>``, followed by the commit of a package
    installed from a repository or the location of an editable install, when the
    installer recorded it. The distributions are those of ``environment_distributions()``
    (the ``sys.path`` entries known at start, first entry of a name in ``sys.path`` order).
    The four Brain-Score packages are left out, because ``code_commits`` names their code.
    Computed once per process; two processes of one environment with the same
    ``PYTHONPATH`` give the same value, whatever each imported before.

    Limit: an identity made of distributions cannot see a module with no metadata that
    shadows a distribution (a loose ``.py`` earlier on the path). Equal fingerprints are
    necessary for a bit-for-bit comparison; they are not a proof that every imported
    file is equal.

    Metadata that cannot be read gives ``'unavailable: <reason>'``, never a partial
    digest and never an exception: a finished score and the doctor keep running.
    Two scores are compared bit for bit only when their fingerprints are equal and
    not unavailable, their ``accelerator`` values are equal, their ``math_threads``
    records are equal and stated, and every code commit is known and equal
    (``'not imported'`` is a stated value: equal only to itself).
    """
    try:
        own = {_normalized(distribution) for _module, distribution in _BRAINSCORE_PACKAGES}
        lines = {f"python=={platform.python_version()}", f"platform=={platform.system()} {platform.machine()}"}
        for key, (version, distribution) in environment_distributions().items():
            if key not in own:
                lines.add(f"{key}=={version}{_source(distribution)}")
        return hashlib.sha256("\n".join(sorted(lines)).encode("utf-8")).hexdigest()
    except _Unreadable as error:
        return f"{UNAVAILABLE}{error}"
    except Exception as error:
        return f"{UNAVAILABLE}{type(error).__name__}: {error}"


def _accelerator() -> str:
    """The accelerator torch can use on this machine: the CUDA device name, ``'mps'`` or ``'cpu'``.

    The device each model part used is in the score's ``provenance``. Read only
    when torch is already imported (core never imports it); without torch
    nothing ran on an accelerator through it, so the value is ``'cpu'``.
    """
    torch = sys.modules.get("torch")
    try:
        if torch is not None and torch.cuda.is_available():
            return torch.cuda.get_device_name(torch.cuda.current_device())
        if torch is not None and torch.backends.mps.is_available():
            return "mps"
    except Exception:
        return "not stated"
    return "cpu"


def math_threads() -> str:
    """The threads of the math libraries of this process, as a sorted string such as ``'openblas=16,openmp=8,torch=8'``.

    One ``<library>=<count>`` entry for the torch intra-op threads (read only when
    torch is already imported; ``torch=absent`` otherwise, as core never imports it)
    and one for each BLAS or OpenMP pool that ``threadpoolctl`` reports (``pools=not stated``
    when it cannot be imported or fails). A string, like every other value of
    ``software``: it compares with ``==``, sorts, and a score file stores it. The count
    follows the CPU count unless ``OMP_NUM_THREADS`` and the like are set, and it
    changes the last digits of a score, so the comparison rule needs it. Never raises.
    """
    parts = []
    torch = sys.modules.get("torch")
    try:
        parts.append(f"torch={torch.get_num_threads()}" if torch is not None else "torch=absent")
    except Exception:
        parts.append("torch=not stated")
    try:
        from threadpoolctl import threadpool_info
        pools = [f"{pool['internal_api']}={pool['num_threads']}" for pool in threadpool_info()]
    except Exception:
        pools = ["pools=not stated"]
    return ",".join(sorted(parts + pools))


# The only texts a sentence of ``bit_for_bit_differences`` repeats, one form for each kind of
# entry. No form accepts a path or a network address (no ``/``, ``\``, ``@`` or free dot or colon).
_SHOWN = {
    "accelerator": r"cpu|mps|cuda(:[0-9]{1,3})?|(NVIDIA|Tesla|Quadro|GeForce|TITAN|GRID|AMD|Radeon|Intel)"
                   r"[A-Za-z0-9 ()-]{0,60}( [0-9]{1,2}g\.[0-9]{1,3}gb)?",
    "commit": r"not imported|[0-9a-f]{7,64}",
    "environment_fingerprint": r"[0-9a-f]{64}",
    "math_threads": r"[a-z]{1,12}=([0-9]{1,5}|absent)(,[a-z]{1,12}=([0-9]{1,5}|absent)){0,31}",
    "package": r"[A-Za-z_][A-Za-z0-9_]{0,63}",
}


def _is_shown(kind: str, text) -> bool:
    return isinstance(text, str) and re.fullmatch(_SHOWN[kind], text) is not None


def bit_for_bit_differences(first: dict, second: dict, commits_left_out: Collection[str] = ()) -> Tuple[str, ...]:
    """Why two score ``attrs`` mappings may not be compared bit for bit; empty when they may.

    One sentence for each entry that differs or is not stated, sorted by the name of the
    entry (the rule of ``environment_fingerprint``). ``environment_fingerprint``,
    ``accelerator`` and ``math_threads`` must be equal and stated (a record missing or with
    a ``not stated`` part never counts), and every code commit known and equal.
    ``'not imported'`` is a stated value: two records that both state it for a package are
    equal for that package, and it is not equal to a commit; None (unknown) is never
    comparable. ``commits_left_out`` names packages whose commits are not compared (a caller
    that compares them itself); with names given, records with no other commit are comparable.
    The values are compared as they are, but a sentence repeats only text of a known form
    (``_SHOWN``): any other value or package name can hold a path or an address, so a fixed
    label stands in its place.
    """
    def stated(value):
        return isinstance(value, str) and "not stated" not in value and not value.startswith(UNAVAILABLE)

    def difference(name, kind, values, known, hint=""):
        sides = [side for side, value in zip(("first", "second"), values) if not known(value)]
        if sides:
            return [f"{name}: not stated in the {' and the '.join(sides)} score."]
        if values[0] == values[1]:
            return []
        a, b = (repr(value) if _is_shown(kind, value) else "a value that is not shown" for value in values)
        return [f"{name}: {a} and {b}.{hint}"]

    software = [attrs.get("software") or {} for attrs in (first, second)]
    commits = [{package: commit for package, commit in (attrs.get("code_commits") or {}).items()
                if package not in commits_left_out} for attrs in (first, second)]
    accelerators, fingerprints, threads = ([entry.get(key) for entry in software] for key in
                                           ("accelerator", "environment_fingerprint", "math_threads"))
    found = difference("accelerator", "accelerator", accelerators, stated,
                       " 'cpu' is also written when torch was not imported." if "cpu" in accelerators else "")
    if not (commits[0] or commits[1] or commits_left_out):
        found.append("code_commits: not stated in the first and the second score.")
    for package in sorted({*commits[0], *commits[1]}, key=str):
        name = package if _is_shown("package", package) else "a package that is not shown"
        values = [entry.get(package) for entry in commits]
        found += difference(f"code_commits of {name}", "commit", values, lambda commit: commit is not None,
                            " One run imported the package and the other did not." if "not imported" in values else "")
    found += difference("environment_fingerprint", "environment_fingerprint", fingerprints, stated)
    found += difference("math_threads", "math_threads", threads, stated)
    return tuple(found)


def _installed(distribution: str) -> Optional[str]:
    """The installed version, or None for any failure (absent, or a broken ``.dist-info``)."""
    try:
        return version(distribution)
    except Exception:
        return None


def _project_folder(directory: Path) -> Optional[Path]:
    """The folder that holds the package's ``pyproject.toml`` or ``setup.py``: the package folder or its parent."""
    for folder in (directory, directory.parent):
        if (folder / "pyproject.toml").is_file() or (folder / "setup.py").is_file():
            return folder
    return None


def code_commit(directory: Path) -> Optional[str]:
    """The commit of the checkout that holds the package in ``directory``; None if there is none.

    Only the package's own project folder is looked at, never a folder above it:
    a package installed inside a virtual environment that sits in an unrelated
    repository must not report that repository's commit. A copy without
    ``.git`` (an archive) states its commit in a file ``COMMIT`` in the project
    folder, written when the archive is made (``git rev-parse HEAD > COMMIT``);
    only a 40-character hexadecimal commit counts. Any failure gives None, so a
    stamp never loses a finished score.
    """
    try:
        folder = _project_folder(Path(directory))
        if folder is None:
            return None
        dot_git = folder / ".git"
        if dot_git.is_file():           # a worktree: ".git" names the git folder, maybe relative
            target = Path(dot_git.read_text().split("gitdir:", 1)[-1].strip())
            git_dir = target if target.is_absolute() else (dot_git.parent / target).resolve()
        elif dot_git.is_dir():
            git_dir = dot_git
        else:
            stated = folder / "COMMIT"
            commit = stated.read_text().strip() if stated.is_file() else ""
            return commit if len(commit) == 40 and all(c in "0123456789abcdef" for c in commit) else None
        head = (git_dir / "HEAD").read_text().strip()
        if not head.startswith("ref:"):
            return head
        ref = head[4:].strip()
        common = git_dir / "commondir"
        roots = [git_dir] + ([(git_dir / common.read_text().strip()).resolve()]
                             if common.is_file() else [])
        for root in roots:
            if (root / ref).is_file():
                return (root / ref).read_text().strip()
            packed = root / "packed-refs"
            if packed.is_file():
                for line in packed.read_text().splitlines():
                    if line.endswith(" " + ref):
                        return line.split(" ", 1)[0]
    except Exception:
        return None
    return None


def _score_environment() -> Dict[str, Dict[str, Optional[str]]]:
    """``{'software': {name: version}, 'code_commits': {package: commit}}`` for a score's attrs.

    Versions come from the installed metadata (None when absent). A commit is
    read only for a Brain-Score package already imported, from the checkout its
    files are in (None, unknown, outside a git checkout); a package the process did
    not import states ``'not imported'``. The installed version of an editable
    package does not say which checkout runs. ``software`` also has
    ``environment_fingerprint`` (every installed package and version) and
    ``accelerator`` (the accelerator torch can use) and ``math_threads`` (the threads of
    the math libraries).
    """
    software = {"python": platform.python_version()}
    software.update({name: _installed(name) for name in _SCORE_LIBRARIES})
    software.update({distribution: _installed(distribution)
                     for _module, distribution in _BRAINSCORE_PACKAGES})
    software["environment_fingerprint"] = environment_fingerprint()
    software["accelerator"] = _accelerator()
    software["math_threads"] = math_threads()
    commits = {}
    for module_name, _distribution in _BRAINSCORE_PACKAGES:
        module = sys.modules.get(module_name)
        path = getattr(module, "__file__", None)
        if module is None:
            commits[module_name] = "not imported"
        else:
            commits[module_name] = code_commit(Path(path).resolve().parent) if path else None
    return {"software": software, "code_commits": commits}
