"""
Extraction-plan memory pre-check for Brain-Score.

Estimates whether a (model, benchmark) pair will fit in memory BEFORE the run,
so a benchmark can't OOM after hours of computation. The estimate is *computed*
from a plan — ``n_stimuli x n_features x dtype`` for the activation matrix plus
an analytic metric-workspace term — not extrapolated from a measured probe run.

Why not a measured probe (the previous design): running one probe extraction and
scaling its RSS to the full run is unsound. The benchmark frequently calls
``process()`` on a different / filtered stimulus set than the probe (e.g. Lahner
expands clips to frames), the plain-preprocessor path isn't cached, and a probe
crash disabled the guard entirely (fail-open). The only thing a probe genuinely
tells us is the recording layer's feature width — which is *stimulus-invariant*,
so a single-stimulus probe (or an explicit ``feature_dim`` / ``expected_feature_dim``
declaration) suffices, and everything else is arithmetic.

What it reads from a benchmark (listed for authors in the unified benchmark guide):
``stimulus_set``, ``train_assembly``, ``test_assembly``, ``expected_n_presentations``,
``n_targets``, ``alpha_coord``, ``expected_feature_dim``, ``region``, ``timebins``,
``requested_output_channels``, ``execution_plan`` and ``identifier``. Stated exception
(rule 2.2): Brain-Score 2.0 benchmarks keep their sizes in the private ``_assembly`` and
``_similarity_metric``, which cannot be edited, so those two are read as well.

Cross-platform: CUDA (torch.cuda), MPS (psutil), CPU (psutil).
brainscore_core stays free of heavy dependencies -- torch is optional.
"""

import logging
import resource
import sys
import warnings
from pathlib import Path
from typing import Optional

from brainscore_core.execution_plan import ExecutionPlan, _positive_int as _validate_positive_int
from brainscore_core.contract import Subject

logger = logging.getLogger('brainscore_core.memory')

class MemoryError(Exception):
    """Raised when estimated memory exceeds available resources.

    Limit: the name is also the name of a built-in exception. Refer to this class through
    its module (``brainscore_core.memory.MemoryError``); code that must catch the built-in
    one in a module that imports this class writes ``builtins.MemoryError``.
    """


def get_available_memory() -> int:
    """
    Returns available memory in bytes. Cross-platform.

    - NVIDIA GPU: uses torch.cuda.mem_get_info()
    - Apple Silicon MPS and CPU only: the host memory, as ``get_host_available_memory`` reads it (MPS
      shares unified memory), so a control group's limit counts here too
    """
    try:
        import torch
        if torch.cuda.is_available():
            free, total = torch.cuda.mem_get_info()
            return free
    except ImportError:
        pass
    return get_host_available_memory()


def get_host_available_memory() -> int:
    """Available HOST (system) RAM in bytes: the host's available memory (psutil), or less when the process
    runs in a control group with a memory limit (a container, an AWS Batch job): then the smaller of the two,
    the group's room being its limit minus its working set (``_cgroup_available``). With no limit (or no
    control group, as on macOS) the result is the host's available memory, as before.

    The extraction-plan estimate models host-side numpy/sklearn arrays (the
    activation matrix and the metric design matrix), so it must be compared
    against host RAM — not GPU VRAM. ``get_available_memory`` returns free VRAM
    when CUDA is present, which is the wrong budget for the host-side plan (and
    the plan does NOT model the GPU forward-pass working set — that is a separate,
    unmodeled OOM failure mode).
    """
    import psutil
    available = psutil.virtual_memory().available
    room = _cgroup_available()
    return available if room is None else min(available, room)


_PROC_CGROUP = Path('/proc/self/cgroup')
_CGROUP_ROOT = Path('/sys/fs/cgroup')


def _cgroup_available() -> Optional[int]:
    """The memory the control group of this process may still use, in bytes, or None (``_cgroup_limit``)."""
    group = _cgroup_limit()
    return None if group is None else group[0]


def _cgroup_limit() -> Optional[tuple]:
    """``(room, limit, working set)`` in bytes of the group level with the least room, or None when no group of the
    process (nor an ancestor) has a limit. cgroup v2 (``0::<path>``: ``memory.max``, ``memory.current``) and v1
    (the ``memory`` controller: ``memory.limit_in_bytes``, ``memory.usage_in_bytes``; a limit at or above the
    host's memory is no limit). The use is the working set: the usage minus the inactive file cache, which the
    kernel reclaims before it kills (``inactive_file`` / ``total_inactive_file`` in ``memory.stat``). Each level
    from the group to the root of the mount counts; the smallest room wins. Unreadable files: no limit."""
    try:
        lines = _PROC_CGROUP.read_text().splitlines()
    except OSError:
        return None
    rooms = []
    for line in lines:
        number, controllers, path = (line.split(':', 2) + ['', ''])[:3]
        if number == '0' and controllers == '':                   # v2
            base, names = _CGROUP_ROOT, ('memory.max', 'memory.current', 'inactive_file')
        elif 'memory' in controllers.split(','):                    # v1
            base, names = _CGROUP_ROOT / 'memory', ('memory.limit_in_bytes', 'memory.usage_in_bytes',
                                                    'total_inactive_file')
        else:
            continue
        parts = [part for part in path.strip().split('/') if part]
        # The levels of the group, deepest first; in a container the group's path is often not under the mount,
        # whose root is then the container's own group.
        for depth in range(len(parts), -1, -1):
            room = _room(base.joinpath(*parts[:depth]), *names)
            if room is not None:
                rooms.append(room)
    return min(rooms) if rooms else None


def _cgroup_note(available: int) -> str:
    """A sentence for the memory check's messages when the control group's limit gives ``available``; '' else."""
    group = _cgroup_limit()
    if group is None or group[0] > available:
        return ''
    room, limit, working = group
    return (f" The control group of this process limits it: limit {limit / 1e9:.1f} GB, working set "
            f"{working / 1e9:.1f} GB, room {room / 1e9:.1f} GB (less than the host's free memory).")


def _room(folder: Path, limit_name: str, usage_name: str, inactive_name: str) -> Optional[tuple]:
    """``(limit minus working set, limit, working set)`` of one group folder, or None (no folder, no limit,
    unreadable)."""
    try:
        limit = (folder / limit_name).read_text().strip()
        usage = int((folder / usage_name).read_text().strip())
    except (OSError, ValueError):
        return None
    if limit == 'max':
        return None
    try:
        limit = int(limit)
    except ValueError:
        return None
    import psutil
    if limit >= psutil.virtual_memory().total:                    # v1 writes a huge number for no limit
        return None
    inactive = 0
    try:
        for line in (folder / 'memory.stat').read_text().splitlines():
            key, _, value = line.partition(' ')
            if key == inactive_name:
                inactive = int(value)
    except (OSError, ValueError):
        pass
    working = max(0, usage - inactive)
    return max(0, limit - working), limit, working


def get_peak_memory() -> int:
    """
    Returns peak memory usage in bytes since last reset.
    Cross-platform.
    """
    try:
        import torch
        if torch.cuda.is_available():
            return torch.cuda.max_memory_allocated()
    except ImportError:
        pass

    import psutil
    return psutil.Process().memory_info().rss


def reset_peak_memory() -> None:
    """Reset peak memory tracking."""
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
    except ImportError:
        pass


def _get_peak_rss() -> int:
    """Cross-platform peak RSS (high-water mark) in bytes.

    Uses resource.getrusage which tracks the maximum RSS since process start.
    This captures transient spikes that psutil.Process().memory_info().rss misses
    (RSS is point-in-time, peak RSS is the all-time max).

    Linux: ru_maxrss is in KB. macOS: ru_maxrss is in bytes.
    """
    maxrss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == 'linux':
        return maxrss * 1024
    return maxrss


def _detect_metric_category(benchmark) -> str:
    """
    Detect the benchmark's metric category from its identifier and attributes.

    Returns one of: 'ridgecv', 'ridge', 'pls', 'rsa', 'behavioral'.
    """
    bench_id = getattr(benchmark, 'identifier', '')
    bench_id_lower = bench_id.lower()

    # Check identifier suffixes (most reliable signal)
    if 'ridgecv' in bench_id_lower:
        return 'ridgecv'
    if 'ridge' in bench_id_lower:
        return 'ridge'
    if 'rdm' in bench_id_lower or 'rsa' in bench_id_lower:
        return 'rsa'
    if 'pls' in bench_id_lower:
        return 'pls'

    # Check for neural vs behavioral by looking for assemblies
    has_assembly = (hasattr(benchmark, '_assembly')
                    or hasattr(benchmark, 'train_assembly'))
    if not has_assembly:
        return 'behavioral'

    # Default: assume PLS (most common neural metric)
    return 'pls'


def _get_n_targets(benchmark) -> int:
    """Read actual neuroid/voxel count from the benchmark's assembly.

    If the benchmark fits per-subject (alpha_coord), returns the per-subject
    count (total / n_subjects) since subjects are fitted sequentially.
    """
    n_targets = None
    assembly = None
    for attr in ('_assembly', 'train_assembly', 'test_assembly'):
        assembly = getattr(benchmark, attr, None)
        if assembly is not None:
            sizes = getattr(assembly, 'sizes', None)
            if sizes is not None and 'neuroid' in sizes:
                n_targets = sizes['neuroid']
                break
    if n_targets is None:
        n_targets = getattr(benchmark, 'n_targets', 100)
        if n_targets is None:
            n_targets = 100
    n_targets = int(n_targets)

    # If benchmark fits per-subject, the metric only processes one subject's
    # neuroids at a time. Approximate per-subject count by dividing total.
    alpha_coord = getattr(benchmark, 'alpha_coord', None)
    if alpha_coord and assembly is not None:
        try:
            import numpy as np
            n_subjects = len(np.unique(assembly[alpha_coord].values))
            if n_subjects > 1:
                n_targets = int(np.ceil(n_targets / n_subjects))
        except Exception:
            pass  # fall back to full n_targets

    return int(n_targets)


def _get_n_stimuli(benchmark) -> int:
    """Get total stimulus count from the benchmark."""
    # Direct attribute
    stimulus_set = getattr(benchmark, 'stimulus_set', None)
    if stimulus_set is not None and len(stimulus_set) > 0:
        return len(stimulus_set)
    # From assemblies
    for attr in ('_assembly', 'train_assembly'):
        assembly = getattr(benchmark, attr, None)
        if assembly is not None:
            stim = getattr(assembly, 'stimulus_set', None)
            if stim is not None:
                return len(stim)
    return 0


def _get_n_alphas(benchmark) -> int:
    """Read the RidgeCV alpha grid size from the benchmark or its metric."""
    # Check for ALPHA_LIST or alpha_list on the benchmark's module
    for attr in ('_similarity_metric', 'similarity_metric', 'metric'):
        metric = getattr(benchmark, attr, None)
        if metric is not None:
            alphas = getattr(metric, 'alphas', None)
            if alphas is not None:
                return len(alphas)
    # Default RidgeCV grid in brain-score benchmarks
    return 115


SAFETY_FACTORS = {
    'pls': 1.5,
    'ridge': 2.0,
    'ridgecv': 3.0,
    'rsa': 2.0,
    'behavioral': 1.2,
}


def estimate_metric_memory(benchmark, n_features: Optional[int] = None,
                           n_stimuli: Optional[int] = None,
                           category: Optional[str] = None) -> int:
    """
    Estimate memory required for the benchmark's metric computation.

    Metric-aware: reads the actual target count and metric type from the
    benchmark to produce realistic estimates instead of using hardcoded defaults.

    Memory scaling by metric type:
    - PLS:      O(S * F * n_components + S * T)         ~small
    - Ridge:    O(F^2 + F * T + S * T)                  ~moderate
    - RidgeCV:  O(F^2 * A + S * T * A)                  ~large (A=n_alphas)
    - RSA:      O(S^2)                                   ~quadratic in stimuli
    - Behavioral: negligible

    Args:
        benchmark: the benchmark to estimate for.
        n_features: actual model feature dimension from probe. If None,
            falls back to benchmark.expected_feature_dim or 1000. This is
            critical because models with region_layer_map skip PCA, so
            features can be 9K (alexnet) to 148K+ (ViT-L).
        n_stimuli: number of observations the metric fits over. If None, reads
            the raw stimulus-set length — but callers that know the real
            processed cardinality (row-expanding benchmarks) must pass it, or the
            metric term silently uses the raw count while extraction uses the
            expanded one.
        category: metric category override ('pls'/'ridge'/'ridgecv'/'rsa'/
            'behavioral'). If None, inferred from the benchmark identifier — which
            can be wrong (an id without 'ridge' that scores with ridge).

    Returns estimate in bytes.
    """
    if category is None:
        category = _detect_metric_category(benchmark)
    if n_stimuli is None:
        n_stimuli = _get_n_stimuli(benchmark)
    n_targets = _get_n_targets(benchmark)
    if n_features is None:
        n_features = getattr(benchmark, 'expected_feature_dim', 1000)

    if category == 'behavioral' or n_stimuli == 0:
        return 0

    if category == 'rsa':
        # Dissimilarity matrix: S x S float64, plus model RDM
        rdm_size = n_stimuli * n_stimuli * 8
        return rdm_size * 2  # neural RDM + model RDM

    # sklearn converts float32 inputs to float64 internally.
    # All metric arrays use 8 bytes per element.
    bytes_per_element = 8

    # Shared: design and target matrices
    design = n_stimuli * n_features * bytes_per_element
    target = n_stimuli * n_targets * bytes_per_element

    if category == 'pls':
        # PLS.fit: centered copy of X + deflated copy + loadings/components
        # Cross-validation (10-fold): sortby creates a copy of train split
        n_components = 25
        centered = design  # centered copy of X
        components = n_features * n_components * bytes_per_element
        coef = n_features * n_targets * bytes_per_element  # coefficient matrix
        cv_sortby = int(n_stimuli * 0.9) * n_features * bytes_per_element  # sortby copy
        return design + target + centered + components + coef + cv_sortby

    if category == 'ridge':
        # Ridge: sklearn uses dual formulation when n_samples < n_features,
        # so Gram is min(S, F)², not F².
        # coef_dual = (S, T_per_subject), coef = X.T @ coef_dual = (F, T_per_subject)
        gram_dim = min(n_stimuli, n_features)
        gram = gram_dim * gram_dim * bytes_per_element
        centered = design  # centered copy of X
        coef = n_features * n_targets * bytes_per_element
        return gram + design + target + centered + coef

    if category == 'ridgecv':
        # RidgeCV: dual Gram + LOO predictions across A alphas
        n_alphas = _get_n_alphas(benchmark)
        gram_dim = min(n_stimuli, n_features)
        gram = gram_dim * gram_dim * bytes_per_element
        centered = design
        loo_predictions = n_stimuli * n_targets * n_alphas * bytes_per_element
        return gram + design + target + centered + loo_predictions

    # Fallback
    return design + target + design * 3


# Activations are extracted in float32; sklearn upcasts to float64 inside the
# metric (that upcast is accounted for separately in estimate_metric_memory).
ACTIVATION_DTYPE_BYTES = 4
# The forward-pass transient (raw inputs + per-batch intermediates held while the
# feature matrix accumulates) on top of the held activation matrix. A ceiling, not
# a measurement — ponytail: bump if a model's per-batch working set dwarfs its
# output matrix (very wide intermediate layers).
EXTRACTION_TRANSIENT_FACTOR = 1.5
# Slack over the analytic metric term for allocator fragmentation + temporaries.
PIPELINE_OVERHEAD = 1.2


def _safe_getattr(obj, name):
    """getattr that returns None instead of propagating a *load* failure — some
    benchmarks expose ``stimulus_set`` as a property that loads (and can fail to
    load) data, and the memory pre-flight must not crash the run over that. A real
    ``MemoryError`` is re-raised (swallowing it would hide the exact OOM the
    pre-flight exists to surface)."""
    import builtins
    try:
        return getattr(obj, name, None)
    except builtins.MemoryError:
        raise
    except Exception:
        return None


def _get_benchmark_stimulus_set(benchmark):
    """Resolve the benchmark's stimulus set (direct attr or via an assembly).

    Defensive: a stimulus_set whose lazy load raises resolves to None (the plan
    path may not need it, and the best-effort path skips cleanly)."""
    stimulus_set = _safe_getattr(benchmark, 'stimulus_set')
    if stimulus_set is not None:
        return stimulus_set
    for attr in ('_assembly', 'train_assembly'):
        assembly = _safe_getattr(benchmark, attr)
        if assembly is not None:
            stimulus_set = _safe_getattr(assembly, 'stimulus_set')
            if stimulus_set is not None:
                return stimulus_set
    return None


def _get_execution_plan(benchmark) -> Optional[ExecutionPlan]:
    """Return the benchmark's declared ExecutionPlan (attribute or zero-arg
    method/property), or None if it declares none."""
    plan = getattr(benchmark, 'execution_plan', None)
    if plan is None:
        return None
    if callable(plan):
        plan = plan()
    if plan is not None and not isinstance(plan, ExecutionPlan):
        raise TypeError(
            f"benchmark.execution_plan must be an ExecutionPlan (or return one), "
            f"got {type(plan).__name__}")
    return plan


def _probe_regions(model, benchmark):
    """Regions to try recording for the probe, in order.

    The benchmark's own ``.region`` if it exposes one; otherwise the regions of
    the neural output channels the benchmark requests, or that the subject
    declares, tried ONE AT A TIME (never all at once — recording every region
    would sum several layers and inflate the feature width, and would request a
    modality a single-tower wrapper can't serve). A model's ``region_layer_map``
    order is kept when it has one. ``[None]`` means no neural output is declared
    (e.g. a behavioral subject) — nothing to probe.

    A subject that declares ``probe_safe_regions`` (the regions it can record
    without first running work the benchmark may never ask for, e.g. a legacy
    model's lazy layer search) is probed only at those regions when the
    benchmark does not name what it measures.
    """
    region = getattr(benchmark, 'region', None)
    if region is not None:
        return [region]
    region_map = getattr(model, 'region_layer_map', None)
    channels = getattr(benchmark, 'requested_output_channels', None)
    if channels is None:
        channels = model.out_channels
        # Optional public declaration; subjects without it keep this fallback.
        probe_safe = getattr(model, 'probe_safe_regions', None)
        if probe_safe is not None:
            probe_safe = set(probe_safe)
            channels = {channel for channel in channels
                        if channel.startswith('neural:') and channel.split(':', 1)[1] in probe_safe}
    regions = [channel.split(':', 1)[1] for channel in sorted(channels)
               if channel.startswith('neural:')]
    if region_map:
        declared = set(regions)
        regions = ([r for r in region_map if r in declared]
                   + [r for r in regions if r not in region_map])
    return regions or [None]



def _isolate_probe_identifier(probe_stimuli, stimulus_set):
    """Give the one-stimulus probe its own activation-cache identity.

    Slicing a StimulusSet keeps the parent's ``identifier``, and activation
    caches are keyed on that identifier rather than on the rows. Sharing it makes
    the probe and the real run collide in both directions: with a cold cache the
    probe stores a one-row assembly that the full run then reads back, and with a
    warm cache the probe reads the full assembly. Either way the presentation
    dimension does not match the stimulus set and packaging raises.

    Renaming the probe keeps the two runs in separate cache entries. Returns the
    input untouched if it carries no identifier to rename.
    """
    parent_identifier = getattr(stimulus_set, 'identifier', None)
    if parent_identifier is None or probe_stimuli is stimulus_set:
        return probe_stimuli
    try:
        probe_stimuli.identifier = f'{parent_identifier}-memory-probe'
    except Exception:
        pass
    return probe_stimuli


def _probe_feature_dim(model, benchmark, stimulus_set,
                       recording_target=None, probe_stimuli=None, layers_per_pass=None, found=None):
    """Discover the recording-layer feature width from ONE stimulus.

    Feature width is stimulus-invariant (the layer's channel count), so one
    stimulus gives it without extrapolating any memory measurement.

    A declared ``recording_target`` records exactly that region (not the first that
    happens to work), and ``probe_stimuli`` supplies an input of the shape the
    benchmark actually processes (e.g. one frame for a video-expanding benchmark),
    so an image-only model isn't handed a raw video row. Without them, records a
    SINGLE region at a time (see _probe_regions) over the raw stimulus set.

    The width is the count of neuroids (``_neuroid_size``) of the largest answer the benchmark holds at
    one time: the whole answer, or with ``layers_per_pass`` the largest part (the probe then asks the answer
    in parts, as the run does, and keeps no part: a source that keeps no history).

    ``found`` (a dict, optional) receives ``probed`` (True) and ``itemsize``: the bytes of one value of the
    response of the probe that gave the width (4 for float32, 2 for a half-precision model).

    Returns (n_features, region_used), or (None, reason) when no region yields a
    readable width: the check then makes no estimate, says so in one warning line
    (the guard is OFF, not "safe"), and gives the reason to its caller.
    """
    if probe_stimuli is not None:
        # A copy gets the new name, so the plan's own table keeps its name.
        one = _isolate_probe_identifier(probe_stimuli.copy(), probe_stimuli)
    else:
        try:
            one = stimulus_set.iloc[:1] if hasattr(stimulus_set, 'iloc') else stimulus_set[:1]
        except Exception:
            one = stimulus_set
        one = _isolate_probe_identifier(one, stimulus_set)
    from brainscore_core.streaming_helpers import neural_response
    time_bins = getattr(benchmark, 'timebins', None)
    regions = ([recording_target] if recording_target is not None
               else _probe_regions(model, benchmark))
    if regions == [None]:
        # No neural region to record for this probe (for example a behavior benchmark with no
        # region and no declared width): the width cannot be measured here. Not a failure of a
        # probe, so one line and no traceback; the run still holds whatever features it uses.
        undeclared = getattr(benchmark, 'requested_output_channels', None) is None
        logger.warning(
            "Memory estimate not made: no neural region (neural:<region>) is available for the "
            "feature-width probe of benchmark %r%s, so memory is not guarded for this run. To "
            "estimate anyway, declare the width: check_memory(model, benchmark, feature_dim=...), "
            "or expected_feature_dim on the benchmark or feature_dim on the model.",
            getattr(benchmark, 'identifier', type(benchmark).__name__),
            ' (the subject declares no probe_safe_regions)' if undeclared else '')
        return None, 'no neural region to probe for the feature width'
    last_error = None
    for region in regions:
        # One session through participate, the same way every subject is
        # evaluated; no probing of the subject's methods or class.
        try:
            if layers_per_pass is None:
                result = neural_response(model, one, [f'neural:{region}'], time_bins=time_bins)
            else:
                result = _largest_part(model, one, f'neural:{region}', time_bins, layers_per_pass)
        except Exception as e:
            last_error = e
            continue
        shape = getattr(result, 'shape', None)
        width = None
        # The neuroids, not the last axis (an answer may end with its time bins), with or without parts.
        if shape is not None and len(shape) >= 2 and _neuroid_size(result) > 0:
            width = _neuroid_size(result)
        if width is not None:
            dtype = getattr(result, 'dtype', None)
            if found is not None:
                found['probed'] = True
                if getattr(dtype, 'kind', None) in ('f', 'i', 'u', 'c'):
                    found['itemsize'] = int(dtype.itemsize)     # of the probe that gave the width
            return width, region
        last_error = (f"probe returned shape {shape!r} "
                      f"(need >=2 dims and a positive feature width)")
    logger.warning(
        "Memory pre-flight could NOT run: no region yielded a readable feature "
        "width (last error: %s), so no estimate was made and the OOM guard is OFF "
        "for this run. To estimate anyway, call check_memory(model, benchmark, "
        "feature_dim=...); to silence this, pass check_mem=False to score().",
        last_error,
    )
    return None, f'the feature-width probe failed: {last_error}'


def _largest_part(model, stimuli, channel, time_bins, layers_per_pass):
    """The largest part of the answer on ``channel``, asked in parts; no other part is kept."""
    from brainscore_core.streaming_helpers import stimulus_session
    session = stimulus_session(stimuli, [channel], time_bins=time_bins, layers_per_pass=layers_per_pass)
    session.source.history_limit = 0
    largest = {}

    def keep(event):
        size = _neuroid_size(event.payload)
        if size > largest.get('size', -1):
            largest.update(size=size, payload=event.payload)
    with session.observe(on_output=keep):
        model.participate(session)
    return largest.get('payload')


def _neuroid_size(payload) -> int:
    """The count of neuroids of a neural answer: its ``neuroid`` axis, else the last axis of a raw array."""
    sizes = getattr(payload, 'sizes', None)
    if sizes is not None and 'neuroid' in sizes:
        return int(sizes['neuroid'])
    shape = getattr(payload, 'shape', ())
    return int(shape[-1]) if len(shape) else 0


def _held_item_size(probed: Optional[int], declared: int, states_copies: bool) -> int:
    """The bytes of one held value: the probed item size when it is larger than the default 4, or smaller and
    the plan states the copies it makes (``part_copy_bytes``); a plan's own value other than 4 always."""
    if probed is None or declared != ACTIVATION_DTYPE_BYTES:
        return declared
    if probed > declared or states_copies:
        return probed
    return declared


def _resolve_feature_dim(model, benchmark, feature_dim, stimulus_set, found=None):
    """Resolve the model's per-stimulus feature width, preferring a declaration
    over a probe. Returns (n_features, source); n_features is None if unresolved."""
    if feature_dim is not None:
        return _validate_positive_int(feature_dim, 'feature_dim'), 'feature_dim argument'
    for obj, attr in ((benchmark, 'expected_feature_dim'), (model, 'feature_dim')):
        declared = getattr(obj, attr, None)
        if declared is not None:  # is-not-None, so a declared 0 errors (not skipped)
            name = f'{type(obj).__name__}.{attr}'
            return _validate_positive_int(declared, name), name
    dim, detail = _probe_feature_dim(model, benchmark, stimulus_set, found=found)
    return (dim, 'single-stimulus probe') if dim is not None else (None, detail)


def _get_n_presentations(benchmark, stimulus_set):
    """How many rows the model will actually process, and whether it is declared.

    ``len(stimulus_set)`` is only a rough proxy: benchmarks that expand each row
    (video -> per-TR frames in Algonauts / Lahner) process MORE, while ones that
    filter to relevant event IDs (time-resolved Lahner) process FEWER. A benchmark
    can declare the true count via ``expected_n_presentations``; otherwise we use
    the raw length and flag the whole estimate approximate.

    Returns (n_presentations, declared: bool).
    """
    declared = getattr(benchmark, 'expected_n_presentations', None)
    if declared is not None:
        return _validate_positive_int(declared, 'expected_n_presentations'), True
    return len(stimulus_set), False


def check_memory(
    model: 'Subject',
    benchmark,
    safety_factor: Optional[float] = None,
    feature_dim: Optional[int] = None,
) -> str:
    """
    Memory pre-flight. Raise when the estimated host-RAM peak exceeds available
    RAM. The estimate is compared against HOST RAM only (the plan models host-side
    numpy/sklearn arrays); the GPU forward-pass working set is a separate,
    unmodelled failure mode. The raise is always override-able with
    ``check_mem=False``.

    Two paths differ only in how well-grounded the *shapes* are; the *peak model*
    on top (a coarse extraction-transient factor, sklearn-workspace formulas, an
    allocator slack factor) is heuristic on BOTH:

    DECLARED — when the benchmark declares an ``ExecutionPlan`` (attribute or
    zero-arg method; see brainscore_core.execution_plan). The real processed
    cardinality, metric observation count, metric (post-compression) width, dtype,
    and metric category come from the benchmark instead of ``len(stimulus_set)`` +
    identifier inference — removing the order-of-magnitude errors. The one
    model-dependent quantity, the raw feature width, is declared or soundly probed
    (it is stimulus-invariant; the plan can name the ``recording_target`` and
    ``probe_stimuli`` so the probe records the right layer with an input the model
    can process). The estimate is DECLARED-grounded — much better, but not exact:
    ``metric_feature_width`` may be an upper bound, and the workspace factors above
    are still heuristic.

    BEST-EFFORT — when no plan is declared. ``n_presentations`` falls back to
    ``benchmark.expected_n_presentations`` or ``len(stimulus_set)`` (which
    over-counts row-filtering benchmarks and under-counts row-expanding ones), and
    ``n_features`` to a probe / ``expected_feature_dim`` / ``model.feature_dim``.
    Every result on this path is flagged APPROXIMATE.

    Skips (loudly) when no feature width can be resolved — e.g. a subject that
    only configures recording inside the benchmark's ``__call__`` and the plan
    supplies no ``probe_stimuli`` (the guard is OFF for that run, not "safe").
    The plan's ``probe_stimuli`` can be a function of the subject when the input a
    benchmark shows depends on the subject (clips or frames, sound).

    Returns ``'estimated'`` when an estimate was made, else ``'not run: <reason>'``;
    the three ``score()`` functions record it as ``attrs['memory_check']``.

    :param model: the model to check
    :param benchmark: the benchmark to check against
    :param safety_factor: unused, kept for API compatibility.
    :param feature_dim: optional explicit raw feature width (positive int): the neuroids of the
        largest answer the benchmark holds at one time (one part when the plan states
        ``layers_per_pass``), as a probe measures it. Fills the raw width whether or not a
        plan is declared — it does NOT disable a plan.
    """
    probed = {}                                     # the item size of the probed response, when probed

    # Resolve the plan first (so an invalid declaration is rejected, and a complete
    # plan needs no stimulus set). A supplied feature_dim FILLS the raw width; it
    # does not bypass the plan. The (possibly lazy/expensive) stimulus set is only
    # accessed when actually needed — never when the plan already supplies the width
    # or its own probe input.
    plan = _get_execution_plan(benchmark)

    if plan is not None:
        # DECLARED path.
        source = 'ExecutionPlan'
        approximate = False
        cardinality_declared = True
        n_presentations = plan.n_extraction_presentations
        raw_width = feature_dim if feature_dim is not None else plan.feature_width
        if raw_width is not None:
            feature_width = _validate_positive_int(raw_width, 'feature_dim')
        # The copy the benchmark makes of its largest part (a float64 layer in a band of products): the width
        # of that part is the held width when the plan asks parts; without parts, a probe of one layer at a
        # time, or the declared width when one is declared (a declared width skips every probe: the whole
        # answer, an upper bound of one layer).
        probes_one_layer = (plan.part_copy_bytes is not None and plan.layers_per_pass is None
                            and raw_width is None)
        if raw_width is None:
            # touch the benchmark's stimulus set only if the plan gave no probe input of its own
            probe_input = plan.probe_stimuli
            if callable(probe_input):           # the input this subject is shown
                probe_input = probe_input(model)
            stim_fallback = (None if probe_input is not None
                             else _get_benchmark_stimulus_set(benchmark))
        if raw_width is None:
            feature_width, detail = _probe_feature_dim(
                model, benchmark, stim_fallback,
                recording_target=plan.recording_target,
                probe_stimuli=probe_input, layers_per_pass=plan.layers_per_pass, found=probed)
            if feature_width is None:
                return f'not run: {detail}'  # probe failed; _probe_feature_dim already warned
        part_width = None
        if plan.part_copy_bytes is not None:
            part_width = feature_width
            if probes_one_layer:
                part_width, _ = _probe_feature_dim(
                    model, benchmark, stim_fallback, recording_target=plan.recording_target,
                    probe_stimuli=probe_input, layers_per_pass=1, found=probed)
                part_width = part_width or feature_width
        metric_obs = plan.resolved_metric_observations
        metric_fw = plan.resolved_metric_feature_width(feature_width)
        dtype_bytes = _held_item_size(probed.get('itemsize'), plan.activation_dtype_bytes,
                                      states_copies=plan.part_copy_bytes is not None)
        category = plan.metric_category or _detect_metric_category(benchmark)
        runs_ceiling = plan.runs_ceiling_metric
    else:
        # BEST-EFFORT path: needs a stimulus set to probe / count.
        stimulus_set = _get_benchmark_stimulus_set(benchmark)
        if stimulus_set is None or len(stimulus_set) == 0:
            logger.info("Memory check not applicable: benchmark has no "
                        "stimulus_set (nothing to extract).")
            return 'not run: not applicable, the benchmark has no stimulus set'
        n_features, source = _resolve_feature_dim(
            model, benchmark, feature_dim, stimulus_set, found=probed)
        if n_features is None:
            return f'not run: {source}'  # unresolved feature dim; _probe_feature_dim already warned
        approximate = True
        n_presentations, cardinality_declared = _get_n_presentations(
            benchmark, stimulus_set)
        feature_width = metric_fw = n_features
        metric_obs = n_presentations
        dtype_bytes = _held_item_size(probed.get('itemsize'), ACTIVATION_DTYPE_BYTES, states_copies=False)
        category = _detect_metric_category(benchmark)
        runs_ceiling = category != 'behavioral'

    # Host RAM, not VRAM: the plan models host-side arrays (see get_host_available_memory). Read after the width
    # probe, so the baseline holds what the probe started (the model on its device, the GPU libraries).
    available = get_host_available_memory()
    import psutil
    baseline_rss = psutil.Process().memory_info().rss

    n_targets = _get_n_targets(benchmark)

    # Extraction: the held activation matrix (float32 on host). The transient factor
    # is a coarse scalar on the held matrix and is NOT an upper bound (a wide-input
    # video model spikes above output width) — heuristic, on both paths.
    held_activations = n_presentations * feature_width * dtype_bytes
    extraction_transient = int(held_activations * EXTRACTION_TRANSIENT_FACTOR)

    # Metric workspace (float64 inside sklearn, with an allocator slack factor —
    # both heuristic). metric_obs / metric_fw / category may differ from the
    # extraction counts and from the identifier (aggregation before the metric;
    # compression; a mis-named benchmark).
    estimated_metric_memory = estimate_metric_memory(
        benchmark, n_features=metric_fw, n_stimuli=metric_obs, category=category)
    if runs_ceiling and category != 'behavioral':
        estimated_ceiling_memory = estimate_metric_memory(
            benchmark, n_features=n_targets, n_stimuli=metric_obs, category=category)
    else:
        estimated_ceiling_memory = 0
    metric_total = (estimated_metric_memory + estimated_ceiling_memory) * PIPELINE_OVERHEAD

    # The metric runs while the extracted activations are still resident. The benchmark's own arrays (plan
    # data_bytes) are held during both; a copy of its largest part (plan part_copy_bytes) is made with the
    # response held, before the metric; its own reading of data has a peak of its own (plan data_peak_bytes).
    data = (plan.data_bytes or 0) if plan is not None else 0
    part_copy = (n_presentations * part_width * plan.part_copy_bytes
                 if plan is not None and plan.part_copy_bytes is not None else 0)
    peak_from_extraction = baseline_rss + extraction_transient + data
    peak_from_metric = baseline_rss + held_activations + max(metric_total, part_copy) + data
    peak_from_data = (baseline_rss + plan.data_peak_bytes
                      if plan is not None and plan.data_peak_bytes is not None else 0)
    total_estimated = max(peak_from_extraction, peak_from_metric, peak_from_data)
    stated = ''.join([f", data: {data / 1e9:.1f} GB" if data else '',
                      f", copy of the largest part: {part_copy / 1e9:.1f} GB" if part_copy else '',
                      f", reading of the data: {plan.data_peak_bytes / 1e9:.1f} GB" if peak_from_data else ''])
    process = ('process at the check, after the width probe' if 'probed' in probed
               else 'process at the check (no width probe: the width was declared)')

    grounding = "APPROXIMATE" if approximate else "DECLARED-grounded"
    total_system = available + baseline_rss
    limited = _cgroup_note(available)               # '' on a machine with no limit: the messages as before
    if total_estimated > total_system:
        raise MemoryError(
            f"Estimated peak for '{model.identifier}' on "
            f"'{getattr(benchmark, 'identifier', 'unknown')}': "
            f"{total_estimated / 1e9:.1f} GB "
            f"(extraction peak: {peak_from_extraction / 1e9:.1f} GB, "
            f"metric peak: {peak_from_metric / 1e9:.1f} GB, "
            f"metric [{category}]: {estimated_metric_memory / 1e9:.1f} GB, "
            f"ceiling: {estimated_ceiling_memory / 1e9:.1f} GB, "
            f"n_features: {feature_width} [{source}], "
            f"n_presentations: {n_presentations}"
            f"{' [declared]' if cardinality_declared else ' [approx]'}{stated}, "
            f"{process}: {baseline_rss / 1e9:.1f} GB). "
            f"Available host RAM: {total_system / 1e9:.1f} GB.{limited} This {grounding} "
            f"estimate uses heuristic workspace factors and may over-count — if it "
            f"is a false rejection, set check_mem=False. To lower the extraction peak "
            f"of a session that records several regions, set the environment variable "
            f"BRAINSCORE_REGIONS_PER_PASS=one: each region then gets its own model pass "
            f"(more passes, same scores); the default, all, records every region in one pass."
        )

    utilization = total_estimated / total_system if total_system > 0 else 0
    peak_source = ("data" if peak_from_data > max(peak_from_extraction, peak_from_metric) else
                   "extraction" if peak_from_extraction >= peak_from_metric else "metric")
    if approximate:
        caveat = ("APPROXIMATE: cardinality/width guessed from len(stimulus_set) + "
                  "identifier, and the peak model is heuristic, so this is not a "
                  "guarantee either way. Declare an ExecutionPlan to ground the shapes.")
    else:
        caveat = ("DECLARED-grounded (shapes from the benchmark's ExecutionPlan; "
                  "peak model still uses heuristic workspace factors, so not exact). "
                  "GPU/VRAM not modelled.")
    logger.info(
        f"Memory estimate for '{model.identifier}' on "
        f"'{getattr(benchmark, 'identifier', 'unknown')}' "
        f"[{category}, {feature_width} features via {source}, "
        f"{n_presentations} presentations]: {total_estimated / 1e9:.1f} GB peak "
        f"(held activations: {held_activations / 1e9:.1f} GB; "
        f"metric: {estimated_metric_memory / 1e9:.1f} GB{stated.replace(', ', '; ')}; "
        f"{process}: {baseline_rss / 1e9:.1f} GB; "
        f"bottleneck: {peak_source}) — {total_system / 1e9:.1f} GB host RAM "
        f"({utilization:.0%} utilization).{limited} {caveat}"
    )
    if utilization > 0.8:
        warnings.warn(
            f"Memory utilization for '{model.identifier}' estimated at "
            f"{utilization:.0%} of available host RAM ({total_estimated / 1e9:.1f} / "
            f"{available / 1e9:.1f} GB). OOM risk is elevated.",
            ResourceWarning,
        )
    return 'estimated'
