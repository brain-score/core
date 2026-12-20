"""
A :class:`~brainscore.metrics.Metric` is part of a :class:`~brainscore.benchmarks.Benchmark`
and scores how similar two sets of data are.
Typically these two sets are model and primate measurements, but metrics are agnostic of the data source
and can also be used to compare two primate measurements (e.g. for ceiling estimates).
"""

import inspect
import logging
import warnings

import xarray as xr

from brainscore_core.supported_data_standards.brainio.assemblies import DataAssembly, merge_data_arrays, \
    _drop_selected_levels, _levels_are_coordinates
from brainscore_core.metrics.numeric import per_unit_pearson  # noqa: F401

_logger = logging.getLogger(__name__)


class Score(DataAssembly):
    """
    Scores are used as the outputs of metrics, benchmarks, and ceilings. They indicate similarity or goodness-of-fit
    of sets of data. The high-level score is typically an aggregate of many smaller scores, e.g. the median of neuroid
    correlations. To keep records of these smaller scores, a score can store "raw" scores in its attributes
    (`score.attrs['raw']`).
    """

    # xarray asks every DataArray subclass to declare __slots__; without it, importing
    # brainscore emits a FutureWarning that is the first output a new user ever sees.
    # Empty is correct here — Score adds no instance attributes of its own, and the
    # brainio assemblies it derives from already declare __slots__ = () the same way.
    __slots__ = ()

    RAW_VALUES_KEY = 'raw'

    def sel(self, *args, _apply_raw=True, **kwargs):
        return self._preserve_raw('sel', *args, **kwargs, _apply_raw=_apply_raw)

    def isel(self, *args, _apply_raw=True, **kwargs):
        return self._preserve_raw('isel', *args, **kwargs, _apply_raw=_apply_raw)

    def squeeze(self, *args, _apply_raw=True, **kwargs):
        return self._preserve_raw('squeeze', *args, **kwargs, _apply_raw=_apply_raw)

    def expand_dims(self, *args, _apply_raw=True, **kwargs):
        return self._preserve_raw('expand_dims', *args, **kwargs, _apply_raw=_apply_raw)

    def mean(self, *args, _apply_raw=False, **kwargs):
        return self._preserve_raw('mean', *args, **kwargs, _apply_raw=_apply_raw)

    def sum(self, *args, _apply_raw=False, **kwargs):
        return self._preserve_raw('sum', *args, **kwargs, _apply_raw=_apply_raw)

    def std(self, *args, _apply_raw=False, **kwargs):
        return self._preserve_raw('std', *args, **kwargs, _apply_raw=_apply_raw)

    def min(self, *args, _apply_raw=False, **kwargs):
        return self._preserve_raw('min', *args, **kwargs, _apply_raw=_apply_raw)

    def reduce(self, *args, _apply_raw=False, **kwargs):
        return self._preserve_raw('reduce', *args, **kwargs, _apply_raw=_apply_raw)

    def _preserve_raw(self, func, *args, _apply_raw=False, _ignore_errors=True, **kwargs):
        if func in ('mean', 'sum', 'std', 'min', 'reduce'):
            kwargs = _reduction_kwargs(func, args, kwargs)
        result = _call(super(Score, self), self, func, args, kwargs)
        for attr_key, attr_value in self.attrs.items():
            if self.RAW_VALUES_KEY in attr_key:
                if _apply_raw:
                    try:
                        attr_value = _call(attr_value, attr_value, func, args, kwargs)
                    except Exception as e:
                        if _ignore_errors:
                            # ignore errors with warning. most users will likely only want to access the main score
                            _logger.debug(f"{func} on raw values failed: {repr(e)}")
                        else:
                            raise e
                result.attrs[attr_key] = attr_value
        return result

    def __setitem__(self, key, value, _apply_raw=True):
        super(Score, self).__setitem__(key, value)
        if _apply_raw:
            for attr_key in self.attrs:
                if self.RAW_VALUES_KEY in attr_key:
                    try:
                        self.attrs[attr_key].__setitem__(key, value)
                    except Exception as e:
                        _logger.debug(f"failed to set {key}={value} on raw values: " + (repr(e)))

    @classmethod
    def merge(cls, *scores, exception_handling: str = 'ignore'):
        """
        Merges the raw values in addition to the score assemblies.
        Raw values are indexed on the first score.

        :param exception_handling: how to deal with raised exceptions,
            one of 'ignore' (do not raise or log), 'warn' (log but do not raise), 'raise' (raise exception).
        """
        result = merge_data_arrays(scores)
        for attr_key in scores[0].attrs:
            if cls.RAW_VALUES_KEY in attr_key:
                attr_values = [score.attrs[attr_key] for score in scores]
                try:
                    attr_values = Score.merge(*attr_values, exception_handling=exception_handling)
                    result.attrs[attr_key] = attr_values
                except Exception as e:
                    if exception_handling == 'ignore':
                        pass
                    elif exception_handling == 'warn':
                        warnings.warn("failed to merge raw values: " + str(e))
                        pass
                    elif exception_handling == 'raise':
                        raise e
                    else:
                        raise ValueError(f"Unknown exception_handling argument '{exception_handling}'")
        return result


def _reduction_kwargs(func, args, kwargs):
    """
    The arguments of a reduction. Later xarray keeps the attributes after a reduction by default; there, give the
    default of xarray 2022.3.0, keep_attrs=False, unless the caller or the keep_attrs option of xarray gives a value.
    On xarray 2022.3.0, the arguments of the caller stay as they are.
    """
    if not _levels_are_coordinates() or xr.get_options()['keep_attrs'] != 'default':
        return kwargs
    signature = inspect.signature(getattr(xr.DataArray, func))
    try:
        given = dict(signature.bind(None, *args, **kwargs).arguments)
    except TypeError:
        return kwargs  # the call itself raises the error of the arguments
    for name, parameter in signature.parameters.items():
        if parameter.kind == parameter.VAR_KEYWORD:
            given.update(given.pop(name, {}))
    if given.get('keep_attrs') is not None:
        return kwargs
    return {**kwargs, 'keep_attrs': False}


def _indexer_names(indexers=None, method=None, tolerance=None, drop=False, **indexers_kwargs):
    return [*(indexers if indexers is not None else {}), *indexers_kwargs]


def _call(target, source, func, args, kwargs):
    """
    `target.func(*args, **kwargs)`. On later xarray, a `sel` gives the result of xarray 2022.3.0 for a MultiIndex
    level; on xarray 2022.3.0 nothing runs after the call.
    """
    result = getattr(target, func)(*args, **kwargs)
    # Score.sel of a raw Score removes the levels itself
    if func == 'sel' and not isinstance(target, Score) and _levels_are_coordinates():
        result = _drop_selected_levels(source, result, _indexer_names(*args, **kwargs))
    return result


class Metric:
    """
    Metric interface.
    A metric compares two sets of data and outputs a score of how well they match (1 = identical, 0 = no match).
    """

    def __call__(self, assembly1: DataAssembly, assembly2: DataAssembly) -> Score:
        """
        Compare two assemblies on their similarity.
        These assemblies are typically neural or behavioral measurements, e.g. model and primate recordings.

        :param assembly1: the first assembly to compare against the second
        :param assembly2: the second assembly to compare against the first
        :return: a :class:`~brainscore_core.metrics.Score` denoting the match between the two assemblies
                (1 = identical, 0 = no match).
        """
        raise NotImplementedError()
