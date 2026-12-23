"""The text of a value inside a message, the same on numpy 1 and on numpy 2."""


def plain_repr(value, form=repr) -> str:
    """``repr(value)`` as numpy 1 writes it, also for the scalars in a list or an array: ``'a'``, not ``np.str_('a')``.
    With ``form=format`` it is the text of an f-string field that has no ``!r``.

    The rule: a message shows a value that can be a numpy scalar with this function; a cache key, a digest or a
    stored record never does. On numpy 2 a print option is set during the call: another thread sees it only on a
    numpy 2 that keeps its options global, not where they are a ``ContextVar`` (2.4.6)."""
    import numpy as np
    options = np.get_printoptions()
    if np.__version__.startswith('1.') or options['legacy'] in ('1.13', '1.21', '1.25'):
        return form(value)
    with np.printoptions(**{**options, 'legacy': '1.25'}):      # all of them: numpy resets a formatter not given
        return form(value)
