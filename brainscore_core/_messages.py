"""The text of a value inside a message, the same on numpy 1 and on numpy 2."""


def plain_repr(value, form=repr) -> str:
    """``repr(value)`` as numpy 1 writes it, also for the scalars in a list or an array: ``'a'``, not ``np.str_('a')``.
    With ``form=str`` it is ``str(value)``.

    The rule: a message shows a value that can be a numpy scalar with this function; a cache key, a digest or a
    stored record never does."""
    import numpy as np      # here, so that a module without dependencies (execution_plan) can import this one
    with np.printoptions(**({'legacy': '1.25'} if int(np.__version__.split('.')[0]) >= 2 else {})):
        return form(value)
