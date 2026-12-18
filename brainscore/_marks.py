"""The mark of a function that has no hidden state (``brainscore.rowwise``).

A loop of the framework may call a marked function for parts of its rows, in any order and in any
thread, and each row gets the same result. The loops of the extractors use the mark to prepare the
inputs of the next batches in worker threads while the network runs (``model_helpers._ahead``).

The mark is the attribute ``MARK`` of the function, and its value is the function itself. A reader
accepts the mark only when the attribute is the function, so the mark is lost by a new function
that is made from a marked one: ``functools.partial``, a lambda, an override in a subclass,
``functools.wraps``. A function without the mark runs as before, in the loop's own thread.
The mark is not part of an activation cache key: a marked function has the key of the same
function without the mark. So only a function and a ``functools.partial`` take the mark, the two
forms whose key does not read their attributes; a callable object would hold the mark in its state,
which is part of its key.
"""
import functools
import types

MARK = '__brainscore_rowwise__'


def rowwise(function):
    """``function``, marked: it has no hidden state, so the framework may call it for parts of the
    rows, in any order and in any thread, and each row gets the same result. Returns the same
    object::

        @rowwise
        def preprocess(frames):
            ...

        preprocessing = rowwise(functools.partial(load_preprocess_images, image_size=224))

    Mark only a function whose result for a row depends on that row alone: no random numbers, no
    counter, no cache that changes the result. A loop checks its first batch, the first time it
    meets the function: when two calls give other bits, it raises ``RowwiseMarkError``, an error,
    and does not run without the mark.

    Takes a function (also one defined in a class body, before it is bound) or a
    ``functools.partial``; any other object raises ``TypeError``.
    """
    if not isinstance(function, (types.FunctionType, functools.partial)):
        raise TypeError(f'rowwise marks a function or a functools.partial, not {function!r}: a callable '
                        f'object would hold the mark in its state, which is part of its store key, and a '
                        f'builtin or a bound method cannot hold it. Mark a function that calls it.')
    setattr(function, MARK, function)
    return function
