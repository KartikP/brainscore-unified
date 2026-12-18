"""The mark of a function that has no hidden state (``brainscore.rowwise``).

A loop of the framework may call a marked function for parts of its rows, in any order and in any
thread, and each row gets the same result. The loops of the extractors use the mark to prepare the
inputs of the next batches in worker threads while the network runs (``model_helpers._ahead``).

The mark is the attribute ``MARK`` of the function, and its value is the function itself. A reader
accepts the mark only when the attribute is the function, so the mark is lost by a new function
that is made from a marked one: ``functools.partial``, a lambda, an override in a subclass,
``functools.wraps``. A function without the mark runs as before, in the loop's own thread.
The mark is not part of an activation cache key: a marked function has the key of the same
function without the mark.
"""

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
    counter, no cache that changes the result. A loop checks its first batch: when two calls give
    other bits, it warns and runs as without the mark.
    """
    if not callable(function):
        raise TypeError(f'rowwise marks a function, not {function!r}')
    try:
        setattr(function, MARK, function)
    except AttributeError:
        raise TypeError(f'{function!r} cannot carry the mark (a builtin or a bound method); mark the plain '
                        f'function, or a function that calls it') from None
    return function
