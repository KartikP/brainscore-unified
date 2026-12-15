"""A model registration that states the inputs and outputs of its model (``brainscore.declares``).

``score()`` reads the statement for a model identifier that resolves to the registration, and gives the N/A
answer of a pair that the statement refuses before the weights load. ``load_model`` compares the statement with
the loaded model, so that the statement cannot become wrong unnoticed.
"""


class _Declared:
    """A model factory that works as the factory it wraps and states ``inputs`` and ``outputs``."""

    def __init__(self, factory, inputs, outputs):
        if not callable(factory):
            raise TypeError(f'declares needs a model factory (a callable), not {factory!r}')
        self.factory, self.inputs, self.outputs = factory, frozenset(inputs), frozenset(outputs)
        for attribute in ('__module__', '__qualname__', '__name__', '__doc__'):    # the source of the registration
            if hasattr(factory, attribute):
                setattr(self, attribute, getattr(factory, attribute))

    def __call__(self, *args, **kwargs):
        return self.factory(*args, **kwargs)

    def __repr__(self):
        return f'declares({self.factory!r}, inputs={sorted(self.inputs)}, outputs={sorted(self.outputs)})'


def declares(factory, *, inputs, outputs):
    """The model factory ``factory``, which also states the ``in_channels`` (``inputs``) and ``out_channels``
    (``outputs``) of the model that it makes. Register it as any factory::

        model_registry['my-model'] = declares(load, inputs={'vision:video', 'control'},
                                              outputs={'neural:IT'})

    ``score('my-model', benchmark)`` then gives the N/A answer of a pair whose channels do not fit before the
    weights load. ``load_model('my-model')`` raises ``LoadError`` when the loaded model has other channels, or an
    ``identifier`` other than the registration identifier (``'my-model'``).
    The benchmark is still built first."""
    return _Declared(factory, inputs, outputs)


def statement(model_identifier: str):
    """``(name, statement)`` when ``model_identifier`` (also ``unified/<name>``) resolves to a unified registration
    that states its channels, else None. ``legacy/<name>`` never does."""
    from brainscore import model_registry
    registry, _, name = model_identifier.partition('/')
    if registry == 'legacy':
        return None
    name = name if registry == 'unified' else model_identifier
    factory = model_registry.get(name)
    return (name, factory) if isinstance(factory, _Declared) else None


def declared_refusal(model_identifier: str, benchmark):
    """The refusal of ``refusal`` for the registration that ``model_identifier`` names, when it states its
    channels; else None."""
    stated = statement(model_identifier)
    return refusal(*stated, benchmark) if stated else None


def refusal(name: str, stated: _Declared, benchmark):
    """The ``CompatibilityError`` of core's check for a model with the stated channels, or None. Only a refusal
    of channels counts: the statement has no traits, so any other refusal is left to the check after the load.
    A refusal that names a format which a wired part can derive (``statement_hint`` of ``_model/owners.py``,
    for example ``behavior:choice`` by a readout's argmax) is also left to that check: only the loaded model tells
    whether the answer adds the line to write, and the early answer must be the same as the late one."""
    from brainscore_core.compatibility import CompatibilityError, check_compatibility
    from brainscore_core.contract import Subject
    from brainscore._model.owners import _PART_FORMATS
    derivable = {channel for formats in _PART_FORMATS.values() for channel, how in formats.items()
                 if how not in (None, 'link')}

    class Stated(Subject):
        identifier = name
        in_channels = set(stated.inputs)
        out_channels = set(stated.outputs)

        def participate(self, session):
            raise NotImplementedError('a statement of channels runs no session')
    try:
        check_compatibility(Stated(), benchmark)
    except CompatibilityError as error:
        if error.channels and not error.channels & derivable:
            return error
    return None


def check_loaded(name: str, factory, subject) -> None:
    """Raise ``LoadError`` when ``factory`` states channels that ``subject``, the model it made, does not have, or
    when the loaded model's ``identifier`` is not ``name``, the registration identifier: the N/A answer before the
    load names the registration identifier, so it equals the answer after the load only then."""
    if not isinstance(factory, _Declared):
        return
    from brainscore import LoadError
    if getattr(subject, 'identifier', None) != name:
        raise LoadError(f"the registration '{name}' uses declares(...), but its model has the identifier "
                        f"'{getattr(subject, 'identifier', None)}'. A declared model has the identifier of its "
                        f"registration: give the model the identifier '{name}', or remove declares(...).")
    differences = [f'{side}: stated {sorted(stated)}, loaded {sorted(loaded)}'
                   for side, stated, loaded in (('inputs', factory.inputs, set(subject.in_channels)),
                                                ('outputs', factory.outputs, set(subject.out_channels)))
                   if set(stated) != loaded]
    if differences:
        raise LoadError(f"the registration of '{name}' states other channels than the loaded model has ("
                        + '; '.join(differences) + '). Write the channels of the loaded model in its declares(...) '
                        'line.')
