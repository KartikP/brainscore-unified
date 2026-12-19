"""The mark ``brainscore.rowwise``: the same object, a mark that a new function does not inherit, no key change."""
import functools

import pytest

import brainscore
from brainscore import rowwise


def _mark_name():
    """The name of the attribute that the mark sets: the one attribute whose value is the function."""
    def function():
        pass
    before = set(vars(function))
    (name,) = [key for key, value in vars(rowwise(function)).items() if key not in before and value is function]
    return name


MARK = _mark_name()


def _carries(function) -> bool:
    """The rule of every reader: the attribute is the function itself."""
    return getattr(getattr(function, '__func__', function), MARK, None) is getattr(function, '__func__', function)


def _scale(values, factor=2):
    return [value * factor for value in values]


@pytest.mark.unit
def test_the_mark_returns_the_same_function_and_is_exported():
    def preprocess(values):
        return values
    assert rowwise(preprocess) is preprocess and _carries(preprocess)
    assert brainscore.rowwise is rowwise and 'rowwise' in brainscore.__all__
    assert rowwise(preprocess) is preprocess and _carries(preprocess)          # a second mark changes nothing


@pytest.mark.unit
def test_a_marked_partial_and_a_marked_method_carry_the_mark():
    marked = rowwise(functools.partial(_scale, factor=3))
    assert _carries(marked) and marked([1]) == [3]

    class Wrapper:
        @rowwise
        def prepare(self, values):
            return values
    assert _carries(Wrapper().prepare) and _carries(Wrapper.prepare)


@pytest.mark.unit
def test_a_new_function_made_from_a_marked_one_has_no_mark():
    @rowwise
    def preprocess(values):
        return values

    @functools.wraps(preprocess)
    def wrapped(values):
        return preprocess(values)

    class Base:
        @rowwise
        def prepare(self, values):
            return values

    class Child(Base):
        def prepare(self, values):
            return super().prepare(values)

    lost = {'partial': functools.partial(preprocess), 'lambda': lambda values: preprocess(values),
            'wraps': wrapped, 'override': Child().prepare}
    assert getattr(wrapped, MARK) is preprocess                 # wraps copies the attribute, not the mark
    assert {name: _carries(function) for name, function in lost.items()} == dict.fromkeys(lost, False)
    assert _carries(Base().prepare)


@pytest.mark.unit
@pytest.mark.parametrize('value', [3, None, len, [].append])
def test_a_value_that_cannot_carry_the_mark_is_refused(value):
    with pytest.raises(TypeError):
        rowwise(value)


@pytest.mark.unit
def test_marked_and_unmarked_functions_have_the_same_cache_key():
    from brainscore_core.extraction_cache import fingerprint

    def sampler(path, num_frames, target_fps=None):
        return [path] * num_frames
    partial = functools.partial(_scale, factor=3)
    before = {'function': fingerprint(sampler), 'partial': fingerprint(partial),
              'settings': fingerprint({'_preprocessing': partial, '_frame_sampler': sampler})}
    rowwise(sampler), rowwise(partial)
    after = {'function': fingerprint(sampler), 'partial': fingerprint(partial),
             'settings': fingerprint({'_preprocessing': partial, '_frame_sampler': sampler})}
    assert after == before


class _Callable:
    def __call__(self, values):
        return values


class _Configured:
    def cache_config(self):
        return {'factor': 2}

    def __call__(self, values):
        return values


@pytest.mark.unit
@pytest.mark.parametrize('value', [_Callable(), _Configured(), _Callable, functools.partial],
                         ids=['callable object', 'object with cache_config', 'class', 'partial type'])
def test_an_object_whose_key_could_read_the_mark_is_refused(value):
    """A callable object holds an attribute in its state, which its store key reads; only a function and a partial
    take the mark."""
    from brainscore_core.extraction_cache import fingerprint
    before = fingerprint(value)
    with pytest.raises(TypeError, match='function or a functools.partial'):
        rowwise(value)
    assert MARK not in vars(value) and fingerprint(value) == before


def _accepted():
    """Each form that ``rowwise`` takes: a function, a lambda, a nested function with a closure, a function of a
    class body, a partial, and a partial of a marked function."""
    factor = 3

    def nested(values):
        return [value * factor for value in values]

    class Body:
        def prepare(self, values):
            return values

    @rowwise
    def marked(values):
        return values
    def function(values):
        return values
    return {'function': function, 'lambda': lambda values: values, 'closure': nested,
            'class body': Body.__dict__['prepare'], 'partial': functools.partial(_scale, factor=3),
            'partial of a marked function': functools.partial(marked)}


@pytest.mark.unit
@pytest.mark.parametrize('name', list(_accepted()))
def test_each_accepted_form_keeps_its_store_key(name):
    from brainscore_core.extraction_cache import extraction_fingerprint, fingerprint
    form = _accepted()[name]
    before = fingerprint(form), extraction_fingerprint({'_preprocessing': form})
    assert rowwise(form) is form and _carries(form)
    assert (fingerprint(form), extraction_fingerprint({'_preprocessing': form})) == before
    assert before[1] is not None
