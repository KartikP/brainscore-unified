"""Numeric baseline: the registered part sets give the recorded answers, byte for byte.

``tests/fixtures/stage2_answers_baseline.json`` is written by
``stage2_answers_baseline.py`` from the code of commit 55b552f, before the owner
statements of the answer formats changed any answer path. The comparison is on the rendered values, so every float64
is compared by its exact bytes (NaN and signed zero included), with one exception: the probabilities of the fitted
readout, and the reaction times made from them, have the limit ``LIMIT``, because a float64 fit can differ in the
last bits between numpy versions.
"""
import copy
import json
import math
import struct
from pathlib import Path

import pytest

from tests.brainscore_model.stage2_answers_baseline import FIXTURE, capture, render

pytestmark = pytest.mark.unit

LIMIT = 1e-12       # absolute
PROBABILITIES, TIMES, CHOICE = 'behavior:probabilities', 'behavior:rt', 'behavior:choice'


def _limited_fields(answer) -> tuple:
    """The fields of one recorded answer that hold probabilities or reaction times of the fitted readout.
    ``raw_answer`` is the text of the probabilities, also in the answer of a choice or a reaction time."""
    response = answer.get('response') or {}
    source = response.get('parameters', {}).get('source_method', response.get('method'))
    if source != 'readout' or response['format'] not in (PROBABILITIES, TIMES, CHOICE):
        return ()
    return ('raw_answer',) if response['format'] == CHOICE else ('raw_answer', 'values')


def _numbers(cell):
    """The numbers of a rendered float64 or of the text of a list of numbers; None for another cell."""
    if not isinstance(cell, str):
        return None
    if cell.startswith('f64:'):
        return list(struct.unpack('<d', bytes.fromhex(cell[4:])))
    try:
        listed = json.loads(cell)
    except ValueError:
        return None
    is_list = isinstance(listed, list) and all(type(number) is float for number in listed) and str(listed) == cell
    return listed if is_list else None


def _unequal(recorded, now, place=(), limited=()):
    """``(place, absolute difference or None, recorded, now)`` of each cell that is not equal; None: not numbers."""
    if isinstance(recorded, dict) and isinstance(now, dict) and recorded.keys() == now.keys():
        limited = _limited_fields(recorded) if 'response' in recorded else limited
        for key in recorded:
            yield from _unequal(recorded[key], now[key], (*place, key), limited)
    elif isinstance(recorded, list) and isinstance(now, list) and len(recorded) == len(now):
        for index, pair in enumerate(zip(recorded, now)):
            yield from _unequal(*pair, (*place, index), limited)
    elif type(recorded) is not type(now) or recorded != now:
        numbers = _numbers(recorded), _numbers(now)
        size = None
        if (None not in numbers and len(numbers[0]) == len(numbers[1])
                and recorded.startswith('f64:') == now.startswith('f64:')):
            size = max((abs(a - b) for a, b in zip(*numbers)), key=lambda x: math.inf if math.isnan(x) else x)
        field = next((key for key in reversed(place) if isinstance(key, str)), None)
        if size is None or field not in limited or not size <= LIMIT:
            yield place, size, recorded, now


def _report(recorded, now) -> list:
    """One line for each answer field that differs: its largest absolute difference and the place of it."""
    fields = {}
    for place, size, *cells in _unequal(recorded, now):
        field = tuple(key for key in place if isinstance(key, str) and key not in ('sessions', 'outputs'))
        fields.setdefault(field, []).append((math.inf if size is None or math.isnan(size) else size, place, cells))
    lines = []
    for field, found in fields.items():
        size, place, (old, new) = max(found, key=lambda item: item[0])
        index = [key for key in place if isinstance(key, int)]
        what = f'recorded {old!r}, now {new!r}' if size == math.inf else f'largest absolute difference {size:.3g}'
        lines.append(f'{" | ".join(field)}: {len(found)} cells, {what} at {index}')
    return lines


def test_the_registered_part_sets_give_the_recorded_answers():
    differences = _report(json.loads(Path(FIXTURE).read_text(encoding='utf-8')), json.loads(render(capture())))
    assert not differences, '\n'.join([f'{len(differences)} differences from the baseline:', *differences])


READOUT, OTHERS = 'behavioral_readout_layer', 'answer+reply+likelihood+behavioral_readout_layer'


def _moved(cell, by):
    """``cell`` with its first number moved by ``by``, in the same form."""
    first, *rest = _numbers(cell)
    return ('f64:' + struct.pack('<d', first + by).hex()) if cell.startswith('f64:') else str([first + by, *rest])


@pytest.mark.parametrize('part, session, channel, field, limited', [
    (READOUT, 'choice', PROBABILITIES, 'values', True),
    (READOUT, 'choice', PROBABILITIES, 'raw_answer', True),
    (READOUT, 'choice', CHOICE, 'raw_answer', True),
    (READOUT, 'choice with reaction time surprisal', TIMES, 'values', True),
    (READOUT, 'choice', CHOICE, 'values', False),
    (READOUT, 'rating', 'behavior:rating', 'values', False),
    (OTHERS, 'choice', PROBABILITIES, 'values', False),
    (OTHERS, 'choice with reaction time surprisal', TIMES, 'values', False),
    (OTHERS, 'choice', PROBABILITIES, 'raw_answer', False)])
def test_only_the_numbers_of_the_fitted_readout_have_a_limit(part, session, channel, field, limited):
    recorded = json.loads(Path(FIXTURE).read_text(encoding='utf-8'))
    for by, accepted in ((5e-13, limited), (3e-12, False)):
        now = copy.deepcopy(recorded)
        answer = now[part]['sessions'][session]['outputs'][channel]
        cells = answer['values'] if field == 'values' else answer['presentation'][field]
        cells[1] = _moved(cells[1], by)
        lines = _report(recorded, now)
        assert (lines == []) is accepted, lines
        if not accepted:
            assert len(lines) == 1 and lines[0].startswith(f'{part} | {session} | {channel}')
            assert f'largest absolute difference {by:.0e} at' in lines[0] and lines[0].endswith('at [1]')


@pytest.mark.parametrize('key, value', [('dtype', 'float32'), ('shape', [2, 3]), ('choice', ['dog', 'cat']),
                                        ('values', ['f64:000000000000f87f'] * 6), ('values', [])])
def test_a_form_or_a_nan_that_differs_is_reported(key, value):
    recorded = json.loads(Path(FIXTURE).read_text(encoding='utf-8'))
    now = copy.deepcopy(recorded)
    now[READOUT]['sessions']['choice']['outputs'][PROBABILITIES][key] = value
    assert len(_report(recorded, now)) == 1


def test_a_number_and_a_list_of_one_number_are_not_equal():
    recorded = json.loads(Path(FIXTURE).read_text(encoding='utf-8'))
    now = copy.deepcopy(recorded)
    values = now[READOUT]['sessions']['choice']['outputs'][PROBABILITIES]['values']
    values[0] = str(_numbers(values[0]))
    assert len(_report(recorded, now)) == 1


def test_the_baseline_covers_every_part_set_and_session():
    recorded = json.loads(Path(FIXTURE).read_text(encoding='utf-8'))
    assert len(recorded) == 5
    assert all(len(entry['sessions']) == len(next(iter(recorded.values()))['sessions'])
               for entry in recorded.values())
