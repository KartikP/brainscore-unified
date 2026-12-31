"""The trial table of a saved session (``ExperimentResult.trials``): one row per presented trial, from the
finalized answers of the session, or from its observed answer events when it has none."""
import numpy as np
import pandas as pd


def _per_trial_coords(assembly):
    """Every per-presentation coordinate, including levels of a presentation MultiIndex
    (where this xarray version keeps the stimulus set's columns)."""
    found = {}
    index = assembly.indexes.get('presentation')
    if isinstance(index, pd.MultiIndex):
        found.update({name: index.get_level_values(name).values for name in index.names})
    found.update({name: coord.values for name, coord in assembly.coords.items()
                  if coord.dims == ('presentation',) and name != 'presentation'})
    found.pop('stimulus_id', None)
    return found


# How each answer was read, by the coordinate core stores, and its column suffix.
_DETAILS = {'response_state': 'state', 'response_reason': 'reason', 'raw_answer': 'raw',
            'answer_valid': 'valid', 'parse_error': 'error'}


def _occurrences(stimulus_ids):
    """``(stimulus_id, k)`` for each row: its k-th occurrence, the session's matching rule."""
    seen, keys = {}, []
    for stimulus_id in stimulus_ids:
        keys.append((stimulus_id, seen.get(stimulus_id, 0)))
        seen[stimulus_id] = seen[stimulus_id] + 1 if stimulus_id in seen else 1
    return keys


def _rows_of(events):
    """Each answer row of ``events`` (one format, in order) with its key ``(stimulus_id, k)``:
    ``(key, assembly, row)`` for an assembly row, ``(key, event, None)`` for a one-cell event."""
    found = []
    for event in events:
        payload = event.payload
        if hasattr(payload, 'dims'):
            found += [(stimulus_id, payload, row)
                      for row, stimulus_id in enumerate(payload['stimulus_id'].values)]
        else:
            found.append((event.meta.get('stimulus_id'), event, None))
    keys = _occurrences([stimulus_id for stimulus_id, _, _ in found])
    return [(key, source, row) for key, (_, source, row) in zip(keys, found)]


def _answer_columns(channel, rows, keys, columns):
    """Add ``channel``'s value and detail columns, one value per table key; ``rows`` are
    its answer rows (``_rows_of``), matched to the keys by stimulus and occurrence."""
    by_key = {key: (source, row) for key, source, row in rows}
    # A bare behavior answer (an old model's legacy task) keeps its earlier name: 'choice' when it
    # has a choice axis, else 'answer'.
    fmt = (channel.split(':', 1)[1] if ':' in channel else
           'choice' if any(row is not None and 'choice' in source.dims for _, source, row in rows)
           else 'answer')
    picked = [by_key.get(key) for key in keys]
    per_trial = {}
    for source, row in filter(None, picked):
        if row is not None and id(source) not in per_trial:
            per_trial[id(source)] = {name: list(values) for name, values in _per_trial_coords(source).items()}

    def value(item):
        if item is None:
            return None
        source, row = item
        if row is None:                         # a one-cell event: the cell as sent
            return source.payload
        values = np.asarray(source.values)
        if 'choice' in source.dims and fmt not in ('probabilities', 'log_probabilities'):
            # A row core states as not valid (no option, or not exactly one) has no choice.
            state = per_trial[id(source)].get('response_state')
            if not np.isfinite(values[row]).all() or (state is not None and state[row] != 'valid'):
                return None
            return list(source['choice'].values)[int(np.argmax(values[row]))]
        return values[row]
    if any(item is not None and item[1] is not None and 'choice' in item[0].dims
           for item in picked) and fmt in ('probabilities', 'log_probabilities'):
        prefix = 'p' if fmt == 'probabilities' else 'logp'
        labels = next(list(item[0]['choice'].values) for item in picked if item and item[1] is not None)
        for i, label in enumerate(labels):
            columns[f'{prefix}({label})'] = [float(value(item)[i]) if item is not None else np.nan
                                            for item in picked]
    else:
        columns[fmt] = [value(item) for item in picked]
    for name, suffix in _DETAILS.items():
        if any(name in coords for coords in per_trial.values()):
            columns[f'{fmt}_{suffix}'] = [
                per_trial[id(item[0])].get(name, [None] * (item[1] + 1))[item[1]]
                if item is not None and item[1] is not None else None for item in picked]


def _stimulus_columns(rows, keys, columns):
    """Stimulus columns of the answer rows (the first row that has a key gives its values)."""
    found = {}
    for key, source, row in rows:
        if row is None:
            continue
        for name, values in _per_trial_coords(source).items():
            if name not in _DETAILS:
                found.setdefault(name, {}).setdefault(key, list(values)[row])
    for name, by_key in found.items():
        columns.setdefault(name, [by_key.get(key) for key in keys])


def _as_table(columns):
    """The columns of one session as a table. A column with text has the object dtype, as pandas 2 gives it: the string
    dtype that pandas 3 chooses holds a missing answer as NaN, not as the ``None`` of the column."""
    return pd.DataFrame({name: pd.Series(values, dtype=object) if any(isinstance(value, str) for value in values)
                         else values for name, values in columns.items()})


def _finalized_table(envelopes):
    """One session's table from its finalized answers: one row per presented trial."""
    trials = next((env['payload'].meta.get('trials') for env in envelopes
                   if env['payload'].meta.get('trials')), None)
    first = envelopes[0]['payload'].payload
    order = list(trials['stimulus_id']) if trials else list(first['stimulus_id'].values)
    keys = _occurrences(order)
    columns = {'stimulus_id': order}
    if trials:
        columns.update({name: list(values) for name, values in trials.items() if name != 'stimulus_id'})
    else:
        _stimulus_columns(_rows_of([envelopes[0]['payload']]), keys, columns)
    for env in envelopes:
        _answer_columns(env['payload'].channel, _rows_of([env['payload']]), keys, columns)
    return columns


def _observed_table(envelopes):
    """One session's table from the observed answer events (the fallback): every observed
    answer row is a table row, in the order it was observed; the formats are matched by
    stimulus and occurrence as in a completed session. A trial never observed has no row."""
    named = {env['payload'].channel for env in envelopes} - {'behavior'}
    by_channel = {}
    for env in envelopes:
        channel = env['payload'].channel
        if channel == 'behavior' and named:
            continue               # the main answer is also saved under its own name
        by_channel.setdefault(channel, []).append(env['payload'])
    rows = {channel: _rows_of(events) for channel, events in by_channel.items()}
    keys = list(dict.fromkeys(key for found in rows.values() for key, _, _ in found))
    columns = {'stimulus_id': [stimulus_id for stimulus_id, _ in keys]}
    for found in rows.values():
        _stimulus_columns(found, keys, columns)
    for channel, found in rows.items():
        _answer_columns(channel, found, keys, columns)
    return columns
