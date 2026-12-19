"""The one class of a voxel benchmark: a region's fMRI responses to stimuli, predicted by a fit per participant.

A benchmark plugin builds it by a constructor call and gives it its parts, as the general classes of
brainscore_vision (``benchmark_helpers/neural_common.py``). The class does the steps that are the same for
every such benchmark; the parts do the steps that belong to one data set:

1. ``data(participant, stimuli)`` reads one participant. It returns a mapping with ``facts`` (what the score
   states for the participant) and what the fit and the value read (for example ``target``, ``test``,
   ``ceiling``). A participant that does not count returns ``facts`` and ``excluded`` (the reason) instead.
   With shared stimuli (``stimuli``) every participant is read before the first run and kept on the benchmark
   object, and the part has ``stimulus_id`` (the stimulus of each target row, in row order); each run gets its
   own copy of the kept part. With each participant's own stimuli (``participant_stimuli(participant)``, for
   example the scans of a time series) one participant is read, recorded, fitted and freed before the next:
   ``stated`` then gets ``(None, r)`` for each participant. ``participant_stimuli`` can return a list of tables
   (for example the fit rows, then the test rows): a session never holds rows of two tables, and the rows of the
   tables follow each other in the positions that ``add`` gets (step 2); ``data`` gets the list. A fact of one
   participant goes on the score through the facts that ``fit`` and ``value`` return (they are written in
   ``per_participant``), not through ``stated``.
2. The class asks the subject for ``neural:<region>`` on the inputs the plugin states (``inputs``: image,
   video, sound), in one session over the stimuli, or one session per ``rows_per_session`` rows; it averages
   the time bins and puts each session's rows in table order. ``time_bins`` (optional) are the time bins
   ``[(start, end), ...]`` in ms that each session asks (``timebins`` of the benchmark, which the memory probe
   asks too); a response time bin outside them is an error. A response with no time axis is one response
   for each stimulus. This class chooses to give that response to the fit of each target column, so a target
   of sensors by time (its columns flattened on the data side, one for each sensor at each time point) gets
   the same response for each time point; this is the choice of this benchmark class, not a rule for every
   benchmark: each benchmark decides how it uses time. A response with its own time bins is averaged over them, and the score states the count
   (``time_bins_averaged``, the largest count when the parts differ; not stated for a response with no time
   axis). A response with a value that is not a number (NaN or infinite) is an error of the run, before any
   fit (Contract Rule 6.2). ``consume`` (optional) returns
   ``(add, finish)``: ``add(values, layers, positions)`` takes each session's response (``positions``: its rows
   in the table) and keeps what the fit needs, so a long session is not held whole; ``finish()`` returns
   ``(features, layers)``, the features of the fit. With shared stimuli ``consume(stimuli, parts)`` gets the
   stimulus set and the kept part of each participant (read only; the features are made once for all
   participants), with own stimuli ``consume(part)`` the participant's part. Without it
   the sessions are joined and the features are the response. A response without a ``layer`` coordinate is
   one layer, named ``response``.
   ``inputs`` can map its one input channel to ``(show, adaptation)``, for a benchmark that shows its stimuli
   in a form of its own (shared stimuli only; one input format per benchmark, Contract Rules 5.1 and 5.9): the
   run shows ``show(stimuli)``, and its first row is the probe of the memory check. ``consume`` then gets that
   table in place of the stimulus set, and its ``finish`` gives one row per stimulus of the stimulus set, in its
   order (for example the mean of the frames of each clip). The score states the input (``scored_inputs``) and
   ``adaptation`` (``input_adaptation``: ``None`` for the form people saw, else the record of the adaptation).
   ``form`` (optional, in place of such a mapping) gives that form for a subject, for shared or own stimuli:
   ``form(subject)`` returns ``(show, scored_inputs, adaptation)`` at the start of a run, ``show(table)`` the table
   shown in place of each stimulus table (also the probe of the memory check), and the score states
   ``scored_inputs`` and ``adaptation`` the same way (for example the clip, or one frame for a subject that takes
   pictures only).
   The units of the response (their count and ``neuroid_id`` names, or the plain index; a response without names
   has only a count) are the same, in the same order, in each session of a run, for each part of the response
   (step 3); a session with other units is an error.
3. ``layers_per_pass`` (optional, with ``consume``): the class asks the response in parts of at most that
   many layers (``Session(layers_per_pass=...)``) and gives each part to ``add`` as it comes, so one part is
   held at a time, not the whole response. ``add`` then gets the same rows once per part, each time with
   other layers; a subject that answers in one event gives it once with every layer. The answers of one
   part (or of no part) are kept until they hold every row of the session, so a subject that answers one
   row per event is joined as before; a part that never gets every row, or no answer at all, is an error.
   The parts go to ``add`` in the order of their first answer, the order of the whole response.
   ``layers_per_pass='memory'``: the class picks one count for the run, before it records the first stimuli:
   one picture in parts of one layer gives the widest layer ``w`` (its values of one row: neuroids times time
   bins; a probe outside the score's record: it is not a measurement); the count is the largest ``k`` with
   ``rows * k * w * b * 2`` (``rows``: ``rows_per_session`` when stated, else the rows shown; ``b`` the plan's
   ``activation_dtype_bytes``, or the probed layer's item size when larger, 8 for float64; a part held twice
   while the extractor joins its batches) within 70 percent of the available host memory
   (30 percent kept for the band, the fit and the rest of the process), and at most the count of layers. Then
   the memory check of core judges that count (``check_memory`` with the plan's ``layers_per_pass = k`` and the
   width ``k * w``) when it is above 1; a count it refuses is lowered. One layer per pass is the plan that
   ``score(..., check_mem=True)`` judges before the run, so ``check_mem=False`` still overrides the check. The values do not depend on
   ``k``; the score states it once (``layers_per_pass``) and the part count.
   The activation store: the legacy store (``result_caching``, the vision ``PytorchWrapper``) keeps every layer of a
   model and stimulus set in one file, and loads and joins all stored layers for each new part (measured: up to 4.4
   copies of the stored layers). So before the first session of a run the class probes the layers (the picture
   above, also for an integer ``layers_per_pass``, one time for a run, outside the score's record). The probe runs
   with the store as it is: it stores its entry of one picture (``<stimuli>-layer-width``), which a later run with
   stored results only reads. When the response comes in more than one part (the count is below the count of layers), each
   session records inside ``activation_cache_disabled()`` of core; the fit and the data reading are outside it.
   One part keeps the store on, but with ``'memory'`` only when ``rows * layers * w * b * 5`` is within the same 70
   percent; else the count is lowered by one, so the run is in parts with the store off. With one layer the count
   stays 1 and the sessions record with the store off (``'off: the copies of the store do not fit'``). A later run of the same
   model and stimuli in parts computes the model passes again. When the user turned every store off
   (``store_enabled('')`` of core is False), or set stored results only (``RESULTCACHING_CACHEDONLY`` with a value
   other than empty or ``0``: ``1`` or a list of name prefixes), the class enters no switch and applies no
   five-copy rule (no probe for an integer). A list of name prefixes in ``RESULTCACHING_DISABLE`` changes nothing
   here: the switch turns every store off for the sessions and then gives the user's value back.
   The score states ``activation_store``, what this run did: ``'off: the response came in parts'``,
   ``'off: the copies of the store do not fit'``, or ``'not changed by this run'`` (the store on, or as the user
   set it). The provenance of each session states the store state itself (core writes its ``activation_store``).
   ``execution_plan`` (optional): fields of the ``ExecutionPlan`` that the plugin knows (for example the
   width the fit sees, ``metric_feature_width``); the fields the class sets itself are refused. A value may be
   a function with no argument, called when the plan is read (for example the bytes of the participants' data,
   ``data_bytes``, from small files of the data). ``n_extraction_presentations`` defaults to the rows of one
   session; a plugin whose shown table has more rows than its stimulus set states it. ``metric_width_factor``
   states that the fit sees that many times the width of the model (for example a window of feature rows side by
   side); the plan then counts that width for the fit.
   The plan's ``n_targets``: the largest target (voxels or vertices) of one participant, or a function that
   returns it from small files (no response is read); not stated, the memory check assumes 100 and says so.
4. ``fit(features, layers, part)`` gets the rows of the participant's target and returns
   ``(held-out r per voxel, facts)``; ``layers`` are those of ``finish()``, and ``part['response_layers']`` the
   layers in the order of the response (the order of the model's layers), the order of the facts it states per
   layer. The time steps of a time series (the response delay, the split by runs)
   are the plugin's parts, built from ``brainscore.temporal``.
5. ``value(benchmark, r, part)`` returns ``(value, median r, ceiling, facts)`` of the participant; ``value``
   and ``ceiling`` are both ``None`` when the benchmark measures no ceiling, else both numbers. The participant's
   facts give the median r as ``raw_name`` (``median_r`` by default; for example ``mean_r`` for a benchmark whose
   raw value of a participant is a mean).
6. The benchmark value is the mean of the values of the participants that count (the mean of their median r
   with no ceiling); ``raw`` and ``ceiling`` are the means of their median r and ceiling. ``stated(layers,
   fitted)`` (the layers in the order of the response) gives the attributes the score states beside the common ones; ``fitted`` maps each participant
   that counts to ``(part, r)``.
7. ``units(r, part)`` (with ``unit_rule``; required of a benchmark of many brain units) returns the rows of the
   participant in the table of the units as a mapping of plain values: ``r``, ``counted`` (a boolean for each
   unit), ``space`` (a name), ``index`` (integers), and ``ceiling``, ``fold``, ``hemisphere`` and ``region`` where
   they apply. It is called after ``value``, with the same ``r``. ``unit_rule`` is a mapping of plain fields:
   ``unit_value`` and, where they apply, ``ceiling``, ``normalization`` and ``ceiling_value``
   (``docs/reference/scores.md``); the class checks it and adds the fixed fields ``folds`` and ``participants``.
   The score states the rows of every participant that counts, in the order of the mean, as ``unit_scores``, and
   the rule as ``unit_rule``; ``region_score(score)`` gives the benchmark value from them.

The direct path (``direct`` and ``space``, both or neither): a subject with the trait ``units:<space>``
(``brainscore.model_helpers.direct.responds_in``) predicts the target units itself. The path comes from
``subject.traits`` before any session: a space that is not ``space`` and has no exact index map into it
(``direct_spaces``) is refused with ``ExecutionNotFeasibleError``. One session for each table; a response with a time
axis is refused. The units go in target order by ``participant``, ``space`` and ``index`` (the data part gives
``index``), never by position; a missing unit or head, or a unit given twice, is refused. ``direct(prediction,
part)`` replaces ``fit`` and returns ``(r, facts)``; steps 5 to 7 are the same. The score states
``neural_response`` (``docs/reference/scores.md``).
"""
import contextlib
import dataclasses
import hashlib
import os
from collections.abc import Mapping
from copy import deepcopy
from types import MappingProxyType
from typing import Callable, Iterable, Optional, Union

import numpy as np

from brainscore_core.benchmarks import BenchmarkBase
from brainscore_core.execution_plan import ExecutionPlan
from brainscore_core.metrics import Score
from brainscore.benchmarks._score import benchmark_score, checked_rule, join_unit_rows, not_estimated, unit_rows


class VoxelBenchmark(BenchmarkBase):
    """A region's responses to stimuli, predicted per participant (module docstring).

    Args:
        identifier: the registry key.
        region: the requested region (``neural:<region>``).
        participants: the participants scored.
        stimuli: returns the stimulus set every participant saw; called at first use, so construction reads
            no data. Give this or ``participant_stimuli``.
        participant_stimuli: returns the stimulus table of one participant.
        data, consume, fit, value, stated: the parts (module docstring).
        bibtex: the reference of the data.
        inputs: the input channels the benchmark sends, or a mapping of its one input to ``(show, adaptation)``
            (step 2).
        form: the shown form of the stimuli for a subject, ``form(subject) -> (show, scored_inputs, adaptation)``
            (step 2); not with a mapping in ``inputs``.
        time_bins: the time bins in ms that each session asks (step 2); ``None``: none asked.
        rows_per_session: the rows of one session; ``None``: one session over all rows.
        layers_per_pass: ask the response in parts of at most this many layers (module docstring, step 3).
        execution_plan: fields of the execution plan that the plugin states (module docstring, step 3).
        version, metric: the benchmark version and the name of the score's metric.
        raw_name: the name of a participant's raw value in its facts (step 5).
        measures_ceiling: the ``value`` part gives a ceiling (step 5); it chooses the reference text of
            ``benchmark.ceiling``. Only the text depends on it: a score with a measured ceiling carries that ceiling.
        units, unit_rule: the rows of a participant in the table of the units, and the rule that makes the value
            from the table (step 7).
        direct, space: the step that compares a direct prediction with a participant's target, and the space of
            the target units (module docstring, the direct path); ``None``: no direct path.
    """

    def __init__(self, identifier: str, *, region: str, participants: Iterable[str], data: Callable,
                 fit: Callable, value: Callable, stated: Callable, bibtex: str, stimuli: Optional[Callable] = None,
                 participant_stimuli: Optional[Callable] = None, consume: Optional[Callable] = None,
                 inputs: Union[Iterable[str], Mapping] = ('vision:image',), rows_per_session: Optional[int] = None,
                 layers_per_pass: Union[int, str, None] = None, execution_plan: Optional[dict] = None,
                 version: int = 1, metric: str = 'median_per_voxel_pearson_r', measures_ceiling: bool = False,
                 form: Optional[Callable] = None, time_bins: Optional[list] = None, raw_name: str = 'median_r',
                 units: Optional[Callable] = None, unit_rule: Optional[Mapping] = None,
                 direct: Optional[Callable] = None, space: Optional[str] = None):
        if (direct is None) != (space is None):
            raise ValueError('give the direct step (direct) with the space of the target units (space), both or '
                             'neither')
        # The spaces of a subject that this benchmark scores directly: its own, and each one with an exact index map.
        self.direct_spaces = frozenset() if direct is None else frozenset(
            {space, *(source for source, target in _INDEX_MAPS if target == space)})
        self._direct, self._space, self._path = direct, space, None
        if (units is None) != (unit_rule is None):
            raise ValueError('give the rows of the units (units) with the rule that makes the value from them '
                             '(unit_rule), both or neither')
        if (stimuli is None) == (participant_stimuli is None):
            raise ValueError('give the stimuli every participant saw (stimuli) or each participant\'s own '
                             '(participant_stimuli), one of the two')
        if layers_per_pass not in (None, 'memory') and (isinstance(layers_per_pass, bool)
                                                       or not isinstance(layers_per_pass, int) or layers_per_pass < 1):
            raise ValueError(f"layers_per_pass must be a positive int, 'memory' or None; got {layers_per_pass!r}.")
        if layers_per_pass is not None and consume is None:
            raise ValueError('layers_per_pass gives each part of the response to consume as it comes; '
                             'give consume, which keeps what the fit needs of each part')
        if isinstance(inputs, Mapping) and len(inputs) != 1:
            raise ValueError(f'a benchmark shows one input in its form (Contract Rule 5.1); got {list(inputs)}')
        if isinstance(inputs, Mapping) and stimuli is None:
            raise ValueError('a form of the input needs the stimuli every participant saw (stimuli)')
        if isinstance(inputs, Mapping) and form is not None:
            raise ValueError('give the form of the input in inputs (a mapping) or in form, not both')
        if isinstance(inputs, Mapping):         # the one input shown in a form of the benchmark
            channel, (show, adaptation) = next(iter(inputs.items()))

            def form(subject):
                return show, [channel], adaptation
        self._region, self._form, self._shown, self._time_bins = region, form, None, time_bins
        if time_bins is not None:
            self.timebins = [tuple(pair) for pair in time_bins]     # the memory probe asks them too
        self.required_input_channels = frozenset(inputs)
        self.requested_output_channels = frozenset({f'neural:{region}'})
        self._participants = tuple(participants)
        self._stimuli, self._participant_stimuli, self._stimulus_set, self._parts = (
            stimuli, participant_stimuli, None, None)
        self._data, self._consume, self._layers_per_pass = data, consume, layers_per_pass
        self._chosen = self._itemsize = self._store = None
        self._averaged = set()          # the time-bin counts of the responses this run averaged
        self._units = {}                # part of the response -> (count, digest of the names or None) of this run
        self._plan = {'metric_category': 'ridge', 'runs_ceiling_metric': False, **(execution_plan or {})}
        fields = {field.name for field in dataclasses.fields(_WidthPlan)} - _PLAN_OF_THE_CLASS
        if set(self._plan) - fields:
            raise ValueError(f'execution_plan takes {sorted(fields)}; got {sorted(set(self._plan) - fields)} (the '
                             f'class sets {sorted(_PLAN_OF_THE_CLASS)} itself).')
        self._fit, self._value, self._stated = fit, value, stated
        self._unit_rows, self._unit_rule = units, None if unit_rule is None else checked_rule(unit_rule)
        self._rows_per_session, self._metric, self._raw_name = rows_per_session, metric, raw_name
        super().__init__(identifier=identifier, version=version, parent='neural', ceiling=not_estimated(
            'The responses of the participants to the stimuli. Measure: sign(m) m^2 / C (voxel_score), m the median r '
            'over the targets that count and C their median reliability; the benchmark value is the mean over the '
            'participants of these values (a benchmark that takes them per fold or per time point first averages '
            'those). Ceiling: the reliability of each target, a share of variance, from the repeated presentations '
            'of the test stimuli; each score states it.') if measures_ceiling else not_estimated(
            'The fMRI responses of the participants. Measure: the raw correlation. No ceiling: none is measured.'),
            bibtex=bibtex)

    @property
    def stimulus_set(self):
        """The shared stimulus set (read at first use and kept), or the first participant's own (first) table
        (read each time, not kept)."""
        if self._stimuli is None:
            tables = self._participant_stimuli(self._participants[0])
            return tables[0] if isinstance(tables, (list, tuple)) else tables
        if self._stimulus_set is None:
            self._stimulus_set = self._stimuli()
        return self._stimulus_set

    @property
    def execution_plan(self) -> ExecutionPlan:
        plan = self._plan_fields()
        if 'n_extraction_presentations' not in plan:
            plan['n_extraction_presentations'] = self._rows_per_session or len(self.stimulus_set)
        probe = (self.stimulus_set.iloc[:1] if self._form is None else     # the shown table, made when probed
                 lambda subject: self._form(subject)[0](self.stimulus_set).iloc[:1])
        plan_class = _WidthPlan if 'metric_width_factor' in plan else ExecutionPlan
        return plan_class(probe_stimuli=probe, layers_per_pass=self._per_pass(), **plan)

    def _plan_fields(self) -> dict:
        """The plan fields of the plugin, a value given as a function read now (it may read small files of the
        data); the item size of the layer that the count from memory probed, when it is larger."""
        fields = {name: value() if callable(value) else value for name, value in self._plan.items()}
        if self._itemsize is not None:
            fields['activation_dtype_bytes'] = max(fields.get('activation_dtype_bytes', 4), self._itemsize)
        return fields

    def _record(self, subject, tables: list, add) -> None:
        """For each table, one session over every row, or one per ``rows_per_session`` rows; each session's
        response, time-averaged and in table order, goes to ``add(values, layers, positions)`` (the positions of
        a later table follow those of the tables before it)."""
        for offset, stimuli in zip(np.cumsum([0] + [len(table) for table in tables[:-1]]), tables):
            self._record_table(subject, stimuli, add, int(offset))

    def _record_table(self, subject, stimuli, add, offset: int) -> None:
        """The sessions of one table, whose first row is at ``offset``."""
        from brainscore_core.streaming_helpers import neural_response, stimulus_session
        channel = f'neural:{self._region}'
        step = self._rows_per_session or len(stimuli)
        for start in range(0, len(stimuli), step):
            chunk = stimuli
            if step < len(stimuli):
                chunk = stimuli.iloc[start:start + step]
                chunk.identifier = f'{stimuli.identifier}-{start}'
            positions = np.arange(offset + start, offset + start + len(chunk))
            if self._layers_per_pass is None:
                response = neural_response(subject, chunk, [channel], time_bins=self._time_bins)
                self._check(response, chunk, None)
                self._averaged.add(_add_response(response, chunk, positions, add, subject, channel))
                continue
            if self._store is None:         # once for the run
                self._store = self._plan_store(subject, chunk)
            session = stimulus_session(chunk, [channel], time_bins=self._time_bins, layers_per_pass=self._per_pass())
            session.source.history_limit = 0        # each part goes to add when it has every row; none is kept
            waiting, given = {}, []

            def take(event, chunk=chunk, positions=positions):
                part = (event.meta or {}).get('neuroid_part')      # a raw row of several values: refused at respond
                waiting.setdefault(part, []).append(event)
                # The parts go to add in the order of their first answer (the order of the whole response,
                # Session.collect): a part that has every row waits for the parts that began before it.
                while waiting:
                    first, events = next(iter(waiting.items()))
                    if sum(_row_count(e.payload) for e in events) < len(chunk):
                        break
                    del waiting[first]
                    given.append(first)
                    response = _joined_events(channel, events)
                    self._check(response, chunk, first)
                    self._averaged.add(_add_response(response, chunk, positions, add, subject, channel))
            with session.observe(on_output=take), _store_off(self._store in (_OFF_IN_PARTS, _OFF_NO_ROOM)):
                subject.participate(session)
            if not given and not waiting:
                raise ValueError(f'No emitted events for channel {channel!r}.')
            if waiting:
                part, events = next(iter(waiting.items()))
                raise ValueError(f'{channel}: the answer{"" if part is None else f" in part {part!r}"} holds '
                                 f'{sum(_row_count(e.payload) for e in events)} of the {len(chunk)} rows of '
                                 'its session.')

    def _check(self, response, stimuli, part) -> None:
        """The units of one response (``part``: its part of the layers, or None) are those of the first session of
        the run, and its time bins are inside the asked ones (step 2)."""
        channel = f'neural:{self._region}'
        units = (response.sizes['neuroid'], _unit_names(response))
        if self._units.setdefault(part, units) != units:
            raise ValueError(f'{channel}: the units of the session of {stimuli.identifier}'
                             f'{"" if part is None else f" (part {part!r})"} differ in identity, order or count from '
                             'those of the first session')
        if self._time_bins is None or 'time_bin' not in response.dims:
            return
        spans = []                      # the union of the asked bins: bins that touch or overlap are one span
        for low, high in sorted(self._time_bins):
            if spans and low <= spans[-1][1]:
                spans[-1][1] = max(spans[-1][1], high)
            else:
                spans.append([low, high])
        edges = []
        for edge in ('time_bin_start', 'time_bin_end'):     # a coordinate or a level of the time_bin index
            try:
                edges.append(np.asarray(response[edge].values, dtype=float))
            except KeyError:
                continue
        if not edges:                   # bins with no stated times: nothing to bound
            return
        bins = zip(*edges) if len(edges) == 2 else ((time, time) for time in edges[0])
        for start, end in bins:         # each edge in the same span (a reversed bin too; a NaN edge is in none)
            if not any(low <= start <= high and low <= end <= high for low, high in spans):
                raise ValueError(f'{channel}: a time bin lies outside the asked time bins '
                                 f'({", ".join(f"{low} to {high}" for low, high in spans)} ms)')

    def _per_pass(self):
        """The layers per pass of the sessions: the setting, or the count chosen for this run (1 before it is)."""
        return (self._chosen or 1) if self._layers_per_pass == 'memory' else self._layers_per_pass

    def _plan_store(self, subject, stimuli) -> str:
        """Before the first session of a run: the count of layers per pass and the store state (module docstring,
        step 3). Returns the ``activation_store`` the score states."""
        from brainscore_core.extraction_cache import store_enabled
        if not store_enabled('') or _cached_only_set():     # the run is as without this rule
            if self._layers_per_pass == 'memory':
                self._chosen, _ = self._from_memory(subject, stimuli, *self._probe(subject, stimuli), store=False)
            return _NOT_CHANGED
        widths, items = self._probe(subject, stimuli)
        crowded = False
        if self._layers_per_pass == 'memory':
            self._chosen, crowded = self._from_memory(subject, stimuli, widths, items, store=True)
        return _OFF_IN_PARTS if self._per_pass() < len(widths) else _OFF_NO_ROOM if crowded else _NOT_CHANGED

    def _probe(self, subject, stimuli) -> tuple:
        """``(widths, item sizes)`` of each layer, from one picture in parts of one layer: the width of a layer
        is the count of values of one row (its neuroids times its time bins, if any). The store is as it is: the
        entry of one picture is one row, and a later run with stored results only asks the store for it."""
        import contextvars
        from brainscore_core.streaming_helpers import stimulus_session
        one = stimuli.iloc[:1]
        one.identifier = f'{stimuli.identifier}-layer-width'
        session = stimulus_session(one, [f'neural:{self._region}'], time_bins=self._time_bins, layers_per_pass=1)
        session.source.history_limit = 0
        widths, items = [], []

        def probe():
            def note(event):
                widths.append(int(np.prod([size for dim, size in event.payload.sizes.items() if dim != 'presentation']))
                              if 'neuroid' in getattr(event.payload, 'sizes', {}) else np.shape(event.payload)[-1])
                items.append(np.asarray(event.payload).dtype.itemsize)
            with session.observe(on_output=note):
                subject.participate(session)
        # Outside the score's record (the probe is not a measurement); every other context value is kept.
        # Limit: the probe finds the score's record by the name of its context variable ('measure_record'), as core
        # offers no public name for a run with no record; a core test pins that name.
        context = contextvars.copy_context()
        context.run(lambda: [variable.set(None) for variable in list(context)
                             if variable.name == 'measure_record'] and None)
        context.run(probe)
        if not widths or not max(widths) > 0:
            raise ValueError(f'The probe of the layer width of neural:{self._region} gave no neuroid '
                             f'(widths {widths}).')
        return widths, items

    def _from_memory(self, subject, stimuli, widths, items, store: bool) -> tuple:
        """``(count, crowded)``: the layers per pass that the host memory holds for ``stimuli`` (module docstring,
        step 3), and whether one part of one layer has no room for the store's copies. ``store``: one part keeps
        the store on, so it needs room for the store's copies."""
        from brainscore_core import memory
        width = max(widths)
        self._itemsize = max(items)     # a float64 layer holds 8 bytes a value: the plan and the check count it
        # the rows of the largest session (a later participant's first session can have more rows than this one)
        rows = self._rows_per_session or len(stimuli)
        stated = self._plan.get('activation_dtype_bytes', 4)
        row = rows * width * max(stated() if callable(stated) else stated, self._itemsize)
        room = memory.get_host_available_memory() * (1 - _RESERVE)
        count = max(1, min(len(widths), int(room // (row * _TRANSIENT))))   # no more than the layers there are
        crowded = store and count == len(widths) and row * count * _STORE_COPIES > room
        if crowded and count > 1:
            count, crowded = count - 1, False       # no room for the store's copies: in parts, with the store off
        # The memory check of core judges a count above 1, and a refused count is lowered. One layer per pass is
        # the plan score() judged before the run (check_mem=True), so check_mem=False still overrides it.
        for count in range(count, 1, -1):
            self._chosen = count
            try:
                memory.check_memory(subject, self, feature_dim=count * width)
                return count, False
            except memory.MemoryError:          # the error class of core, not the built-in one
                continue
        return 1, crowded

    def _features_of(self, subject, stimuli, part, response_layers: list) -> tuple:
        """The features of the fit: of one participant (``part``), or, with shared stimuli, of all.
        ``response_layers`` gets the layers in the order of the response (the order of the model's layers)."""
        tables = list(stimuli) if isinstance(stimuli, (list, tuple)) else [stimuli]
        if self._shown is not None:
            tables = [self._shown[0](table) for table in tables]
        if self._path is not None:          # the direct path: the response itself, and the place of its units
            return self._direct_response(subject, tables)
        if self._consume is None:
            add, finish = _joined()
        else:
            add, finish = (self._consume(tables[0], MappingProxyType(self._parts)) if self._stimuli is not None
                           else self._consume(part))
        seen = {}

        def add_in_order(values, layers, positions):
            seen.update(dict.fromkeys(layers))
            add(values, layers, positions)
        self._record(subject, tables, add_in_order)
        response_layers.extend(seen)
        return finish()

    def _parts_of(self, subject):
        """``(participant, part, features, layers)`` of each participant, in order (module docstring, step 1)."""
        if self._stimuli is None:           # each participant's own stimuli: one at a time, not kept
            for participant in self._participants:
                stimuli = self._participant_stimuli(participant)
                part = self._data(participant, stimuli)
                if 'excluded' in part:
                    yield participant, part, None, None
                else:
                    part['response_layers'] = []
                    yield participant, part, *self._features_of(subject, stimuli, part, part['response_layers'])
                del stimuli, part           # freed before the next participant is read
            return
        stimuli = self.stimulus_set
        if self._parts is None:      # read once, before the first run
            self._parts = {participant: self._data(participant, stimuli) for participant in self._participants}
        shared, response_layers = None, []
        order = np.asarray(stimuli['stimulus_id']).astype(str)
        for participant, kept in self._parts.items():
            part = dict(kept)               # a part a run writes on is not the kept one
            if 'excluded' in part:
                yield participant, part, None, None
                continue
            if shared is None:
                shared = self._features_of(subject, stimuli, None, response_layers)
            part['response_layers'] = response_layers
            yield participant, part, shared[0][_rows(order, part['stimulus_id'], 'the stimulus set')], shared[1]

    def _direct_response(self, subject, tables: list) -> tuple:
        """``(values, units)``: the response rows in table order and the place of each unit."""
        from brainscore.presentation import response_stimulus_ids
        from brainscore_core.streaming_helpers import neural_response
        channel = f'neural:{self._region}'
        blocks, units = [], None
        for stimuli in tables:
            response = neural_response(subject, stimuli, [channel], time_bins=self._time_bins)
            if 'time_bin' in response.dims:
                raise ValueError(f'{channel}: a direct response gives one value for each stimulus and unit; this '
                                 f'one has {response.sizes["time_bin"]} time bins. The model reduces its time course '
                                 'itself and states how (the time sentence of responds_in).')
            response = response.transpose('presentation', 'neuroid')
            places = _response_units(response, self._path, channel)
            if units is None:
                units = places
                self._stated_by_subject = dict(response.attrs.get('provenance') or {})
            elif any(not np.array_equal(units[name], places[name]) for name in units):
                raise ValueError(f'{channel}: the units of the session of {stimuli.identifier} differ in identity, '
                                 'order or count from those of the first session')
            ids = np.asarray(response_stimulus_ids(response, stimuli['stimulus_id'])).astype(str)
            blocks.append(np.asarray(response.values)[_rows(
                ids, stimuli['stimulus_id'], 'the response (a response answers every stimulus shown)')])
        self._heads = 'group' if units['participant'] is None else 'own'
        return (blocks[0] if len(blocks) == 1 else np.concatenate(blocks)), units

    def _direct_step(self, participant: str, values, units: dict, part) -> tuple:
        """``direct`` on the participant's target units, matched by name; then the null (``null_raw``)."""
        channel = f'neural:{self._region}'
        if 'index' not in part:
            raise ValueError(f'{self.identifier}: the data part gives the place of each target column in '
                             f'{self._space} (index); the direct path matches the units by it')
        columns = np.arange(len(units['index']))
        if units['participant'] is not None:
            columns = np.flatnonzero(units['participant'] == participant)
            if not columns.size:
                raise ValueError(f'{channel}: the response has no head for the participant {participant!r} (its '
                                 f'heads: {sorted(set(units["participant"]))}); a model with own heads gives one '
                                 'for each participant of the benchmark')
        index = units['index'][columns]
        if self._path != self._space:
            index = _INDEX_MAPS[(self._path, self._space)][0](index)
        place = {}
        for column, key in zip(columns.tolist(), index.tolist()):
            if place.setdefault(key, column) != column:
                raise ValueError(f'{channel}: the response gives the unit {key} of {self._space} twice'
                                 f'{"" if units["participant"] is None else f" for {participant!r}"}')
        wanted = np.asarray(part['index']).tolist()
        missing = [key for key in wanted if key not in place]
        if missing:
            raise ValueError(f'{channel}: the response gives no unit for {len(missing)} of the {len(wanted)} target '
                             f'units of {participant!r} (for example the unit {missing[0]} of {self._space}). A '
                             'direct response gives every unit of the benchmark; read a part of the score with '
                             'region_score(score, mask).')
        prediction = values[:, [place[key] for key in wanted]]
        compared = self._direct(prediction, part)       # its errors stop the score; the null's never do
        # The null: the held-out rows (part['test'], any row selector, else every row) permuted among themselves,
        # seed 0, so it uses the same stimuli and never a fit row. It runs on a deep copy of the part, so it cannot
        # change the actual value; any failure of it is stated (null_raw_reason) and the score stands.
        try:
            rows = np.arange(len(prediction))[part.get('test', slice(None))]
            permuted = prediction.copy()
            permuted[rows] = prediction[rows[np.random.default_rng(0).permutation(len(rows))]]
            null, _ = self._direct(permuted, deepcopy(part))
            self._nulls.append(self._value(self, null, deepcopy(part))[1])
        except Exception as error:      # noqa: BLE001 - the null is a check beside the score, never a condition of it
            self._null_reasons.append(f'{participant}: {type(error).__name__}: {error}')
        return compared

    def _direct_record(self) -> dict:
        """``neural_response`` of a direct score (module docstring)."""
        mapped = self._path != self._space
        return {'format': f'neural:{self._region}', 'method': 'direct', 'space': self._path,
                'index_map': _INDEX_MAPS[(self._path, self._space)][1] if mapped else None,
                'participant_heads': self._heads,
                'time': self._stated_by_subject.get('time', _NOT_STATED),
                'training_data': self._stated_by_subject.get('training_data', _NOT_STATED),
                'null_raw': None if self._null_reasons else float(np.mean(self._nulls)),
                'null_raw_reason': '; '.join(self._null_reasons) or None}

    def __call__(self, subject) -> Score:
        self._chosen = self._itemsize = self._store = None      # chosen once for this run (step 3)
        self._averaged, self._units = set(), {}
        self._nulls, self._null_reasons, self._stated_by_subject, self._heads = [], [], {}, None
        try:
            # The path, from the declarations alone: before the form, the probe and the first session.
            refusal = direct_refusal(subject, self)
            if refusal is not None:
                from brainscore_core.compatibility import ExecutionNotFeasibleError
                raise ExecutionNotFeasibleError(refusal, channels=self.requested_output_channels)
            self._path = units_space(subject)
            self._shown = None if self._form is None else self._form(subject)
            return self._score(subject)
        finally:
            self._chosen = self._itemsize = self._store = self._shown = None  # used again: the plan of one layer
            self._path = None

    def _score(self, subject) -> Score:
        by_participant, fitted, values, raws, ceilings, layers, rows = {}, {}, [], [], [], None, []
        own = self._stimuli is None         # a participant's own stimuli: its part is freed after its value
        form = {} if self._shown is None else {'scored_inputs': list(self._shown[1]),
                                               'input_adaptation': self._shown[2]}
        for participant, part, features, part_layers in self._parts_of(subject):
            if 'excluded' in part:
                by_participant[participant] = dict(part['facts'], excluded=part['excluded'])
                continue
            layers = part['response_layers']
            r, fit_facts = (self._fit(features, part_layers, part) if self._path is None
                            else self._direct_step(participant, features, part_layers, part))
            del features
            value, median_r, ceiling, facts = self._value(self, r, part)
            if (value is None) != (ceiling is None):
                raise ValueError(f'{self.identifier}, {participant}: a value and a ceiling are both given or both '
                                 f'absent; got value {value} and ceiling {ceiling}.')
            entry = {**part['facts'], **fit_facts}
            if value is not None:
                entry['value'] = value
            entry[self._raw_name] = median_r
            by_participant[participant] = {**entry, **facts}
            if self._unit_rows is not None:
                rows.append(unit_rows(participant, **self._unit_rows(r, part)))
            fitted[participant] = (None if own else part, r)
            del part
            values.append(value)
            raws.append(median_r)
            ceilings.append(ceiling)
        if not fitted:
            raise ValueError(f'no participant counts in {self._region}: nothing to score ({by_participant}).')
        if None in ceilings and any(ceiling is not None for ceiling in ceilings):
            raise ValueError(f'some participants of {self.identifier} have a ceiling and some none: {ceilings}')
        measured = None not in ceilings        # else no ceiling: the raw score, benchmark.ceiling not_estimated()
        averaged = self._averaged - {None}
        if averaged:
            form['time_bins_averaged'] = max(averaged)
        if self._store is not None:
            form['activation_store'] = self._store
        if rows:
            form.update(unit_scores=join_unit_rows(rows), unit_rule=dict(self._unit_rule))
        if self._path is not None:
            form['neural_response'] = self._direct_record()
        return benchmark_score(
            self, value=float(np.mean(values)) if measured else None, raw=float(np.mean(raws)),
            ceiling=Score(float(np.mean(ceilings))) if measured else None, metric=self._metric,
            participants=sorted(fitted),
            per_participant=by_participant, region=self._region, **form,
            **self._stated(layers, fitted))


_TRANSIENT = 2.0     # the extractor joins its batches: a part is held up to twice
_RESERVE = 0.3       # of the available memory, kept for the band, the fit and the rest of the process
_STORE_COPIES = 5     # the legacy activation store holds up to 4.4 copies of the layers it merges (measured)
_PLAN_OF_THE_CLASS = {'probe_stimuli', 'layers_per_pass'}
_OFF_IN_PARTS = 'off: the response came in parts'
_OFF_NO_ROOM = 'off: the copies of the store do not fit'
_NOT_CHANGED = 'not changed by this run'
_NOT_STATED = 'not stated'
_UNITS = 'units:'
_FSAVERAGE5_HEMISPHERE, _FSAVERAGE_HEMISPHERE = 10242, 163842


def _fsaverage5_in_fsaverage(index):
    """The fsaverage index of each fsaverage5 vertex (the first 10,242 of each hemisphere, left first)."""
    index = np.asarray(index)
    right = index >= _FSAVERAGE5_HEMISPHERE
    return np.where(right, index - _FSAVERAGE5_HEMISPHERE + _FSAVERAGE_HEMISPHERE, index)


# (space of the subject, space of the benchmark) -> (the map of the index, the sentence the score states).
_INDEX_MAPS = {('fsaverage5', 'fsaverage'): (
    _fsaverage5_in_fsaverage, 'fsaverage5 vertex i of a hemisphere is fsaverage vertex i of that hemisphere: '
                              'index j of fsaverage5 is j (left, j < 10242) or j - 10242 + 163842 (right)')}


def units_space(subject) -> Optional[str]:
    """The space of the subject's trait ``units:<space>``, or None."""
    spaces = sorted(trait[len(_UNITS):] for trait in subject.traits if trait.startswith(_UNITS))
    if len(spaces) > 1:
        raise ValueError(f'a subject predicts the units of one space; {subject.identifier} declares '
                         f'{[_UNITS + space for space in spaces]}')
    return spaces[0] if spaces else None


def direct_refusal(subject, benchmark) -> Optional[str]:
    """Why ``benchmark`` (its ``direct_spaces``) cannot score the ``units:`` subject directly, or None."""
    space = units_space(subject)
    spaces = getattr(benchmark, 'direct_spaces', frozenset())
    if space is None or space in spaces:
        return None
    return (f'{subject.identifier} predicts the units of {space} itself ({_UNITS}{space}), and '
            f'{getattr(benchmark, "identifier", benchmark)} has no direct step for {space} (its direct spaces: '
            f'{sorted(spaces) or "none"}). Score the fitted twin of the model there.')


def check_direct_step(subject, benchmark) -> None:
    """Raise ``CompatibilityError`` (N/A in ``score()``) with ``direct_refusal``, if any."""
    refusal = direct_refusal(subject, benchmark)
    if refusal is not None:
        from brainscore_core.compatibility import CompatibilityError
        raise CompatibilityError(refusal)


def _response_units(response, space: str, channel: str) -> dict:
    """``participant`` (None for a group prediction), ``space`` and ``index`` of each unit."""
    def coordinate(name):
        try:
            values = response[name]
        except KeyError:
            return None
        if values.dims != ('neuroid',):         # a label on another axis is no place of a unit
            raise ValueError(f'{channel}: {name} names the place of each unit, on the neuroid axis only; it is on '
                             f'{values.dims}')
        return np.asarray(values.values)
    spaces, index = coordinate('space'), coordinate('index')
    if spaces is None or index is None or index.dtype.kind not in 'iu':
        raise ValueError(f'{channel}: a direct response names the place of each unit on neuroid: space (a name) and '
                         'index (integers)')
    if set(spaces.astype(str)) != {space}:
        raise ValueError(f'{channel}: the units of the response are in {sorted(set(spaces.astype(str)))}; the '
                         f'subject declares {_UNITS}{space}')
    participant = coordinate('participant')
    return {'participant': None if participant is None else participant.astype(str), 'space': spaces.astype(str),
            'index': index.astype(np.int64)}


def _cached_only_set() -> bool:
    """Whether the user set stored results only (``RESULTCACHING_CACHEDONLY``: ``1`` or a list of name prefixes)."""
    # Read by name: ``cached_only`` of ``result_caching`` only matches an entry name, and the names of the entries
    # of a run are not known here; a list of name prefixes is a setting too. Rule R18 does not name this variable.
    return os.environ.get('RESULTCACHING_CACHEDONLY', '') not in ('', '0')


def _store_off(off: bool):
    """The switch of core that turns the activation store off, when ``off``; else nothing."""
    from brainscore_core.extraction_cache import activation_cache_disabled
    return activation_cache_disabled() if off else contextlib.nullcontext()


def _row_count(payload) -> int:
    """The rows of one answer: its presentations, or one for a raw array of one trial."""
    return payload.sizes['presentation'] if 'presentation' in getattr(payload, 'dims', ()) else 1


def _joined_events(channel, events):
    """The answers of one part as one assembly over presentation, as ``Session.collect`` joins them; a raw
    array of one trial is one row, named by its ``meta['stimulus_id']``."""
    import xarray as xr
    from brainscore_core.supported_data_standards.brainio.assemblies import NeuroidAssembly
    payloads = [event.payload for event in events]
    if all('presentation' in getattr(payload, 'dims', ()) for payload in payloads):
        return payloads[0] if len(payloads) == 1 else xr.concat(payloads, dim='presentation', join='exact')
    values = np.stack([np.asarray(payload).reshape(-1) for payload in payloads])
    return NeuroidAssembly(values, dims=['presentation', 'neuroid'], coords={
        'stimulus_id': ('presentation', [(event.meta or {}).get('stimulus_id', i) for i, event in enumerate(events)]),
        'stimulus_index': ('presentation', list(range(len(events)))),
        'neuroid_id': ('neuroid', [f'{channel}.{i}' for i in range(values.shape[1])])})


def _add_response(response, stimuli, positions, add, subject, channel) -> Optional[int]:
    """Give one response (an assembly of every row of ``stimuli``, time bins averaged) to ``add`` in table order;
    return the count of its time bins, ``None`` for a response with no time axis.
    A response with a value that is not a number never reaches here: the session refuses it (the channel catalog of
    core), so the mean skips none."""
    from brainscore.presentation import response_stimulus_ids     # each stimulus shown, answered once
    ids = np.asarray(response_stimulus_ids(response, stimuli['stimulus_id'])).astype(str)
    # Limit: for a response with a time axis, the mean over time of a response that comes in parts can differ in the
    # last digits of a 32-bit number from the mean of a whole response, because the order of the sum depends on the
    # memory layout; the value of a video or sound model can so differ in its last digits between machines with
    # different memory.
    # Limit: a response with its own time bins is averaged over them before the fit: a voxel benchmark scores one static
    # response of each stimulus (static-feature encoding), not the dynamics of a model; the score states the count
    # (time_bins_averaged). A benchmark that fits a model's time bins to those of the data is later work.
    bins = response.sizes.get('time_bin')
    if bins is not None:
        response = response.mean('time_bin')
    response = response.transpose('presentation', 'neuroid')
    try:                        # a coordinate, or a level of the neuroid index
        layers = np.asarray(response['layer'].values).astype(str)
    except KeyError:
        layers = np.full(response.sizes['neuroid'], 'response')
    rows = _rows(ids, stimuli['stimulus_id'], 'the response (a response answers every stimulus shown)')
    values = np.asarray(response.values)
    if not np.array_equal(rows, np.arange(len(rows))):      # rows in another order: put them in order
        values = values[rows]
    add(values, layers, positions)
    return bins




def _unit_names(response) -> Optional[str]:
    """A digest of the names of the units (``neuroid_id``, a coordinate or a level of the neuroid index, else the
    plain index), or None for units without names."""
    import pandas as pd
    try:
        names = response['neuroid_id'].values
    except KeyError:
        index = response.indexes.get('neuroid')
        if index is None or isinstance(index, pd.MultiIndex):
            return None
        names = index.values
    return hashlib.sha256(pd.util.hash_array(np.asarray(names, dtype=object)).tobytes()).hexdigest()


@dataclasses.dataclass(frozen=True)
class _WidthPlan(ExecutionPlan):
    """The plan of a fit that sees ``metric_width_factor`` times the width that the plan counts otherwise (for example
    a window of feature rows side by side)."""
    metric_width_factor: int = 1

    def resolved_metric_feature_width(self, raw_feature_width: int) -> int:
        return self.metric_width_factor * super().resolved_metric_feature_width(raw_feature_width)


def _joined():
    """Without ``consume``: the sessions' responses joined in table order."""
    blocks, kept = [], {}

    def add(values, layers, positions):
        blocks.append(values)
        kept['layers'] = layers
    return add, lambda: (blocks[0] if len(blocks) == 1 else np.concatenate(blocks), kept['layers'])


def _rows(have, wanted, who: str) -> np.ndarray:
    """The row of each wanted stimulus identifier in ``have``."""
    place = {stimulus_id: row for row, stimulus_id in enumerate(have)}
    missing = [stimulus_id for stimulus_id in wanted if stimulus_id not in place]
    if missing:
        raise ValueError(f'{who} has no row for {len(missing)} stimuli (for example {missing[0]}).')
    return np.array([place[stimulus_id] for stimulus_id in wanted])
