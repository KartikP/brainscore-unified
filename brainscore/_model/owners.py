"""Which part of a BrainScoreModel owns which answer format (rule 4.11).

The formats each part gives, the formats a model declares, and the check of the
``behavior_map`` statement at construction, with the line to write when a statement
is missing. Also the one decision of the part that answers a session
(``choose_part``) and, within generation, of the answer or the reply part
(``by_answer``): the session plan (``plan.plan_session``) makes it once, and the
answering code (``behavioral``) reads it from the plan.
"""

from typing import Dict, NamedTuple, Optional, Tuple
from brainscore_core.compatibility import ExecutionNotFeasibleError


# A likelihood part gives each option's summed log probability: the continuation
# log-probability format (Response Format Standard, F6), asked for on this output channel.
LOG_PROBABILITIES = 'behavior:log_probabilities'


# The answer formats of each part kind (Response Format Standard 4.2; rule
# 4.11): format -> None when the part gives it natively, else the conversion
# that derives it. ``answer`` and ``reply`` are the two kinds of the part
# ``generation``. The likelihood gives the log probabilities natively. ``'link'``:
# ``behavior:rt`` follows the owner of ``behavior:probabilities`` and is
# never stated. Bare ``behavior`` is no part's format: it carries the answer of a response
# task under its first format, given by that format's owner (``_declared_formats``).
_PART_FORMATS = {
    'answer': {'behavior:choice': None},
    'reply': {'behavior:choice': None, 'behavior:rating': None, 'behavior:text': None},
    'likelihood': {LOG_PROBABILITIES: None, 'behavior:probabilities': 'softmax',
                   'behavior:choice': 'softmax_argmax', 'behavior:rt': 'link'},
    'readout': {'behavior:probabilities': None, 'behavior:rating': None,
                'behavior:choice': 'argmax', 'behavior:rt': 'link'},
}


def _formats_by_part(subject) -> Dict[str, Dict[str, Optional[str]]]:
    """The answer formats of each wired part, read from ``_PART_FORMATS``.

    Per part, format -> ``None`` (native) or the conversion that derives it.
    """
    wired = {'answer': subject._answer, 'reply': subject._reply,
             'likelihood': subject._likelihood, 'readout': subject._behavioral_readout_layer}
    parts: Dict[str, Dict[str, Optional[str]]] = {}
    for kind, formats in _PART_FORMATS.items():
        if wired[kind] is not None:
            part = 'generation' if kind in ('answer', 'reply') else kind
            parts.setdefault(part, {}).update(formats)
    return parts


def _declared_formats(subject) -> set:
    """The answer formats the subject declares (rules 2.4, 4.11): each format with an owner.

    A format has an owner when a statement names it or exactly one part gives it
    natively (``behavior_map``); a derived format with no statement has none, so
    it is not declared. Bare ``behavior`` is declared when ``answer=`` or a readout
    with an extractor is wired. A ``'link'`` format (``behavior:rt``) is declared with
    ``behavior:probabilities``, whose owner gives it.
    """
    declared = set(subject._behavioral.owners)
    if subject._answer is not None or (subject._behavioral_readout_layer is not None
                                       and subject._extractors):
        declared.add('behavior')
    if 'behavior:probabilities' in declared:
        declared |= {f for formats in _PART_FORMATS.values() for f, how in formats.items()
                     if how == 'link'}
    return declared


def statement_hint(subject, missing, required_traits=()) -> str:
    """The statement that would declare each missing format a wired part only derives.

    A refusal names the exact line to write, for example
    ``behavior_map={'behavior:choice': ('readout', 'argmax')}``.
    With two candidate parts it names each line and asks for one. A part whose owner
    of ``behavior:choice`` would not give the choice traits in ``required_traits`` is
    not named: that statement would leave the subject N/A. Empty when no wired
    part derives a missing format.
    """
    parts = _formats_by_part(subject)
    if not subject._extractors:
        parts.pop('readout', None)
    needed = set(required_traits) & {ANY_LABELS, IMAGENET_LABELS}
    lines = []
    for channel in sorted(missing):
        candidates = [(part, formats[channel]) for part, formats in sorted(parts.items())
                      if formats.get(channel) not in (None, 'link')
                      and (channel != 'behavior:choice' or needed <= _CHOICE_TRAITS.get(part, set()))]
        written = [f"behavior_map={{{channel!r}: ({part!r}, {how!r})}}"
                   for part, how in candidates]
        if len(written) == 1:
            lines.append(f' {channel!r} is derived by a wired part; state it: {written[0]}.')
        elif written:
            lines.append(f' {channel!r} is derived by {len(written)} wired parts; state one: '
                         + ' or '.join(written) + '.')
    return ''.join(lines)


# The methods an ``answer=`` part states in place of ``generation`` (rule 4.11). Such a part
# reads no instruction, and no reply stands in for it. ``similarity``: an answer chosen by the
# similarity of an input to each option. ``classifier``: an answer read from the network's own
# fixed output classes; it answers only labels that map to its classes.
ANSWER_METHODS = ('similarity', 'classifier')
# The methods a part states (the record's ``method``) and the argument that wires each.
_ARGUMENTS = {'generation': 'answer= or reply=', 'likelihood': 'likelihood=',
              'readout': 'behavioral_readout_layer= (with an extractor)',
              **{method: 'answer=' for method in ANSWER_METHODS}}


# The traits each owner of ``behavior:choice`` gives (rule 5.10, ADR-0088 decision 5).
# ``choice:any_labels``: the subject answers a choice among labels that the task names, with no
# fitting stimuli. ``choice:imagenet_labels``: it answers a choice among ImageNet labels. A
# readout owner gives neither: it needs fitting stimuli.
ANY_LABELS, IMAGENET_LABELS = 'choice:any_labels', 'choice:imagenet_labels'
_CHOICE_TRAITS = {'generation': {ANY_LABELS, IMAGENET_LABELS},
                  'likelihood': {ANY_LABELS, IMAGENET_LABELS},
                  'similarity': {ANY_LABELS, IMAGENET_LABELS},
                  'classifier': {IMAGENET_LABELS}}


def choice_traits(subject) -> set:
    """The choice traits of the subject, from the owner of its ``behavior:choice`` (rule 5.10)."""
    return set(_CHOICE_TRAITS.get(subject._behavioral.owners.get('behavior:choice'), ()))


def behavior_map(subject, stated) -> Dict[str, str]:
    """Check the owner statements at construction; return the owner part of each format (rule 4.11).

    ``stated`` is the ``behavior_map`` argument of the model: format ->
    a part (``'generation'``, ``'likelihood'``, ``'readout'``, or a method of
    ``ANSWER_METHODS`` for an ``answer=`` part) for a format the part gives natively, or ``(part, conversion)`` for a format it derives
    (``_PART_FORMATS``). A format with exactly one native part is owned by that
    part without a statement; a format with two or more native parts needs a
    statement. A wrong statement fails with a message that says what to write.
    """
    who = f"Subject '{subject.identifier}': "
    prefix = who + "behavior_map "
    parts = _formats_by_part(subject)
    if not subject._extractors:
        parts.pop('readout', None)   # a readout layer without an extractor never answers
    followers = {f for formats in _PART_FORMATS.values() for f, how in formats.items()
                 if how == 'link'}
    formats = sorted({f for kinds in _PART_FORMATS.values() for f in kinds} - followers)
    stated_parts = dict(parts)
    if subject._answer is not None:
        stated_parts.update({method: dict(_PART_FORMATS['answer']) for method in ANSWER_METHODS})
    owners: Dict[str, str] = {}
    for key, value in (stated or {}).items():
        if key == 'behavior':
            raise ValueError(f"{prefix}names 'behavior'. Delete this line: bare 'behavior' "
                             f"carries the answer of a response task under its first format, "
                             f"given by the owner of that format; it takes no statement.")
        if key in followers:
            raise ValueError(f"{prefix}names {key!r}: {key!r} follows the owner of "
                             f"'behavior:probabilities'; state that owner instead.")
        if key not in formats:
            raise ValueError(f"{prefix}names {key!r}, which is not a response format. "
                             f"Formats: {formats}.")
        if not (isinstance(value, str) or (type(value) is tuple and len(value) == 2
                                           and all(isinstance(v, str) for v in value))):
            raise ValueError(f"{prefix}gives {value!r} for {key!r}; a statement is a part "
                             f"('readout') or a tuple of a part and a conversion "
                             f"(('readout', 'argmax')).")
        part, conversion = (value, None) if isinstance(value, str) else value
        if part not in _ARGUMENTS:
            raise ValueError(f"{prefix}names the part {part!r} for {key!r}; parts are "
                             + ', '.join(map(repr, _ARGUMENTS)) + '.')
        if conversion is not None and conversion not in ('argmax', 'softmax', 'softmax_argmax'):
            raise ValueError(f"{prefix}names the conversion {conversion!r} for {key!r}; "
                             f"conversions are 'argmax', 'softmax', 'softmax_argmax'.")
        if part not in stated_parts:
            raise ValueError(f"{prefix}names {part!r} for {key!r}, but no {_ARGUMENTS[part]} "
                             f"part is wired.")
        if key not in stated_parts[part]:
            givers = sorted(p for p, given in stated_parts.items() if key in given)
            raise ValueError(f"{prefix}names {part!r} for {key!r}, but {part!r} does not give "
                             f"{key!r}. Parts of this subject that give it: {givers}.")
        given = stated_parts[part][key]
        if conversion is None and given is not None:
            raise ValueError(f"{prefix}{part!r} gives {key!r} only by a conversion. "
                             f"Write {key!r}: ({part!r}, {given!r}).")
        if conversion is not None and given is None:
            raise ValueError(f"{prefix}{part!r} gives {key!r} natively. Write {key!r}: {part!r}.")
        if conversion != given:
            raise ValueError(f"{prefix}{part!r} gives {key!r} by {given!r}, not by "
                             f"{conversion!r}. Write ({part!r}, {given!r}).")
        owners[key] = part
    for output in formats:
        native = sorted(p for p, given in parts.items()
                        if output in given and given[output] is None)
        if output in owners or not native:
            continue
        if len(native) > 1:
            raise ValueError(
                f"{who}the parts {native} give {output!r} natively. State the owner: "
                f"behavior_map={{{output!r}: {native[0]!r}}} (or "
                + ' or '.join(repr(p) for p in native[1:]) + ').')
        owners[output] = native[0]
    return owners


def by_answer(model, task) -> bool:
    """Within generation, whether the ``answer`` part answers ``task`` (else the ``reply`` part).

    A plain Choice goes to answer= when it is wired: the call a
    registration makes for a choice. The reply, which receives the full prompt,
    answers task settings (verbatim, present, options per row), a Scale or a
    Text, trial history, or when answer= is absent. A session decides it once,
    in its plan. When the registration states a method of ``ANSWER_METHODS`` for the choice, the
    answer part answers every Choice; a setting it cannot serve is refused.
    """
    from brainscore_core.responses import Choice
    owner, response = model, task.response
    if model._behavioral.owners.get('behavior:choice') in ANSWER_METHODS:
        # The stated owner is the answer part: no reply stands in (rule 4.11).
        return owner._answer is not None and isinstance(response, Choice)
    return (owner._answer is not None and isinstance(response, Choice)
            and not response.verbatim and task.present is None
            and not isinstance(response.labels, str) and owner._memory != 'trial_history')


def _owner_serving(model, output, can, task, settings, missing=None) -> Optional[str]:
    """The owner of the answer format ``output``, when it can serve ``task`` (rule 4.11).

    ``missing``: for a part that the task leaves without what it needs, ``(what is absent, what
    to add)``; a refusal of that owner says both.

    The owner is the stated part, or the one part that gives the format natively
    (``behavior_map``). A part that only derives the format owns it only by a
    statement. When the owner cannot serve the task form, the task is refused before
    any compute: no other part answers a format it does not own. ``None``: no part gives it.

    Limit: a subject whose only choice-giving part derives the choice (a likelihood-only
    part set) and that states no choice owner is refused, with the statement to write, also
    when it records a region with probabilities; write the statement the error names.
    """
    formats = _formats_by_part(model)
    givers = sorted(p for p, given in formats.items() if output in given)
    stated = model._behavioral.owners.get(output)
    owner = 'generation' if stated in ANSWER_METHODS else stated
    if owner is None and givers:
        raise ExecutionNotFeasibleError(
            f"Subject '{model.identifier}': the parts {givers} derive {output!r} and no "
            f"owner is stated." + statement_hint(model, [output]), task_type=task.task_type)
    if owner is None or (stated not in ANSWER_METHODS
                         and not (can.get(owner) or any(can.get(p) for p in givers))):
        return None          # no part can serve it: the caller names what each needs
    # A stated answer method is refused by name: the paths of the caller do not apply.
    if not can.get(owner):
        absent, add = (missing or {}).get(owner, (None, None))
        steps = ' and '.join(['remove the named settings from the task'] * bool(settings) + [add] * bool(add))
        raise ExecutionNotFeasibleError(
            f"Subject '{model.identifier}': {output!r} is owned by {stated or owner!r}, which "
            f"cannot serve this task"
            + (f" (task settings: {', '.join(settings)})" if settings else '')
            + (f": {absent}" if absent else '')
            + '; no other part answers it. '
            + (steps[:1].upper() + steps[1:] if steps else 'Change the task')
            + f', or use a registration whose owner of {output!r} serves it.',
            task_type=task.task_type)
    return owner


# The formats of a response task on each side of a crossed likelihood/readout pair.
_CHOICE_SIDE = frozenset({'behavior', 'behavior:choice'})
_PROBABILITY_SIDE = frozenset({'behavior:probabilities', 'behavior:rt'})
_ANSWER_FORMATS = (('Choice', 'behavior:choice'), ('Scale', 'behavior:rating'),
                   ('Text', 'behavior:text'))


def choose_part(model, task, formats=(), recording: bool = False) -> Tuple[str, Optional[str]]:
    """The part that answers ``task`` on the requested ``formats`` and the probability source.

    The task decides what the subject does; the requested outputs decide what
    is measured (Contract Rule 4.5). Under a choice task the owner of the
    choice gives its answer, except that a session that requests only
    probabilities or a reaction time, records no region (``recording``), has
    trial memory ``'none'`` and a subject that keeps no trial history runs only
    their owner: nothing reads that answer. The
    owner of the probabilities runs when, and only when, the session requests
    probabilities or a reaction time. A format that the session does not request needs no owner:
    a reaction-time link names the rt format; it is no setting of the choice.

    A session that requests ``behavior:log_probabilities`` is answered by the
    likelihood, its only native owner: for a ``Segments`` task by its ``segment``
    layout, else only for a verbatim Choice; the
    choice and the probabilities it also requests come from that same pass
    (``softmax_argmax``, ``softmax``), so the likelihood runs once. The owner
    of the task's choice must also be able to serve the task, except in a
    session that requests only the log probabilities, records no region, has
    trial memory ``'none'`` and a subject that keeps no trial history.

    A task with a response is answered by the owner of its answer format
    (the response kind's own format: choice, rating or text) and, when
    ``formats`` request probabilities or a reaction time, its implied
    probabilities by the owner of ``behavior:probabilities`` (rule 4.11,
    ``behavior_map``); an owner that cannot serve the task's settings
    (``can`` below) is refused, no other part stands in. When the choice and the
    probabilities have two owners, a likelihood and a readout, one pass
    cannot give both: formats on one side are answered by that side's
    owner, formats on both sides are refused.

    A task that no part of the model can answer raises
    ``ExecutionNotFeasibleError`` before any compute. Sessions refuse with
    this choice; the refusal is an error of the run. A session makes it
    once, in its plan (``_model/plan.py``).
    """
    from brainscore_core.responses import Choice, Segments
    owner, response = model, task.response
    if isinstance(response, Segments):
        return _segments_part(owner, task)
    requested = set(formats)
    eligible = _eligibility(model, task, requested)
    source = None
    wanted = requested & _PROBABILITY_SIDE
    # Nothing reads the answer of the choice owner: no region is recorded and no later trial reads this one.
    unread = (not recording and task.trial_memory == 'none'
              and owner._memory != 'trial_history')
    # The requested formats decide the passes: the probability owner runs (first,
    # for a reply, so a recording comes from its pass) only when the session
    # requests probabilities or a reaction time.
    if isinstance(response, Choice) and wanted and not eligible.log_probabilities:
        source = _probability_owner(model, task, eligible)
        if not requested - _PROBABILITY_SIDE and unread:
            # Only the probability side is requested, no region is recorded and no later
            # trial reads this one: nothing reads an answer of the choice owner, so it
            # needs none and only the probability owner runs (ADR-0063 decision 1,
            # ADR-0073 decision 5).
            return source, source
    path = _answer_owner(model, task, eligible)
    if eligible.log_probabilities and not (requested == {LOG_PROBABILITIES} and unread):
        # The task's choice format keeps an owner that can serve the task; the likelihood
        # answers it here.
        # A session that requests only the log probabilities and that nothing else reads
        # needs no choice owner (as the probability-only pass below).
        choose_part(model, task, ['behavior:choice'])
    if eligible.log_probabilities:
        # One likelihood pass gives the log probabilities and what derives from them.
        return path, (path if wanted else None)
    if wanted and not requested - _PROBABILITY_SIDE and unread:
        # A probability-only session of a response with no implied probabilities.
        return source, source
    if {path, source} != {'likelihood', 'readout'}:
        return path, source
    if requested & _CHOICE_SIDE and wanted:
        raise ExecutionNotFeasibleError(
            f"Subject '{owner.identifier}' cannot give choices from its {path} part "
            f"and probabilities from its {source} part in one session; request one format "
            "in the session, or state one owner for both outputs.",
            task_type=task.task_type)
    return (source, source) if wanted else (path, None)


def _segments_part(owner, task) -> Tuple[str, None]:
    """The likelihood answers a ``Segments`` task, when its part states the segment layout."""
    # Only a likelihood part that states the segment layout answers it (ADR-0075).
    if owner._segment_likelihood is None:
        raise ExecutionNotFeasibleError(
            f"Subject '{owner.identifier}' cannot give {LOG_PROBABILITIES} for a "
            "Segments task: its likelihood= part states no 'segment' layout "
            "(likelihood={'continuation': ..., 'segment': ...}).", task_type=task.task_type)
    # The segment part scores the row's parts only: no instruction (it could stand in
    # for the row's text) and no earlier trials. The parts each trial shows are checked
    # before any call (_segment_answers).
    shown = [name for name, on in (('an instruction', bool((task.instruction or '').strip())),
                                   ("earlier trials (trial_memory='history')",
                                    task.trial_memory != 'none')) if on]
    if shown:
        raise ExecutionNotFeasibleError(
            f"Subject '{owner.identifier}' scores the parts of a Segments row only; it "
            f"cannot show {' or '.join(shown)}.", task_type=task.task_type)
    return 'likelihood', None


class _Eligibility(NamedTuple):
    """What each part can serve of a task, and what a refusal names."""
    can: Dict[str, bool]                # part kind -> whether it can serve the task's settings
    settings: list                      # the task settings that limit the parts, by name
    answer_format: str
    missing: dict                       # part kind -> (what the task leaves absent, what to add)
    unfitted: str                       # the sentence on absent fitting stimuli, or ''
    log_probabilities: bool             # the session requests the log probabilities
    readout_wired: bool
    per_row: bool                       # each row gives its own labels


def _eligibility(model, task, requested) -> _Eligibility:
    """The parts that can serve ``task``; refuses log probabilities that no part can give."""
    from brainscore_core.responses import Choice, Scale
    owner, response = model, task.response
    readout_wired = (owner._behavioral_readout_layer is not None
                     and bool(owner._extractors) and task.fitting_stimuli is not None)
    # A readout that only the task leaves unfitted: its refusal names the absent fitting stimuli.
    missing = ({'readout': ('the task has no fitting_stimuli, the stimuli that the readout is fitted on',
                            "add fitting_stimuli with a 'label' column to the task")}
               if owner._behavioral_readout_layer is not None and owner._extractors
               and task.fitting_stimuli is None else {})
    unfitted = ' Here {}; {}.'.format(*missing['readout']) if missing else ''
    log_probabilities = isinstance(response, Choice) and LOG_PROBABILITIES in requested
    if log_probabilities and owner._likelihood is None:
        # Log probabilities come only from a likelihood part: no readout, no guess.
        raise ExecutionNotFeasibleError(
            f"Subject '{owner.identifier}' cannot give {LOG_PROBABILITIES}: it comes only "
            'from a likelihood= part.', task_type=task.task_type)
    per_row = isinstance(response, Choice) and isinstance(response.labels, str)
    verbatim = isinstance(response, Choice) and response.verbatim
    if log_probabilities and not verbatim:
        # The record's tokenization is known only for plain-text scoring.
        raise ExecutionNotFeasibleError(
            f"Subject '{owner.identifier}' gives {LOG_PROBABILITIES} only for a verbatim "
            'Choice (Choice(..., verbatim=True)): its tokenization is then the plain text.',
            task_type=task.task_type)
    presented = task.present is not None
    # A stated answer method is the answer part alone: the reply does not stand in.
    answer_only = isinstance(response, Choice) and model._behavioral.owners.get('behavior:choice') in ANSWER_METHODS
    can = {
        'generation': not log_probabilities and (owner._reply is not None and not answer_only or (
            owner._answer is not None and isinstance(response, Choice) and not verbatim
            and not presented and not (answer_only and owner._memory == 'trial_history'))),
        'likelihood': owner._likelihood is not None and isinstance(response, Choice),
        'readout': (readout_wired and isinstance(response, (Choice, Scale))
                    and not log_probabilities and not per_row),
    }
    # The answer format: the log probabilities when the session requests them,
    # else the response's first format. Its owner answers; a task form the owner
    # cannot serve is refused (no other part stands in).
    settings = [name for name, on in (('verbatim', verbatim), ('present', presented),
                                      ('labels per row', per_row)) if on]
    answer_format = (LOG_PROBABILITIES if log_probabilities
                     else dict(_ANSWER_FORMATS)[type(response).__name__])
    return _Eligibility(can, settings, answer_format, missing, unfitted, log_probabilities, readout_wired,
                        per_row)


def _probability_owner(model, task, eligible: _Eligibility) -> str:
    """The owner of a Choice's implied probabilities; refuses a subject with none."""
    source = _owner_serving(model, 'behavior:probabilities', {
        'likelihood': model._likelihood is not None,
        'readout': eligible.readout_wired and not eligible.per_row}, task, eligible.settings, eligible.missing)
    if source is None:
        raise ExecutionNotFeasibleError(
            f"Subject '{model.identifier}' cannot give implied probabilities: "
            'it needs likelihood= or a readout (behavioral_readout_layer=, '
            'fitting_stimuli).' + eligible.unfitted, task_type=task.task_type)
    return source


def _answer_owner(model, task, eligible: _Eligibility) -> str:
    """The owner of the answer format; refuses a task that no part can answer, with what each path needs."""
    path = _owner_serving(model, eligible.answer_format, eligible.can, task, eligible.settings, eligible.missing)
    if path is None:
        settings, unfitted = eligible.settings, eligible.unfitted
        needs = {'generation': 'reply= (or answer= for a plain Choice with none of the settings '
                               'verbatim, present)',
                 'likelihood': 'likelihood= and a Choice',
                 'readout': 'behavioral_readout_layer=, an extractor and fitting_stimuli'}
        raise ExecutionNotFeasibleError(
            f"Subject '{model.identifier}' cannot give a {type(task.response).__name__} answer"
            + (f" with the task settings {', '.join(settings)}" if settings else '')
            + '. Paths tried: ' + '; '.join(f'{p} needs {need}' for p, need in needs.items()) + ('.' + unfitted
                                                                                         if unfitted else ''),
            task_type=task.task_type)
    return path
