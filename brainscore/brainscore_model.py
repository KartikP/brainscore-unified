"""Concrete Brain-Score subject implementation."""

import inspect
from types import MappingProxyType
from collections.abc import Mapping
from typing import Any, Callable, Dict, Iterable, Optional, Set, Tuple, Union

from ._model import dispatch, owners, parts
from ._model.behavioral import BehavioralReadout
from ._model.owners import statement_hint
from brainscore_core.compatibility import ExecutionNotFeasibleError
from brainscore_core.contract import Subject
from brainscore_core import io_catalog
from brainscore_core.io_catalog import MODALITY_TO_INPUT_CHANNEL, canonical_modality
from ._model.intervention import Interventions
from .model_helpers.intervention import INTERVENTION_CHANNELS
from .selection import UnitSelector, _promote_to_selector, _with_modality
from ._model.recording import RecordingRequest, region_extractor_keys, validate_readout_layer, validate_region_layers
from brainscore_core.extraction_cache import weight_fingerprint_scope


__all__ = ['BrainScoreModel']

# The extractor key that declares each input channel (``vision`` declares
# ``vision:image``, ``video`` declares ``vision:video``).
_KEY_FOR_CHANNEL = {channel: key for key, channel in MODALITY_TO_INPUT_CHANNEL.items()}


def _channels(channels) -> Set[str]:
    """``channels`` as a set; a modality name in place of its channel is refused."""
    channels = set(channels or ())
    for name in channels:
        channel = MODALITY_TO_INPUT_CHANNEL.get(name, name)
        if channel != name:
            raise ValueError(f"{name!r} is a modality name, not a channel; use {channel!r}.")
    return channels


def _part_to_add(channel: str) -> Optional[str]:
    """The part of a ``BrainScoreModel`` that gives the output ``channel``; None when the model has no such part."""
    readout = 'a readout (behavioral_readout_layer=) with fitting_stimuli in the task'
    if channel.startswith('neural:'):
        return f"an extractor and region_layer_map={{{channel.partition(':')[2]!r}: <layer>}}"
    return {'behavior': f'answer=, reply=, likelihood= or {readout}',
            'behavior:choice': f'answer=, reply=, likelihood= or {readout}',
            'behavior:probabilities': f'likelihood= or {readout}', 'behavior:rt': f'likelihood= or {readout}',
            'behavior:rating': f'reply= or {readout}', 'behavior:text': 'reply=',
            'behavior:log_probabilities': 'likelihood='}.get(channel)


def _check_output_inputs(output_inputs) -> None:
    """Refuse a region in ``output_inputs``: a region states its inputs in its layer selector."""
    regions = sorted(output for output in (output_inputs or {}) if output.startswith('neural:'))
    if regions:
        raise ValueError(f"output_inputs names {regions}: a region states its inputs in "
                         f"region_layer_map (LayerSelector modality), not in output_inputs.")


def _check_intervention(intervention) -> None:
    """Refuse ``intervention=`` unless it maps intervention channels to callable parts."""
    if intervention is not None and not (
            isinstance(intervention, Mapping) and set(intervention) <= set(INTERVENTION_CHANNELS)
            and all(map(callable, intervention.values()))):
        raise TypeError(f"intervention= takes a mapping of channel to part, each channel one of "
                        f"{list(INTERVENTION_CHANNELS)}, for example {{'lesion': part}}; got {intervention!r}.")


def _check_no_intervention_in_channels(in_channels) -> None:
    """Refuse an intervention channel in ``in_channels``: its part declares it."""
    stated = sorted(_channels(in_channels) & set(INTERVENTION_CHANNELS))
    if stated:
        raise ValueError(f"in_channels names {stated}: an intervention channel is declared by its "
                         f"part, intervention={{channel: part}}, not in in_channels.")


def _check_map_has_a_reader(model) -> None:
    """Refuse a region map that nothing reads: without an extractor no region is an output of the model."""
    if model._region_layer_map_dict and not (model._extractors or model._intervention or model._capabilities):
        raise ValueError(
            f"region_layer_map names {sorted(model._region_layer_map_dict)}, but the model has no extractor to record "
            f"them, so it would have no neural output. Give one, for example extractor={{'vision': PytorchWrapper(...)}} "
            f"(docs/class_map.md lists the wrappers), or leave region_layer_map out.")


def _check_required_declared(required: Set[str], declared: Set[str]) -> None:
    """Refuse a required input channel that the subject does not declare."""
    if not required <= declared:
        raise ValueError(
            f"required_channels {sorted(required)} are not all declared: the subject "
            f"declares {sorted(declared)}. A subject cannot require an input "
            f"it does not declare."
        )


def _check_policy_out_channels(channels) -> None:
    """Refuse a policy output channel that is not a registered output channel of a valid form."""
    for channel in sorted(channels):
        if not (io_catalog.has(channel) and io_catalog.get(channel).direction
                in (io_catalog.OUTPUT, io_catalog.BOTH)):
            raise ValueError(
                f"policy_out_channels names {channel!r}, which is not a registered output "
                f"channel. Register it with register_channel (from brainscore_core.io_catalog) "
                f"before the model is built, or answer on a registered output such as 'motor'.")
        problem = io_catalog.form_problem(channel)
        if problem:
            raise ValueError(f"policy_out_channels: {problem}")


class BrainScoreModel(Subject):
    """The one concrete subject, assembled from parts (extractors, region map,
    answer, reply, likelihood, policy, intervention, capabilities). Evaluated
    through ``participate``, which selects the one capability that runs the
    session; ``process`` is a convenience outside the contract. A legacy vision
    or language benchmark reaches it through
    :class:`~brainscore_core.legacy_facade.LegacyBenchmarkFacade`, which
    ``score()`` applies."""

    _MODALITY_PRIORITY: Tuple[str, ...] = ('vision', 'text', 'audio')

    def __init__(
        self,
        identifier: str,
        model: Any = None,
        region_layer_map: Optional[Dict[str, Union[str, "UnitSelector"]]] = None,
        *,
        extractor: Optional[Mapping] = None,
        behavioral_readout_layer: Optional[str] = None,
        answer: Optional[Callable] = None,
        reply: Optional[Callable] = None,
        likelihood: Optional[Callable] = None,
        policy: Optional[Callable] = None,
        policy_in_channels: Iterable[str] = ('observation',),
        policy_out_channels: Iterable[str] = ('motor',),
        intervention: Optional[Mapping[str, Callable]] = None,
        capabilities: Iterable[Any] = (),
        memory: Optional[str] = None,
        in_channels: Optional[Iterable[str]] = None,
        required_channels: Optional[Iterable[str]] = None,
        visual_degrees: int = 8,
        behavior_map: Optional[Mapping[str, Any]] = None,
        output_inputs: Optional[Mapping[str, Iterable[str]]] = None,
    ) -> None:
        """A model assembled from parts; each part you give lets it take part in more benchmarks.

        Only ``identifier`` is required. All arguments after ``region_layer_map`` are keywords.
        How to use each part: docs/guides/wrap_your_model.md; answers: docs/reference/answers.md.

        What the model is
        :param identifier: the model's unique name; for a registered model, its registry key.
        :param model: the network that interventions and recording during a task act on (for example the torch
            module); the same object the wrappers hold. ``None`` is fine for a model that only records.

        How it records
        :param extractor: ``{input type: wrapper}``, such as ``{'vision': PytorchWrapper(...)}``; each wrapper is
            called as ``extractor(stimuli, layers=[...])``. The keys declare the inputs (``'video'`` takes clips).
        :param region_layer_map: ``{region: layer}``, such as ``{'IT': 'layer4'}``; each region becomes the output
            ``neural:<region>``. Use ``LayerSelector(name=..., modality=...)`` when two input types share a layer name.
        :param behavioral_readout_layer: a layer on which the model fits a classifier to the task's fitting stimuli;
            it gives probabilities and ratings, and choices when ``behavior_map`` names them.

        How it answers
        :param answer: ``answer(*, stimulus_row, instruction, label_set) -> str``: the text the model generated for
            one choice trial; Brain-Score reads the choice from it.
        :param reply: ``reply(prompt) -> str``: the model's raw reply to one trial (choices, ratings, written text).
        :param likelihood: ``likelihood(prompt, candidates) -> {candidate: log probability}``: scores each option
            without generating (choices, probabilities, log probabilities).
        :param behavior_map: which part gives an answer format that two parts give or that a part only derives, such
            as ``{'behavior:choice': ('readout', 'argmax')}``; a wrong statement is refused with what to write.
        :param output_inputs: the inputs an answer needs, such as ``{'behavior:choice': {'vision:image'}}``; a
            benchmark that sends none of them is N/A.
        :param memory: ``'trial_history'`` if the model keeps earlier trials of an episode (default ``None``).

        How it acts
        :param policy: ``policy(row) -> {output channel: payload}`` for one step of a game or robot task; a row is
            ``{channel: payload}``. A policy that keeps state defines ``reset()``.
        :param policy_in_channels: the inputs the policy reads (default ``('observation',)``).
        :param policy_out_channels: the outputs it gives (default ``('motor',)``); each must be a registered channel.

        How it is changed
        :param intervention: ``{channel: part}`` for ``lesion``, ``stimulation`` or ``pharmacological``; a part is
            ``part(state_change) -> (PerturbationApplied, undo)``. It acts only on the layers of
            ``region_layer_map`` and the modules and parameters under them.

        Rare
        :param in_channels: inputs taken without a wrapper, for a model with no layers (``{'text'}``).
        :param required_channels: leave it out, unless one network cannot run without all of these inputs together.
        :param capabilities: ``Capability`` objects of your own; give each model its own ones.
        :param visual_degrees: the visual field (degrees) of Brain-Score 2.0 vision benchmarks; others ignore it.
        """
        if memory not in (None, 'trial_history'):
            raise ValueError("memory must be None or 'trial_history'")
        self._identifier_str = identifier
        self._model = model
        self._fused_extractors = []     # (input types, extractor) registered under a tuple
        self._extractors = dispatch.normalize_extractors(self, extractor)
        # The declared input keys, raw: a ``video`` key stays ``video`` and
        # declares ``vision:video``. A channel given in ``in_channels`` is
        # stored as the key that declares it. Read once: an iterator gives its channels to one read only.
        in_channels = _channels(in_channels)
        self._input_keys: Set[str] = set(self._extractors) | {
            _KEY_FOR_CHANNEL.get(channel, channel) for channel in in_channels}
        self._install_region_layer_map(region_layer_map or {})
        validate_readout_layer(self, behavioral_readout_layer)
        self._visual_degrees = visual_degrees
        _check_output_inputs(output_inputs)
        self._answer_inputs = {output: frozenset(_channels(inputs))
                               for output, inputs in (output_inputs or {}).items()}
        self._behavioral_readout_layer = behavioral_readout_layer
        self._answer, self._reply = answer, reply
        self._likelihood, self._segment_likelihood = _likelihood_layouts(likelihood)
        self._memory = memory
        self._policy = policy
        self._policy_in_channels = frozenset(policy_in_channels)
        self._policy_out_channels = frozenset(policy_out_channels)
        _check_intervention(intervention)
        self._intervention = dict(intervention or {}) or None
        _check_no_intervention_in_channels(in_channels)
        self._capabilities = tuple(capabilities)
        _check_map_has_a_reader(self)

        self._recording_request = RecordingRequest(self)
        self._behavioral = BehavioralReadout(self)
        self._behavioral.owners = owners.behavior_map(self, behavior_map)
        self._interventions = Interventions(self)
        self._shared_calls = None       # set by dispatch.one_call_per_extractor
        self._session_plan = None       # the running session's plan (_model/plan.py), set in participate

        required = _channels(required_channels)
        _check_required_declared(required, self._input_channels(self._input_keys))
        self._required_channels = frozenset(required)
        _check_policy_out_channels(self._policy_out_channels)

    @property
    def extractor(self) -> Mapping[str, Callable]:
        """Read-only modality -> extractor mapping, as normalized at construction.

        Named like the ``extractor`` constructor argument. For observation
        tools that hook the wired modules; dispatch does not read it.
        """
        return MappingProxyType(self._extractors)

    @property
    def model(self) -> Any:
        """The network given as ``model=`` (read-only), for tools that act on it.

        An ``AttributeError`` if none was given, so ``getattr(subject, 'model', None)`` is ``None``.
        """
        if self._model is None:
            raise AttributeError(
                f"model {self._identifier_str!r} has no network: its author gave no model= to "
                f"BrainScoreModel. Give model=<network> where the model is built; for one layer of a "
                f"Brain-Score 2.0 vision model, use load_model('legacy/<name>').legacy_model"
                f".activations_model.get_layer(layer).")
        return self._model

    def _declared_capabilities(self):
        from .capabilities.built_in import built_in_capabilities
        return [*self._capabilities, *built_in_capabilities(self)]

    @property
    def in_channels(self):
        # ``control``: the begin and respond signals clear episode state and group a closed-loop step.
        # A visual input names its form: a ``vision`` key takes stills (``vision:image``), a
        # ``video`` key takes clips (``vision:video``). The raw keys give the forms.
        return self._input_channels(self._input_keys) | {'control'} | set().union(
            *(c.declared_input_channels(self) for c in self._declared_capabilities()))

    @property
    def required_channels(self):
        return set(self._required_channels)

    @staticmethod
    def _input_channels(modalities):
        return {MODALITY_TO_INPUT_CHANNEL.get(m, m) for m in modalities}

    @property
    def traits(self):
        # From the wiring (rule 5.10): the memory, and the choice traits of the owner of the choice.
        memory = {'memory:trial_history'} if self._memory == 'trial_history' else set()
        return memory | owners.choice_traits(self)

    @property
    def out_channels(self):
        # Every output comes from a registered part; nothing is found by name.
        return set().union(
            *(c.declared_output_channels(self) for c in self._declared_capabilities()))

    @property
    def output_inputs(self):
        """The inputs each ``neural:<region>`` can be answered from.

        A region lists the input channel of every extractor the run can select
        for it: every extractor of its input family that has the region's layers
        (``region_extractor_keys``, the resolver the run uses too, except on the
        fused path of ``dispatch.fused_for``):
        a region of ``'vision'`` or ``'video'`` input, in a model with an image
        and a video extractor that both have its layers, is answered from stills
        (``vision:image``) and from clips (``vision:video``). In a model with one
        extractor, a region without a modality lists that extractor's channels.
        A region whose ``modality`` is a tuple also lists the inputs after the
        first: the registration states that they reach its layer in an answering
        pass (rule 2.5), and a passive session from them is refused at its start.
        An answer output is listed when the registration states the inputs its
        answer part needs (the ``output_inputs`` argument); another behavior or a
        policy output can be answered from any input the model takes, perturbation
        from the intervention inputs it takes (core pre-flight, rule 4).
        """
        listed = {}
        for region, selector in self._region_layer_selectors.items():
            channels = (self._input_channels(region_extractor_keys(self, selector))
                        | self._input_channels(self._region_inputs.get(region, ())))
            if channels:
                listed[f'neural:{region}'] = frozenset(channels)
        return {**listed, **self._answer_inputs}

    def _check_session_support(self, channels):
        """The one capability that runs a session requesting ``channels``.

        ``participate`` runs it when a session starts. Raises before any input
        is consumed: ``ExecutionNotFeasibleError`` when no capability claims the
        combination, naming the outputs the subject does not produce (an error
        of the run: the declarations did not express the limit); ``ValueError``
        when two added capabilities, or two built-in ones, claim it.
        """
        channels = frozenset(channels)
        if not channels:
            raise ValueError('A session must request at least one output channel.')
        claims = [c for c in self._declared_capabilities()
                  if c.supports_session(self, channels)]
        if not claims:
            missing = sorted(channels - set(self.out_channels))
            hint = (' It has no intervention part, or no region layer for one to target: an '
                    "intervention needs BrainScoreModel(intervention={'lesion': part}), a "
                    'part(state_change) -> (PerturbationApplied, undo_function), and a '
                    'region_layer_map, whose layers are the targets.'
                    if 'perturbation' in missing else '') + statement_hint(self, missing)
            # The part to add for each missing output that no wired part derives (a derived one has its statement).
            steps = [f'{channel!r} needs {_part_to_add(channel)}' for channel in missing
                     if _part_to_add(channel) and not statement_hint(self, [channel])]
            raise ExecutionNotFeasibleError(
                f"Subject {self.identifier!r} cannot answer {sorted(channels)} in one session: "
                + (f"it does not produce {missing}" if missing
                   else 'no one part of it answers these outputs together')
                + f"; out_channels: {sorted(self.out_channels)}.{hint}"
                + (f" Next step: add the part to the BrainScoreModel: {'; '.join(steps)}." if steps else '')
                + ' The session was refused and there is no result. When the pair passed the declared'
                ' compatibility check, this limit is not expressed in the declarations of the subject'
                ' or the benchmark.',
                channels=missing or channels)
        # An added capability that claims the session runs it, before a built-in one.
        winners = [c for c in claims if c in self._capabilities] or claims
        if len(winners) > 1:
            raise ValueError(
                f'Ambiguous capabilities: {[c.identifier for c in winners]} both claim '
                f'{sorted(channels)}. Narrow the claims of one capability (supports_session).')
        return winners[0]

    @property
    def identifier(self) -> str:
        return self._identifier_str

    def _install_region_layer_map(self, region_layer_map) -> None:
        """Validate and install one lossless region configuration atomically."""
        given = {region: _promote_to_selector(value)
                 for region, value in dict(region_layer_map).items()}
        # A tuple modality names the recording extractor first and then the other inputs
        # that reach the layer in an answering pass. Every routing reader sees the first
        # entry only; output_inputs lists them all (_region_inputs).
        selectors, region_inputs = {}, {}
        families = {canonical_modality(key) for key in self._input_keys}
        for region, selector in given.items():
            modality = getattr(selector, 'modality', None)
            stated = modality if isinstance(modality, tuple) else (modality,) if modality is not None else ()
            if isinstance(modality, tuple) and (not modality or not all(isinstance(m, str) for m in modality)
                                                or len({canonical_modality(m) for m in modality}) != len(modality)):
                raise ValueError(f"Region {region!r}: a tuple modality names distinct input families, "
                                 f"the recording extractor first; got {modality!r}")
            for name in stated:
                if canonical_modality(name) not in families:
                    raise ValueError(f"Region {region!r} references modalities with no extractor: {name!r}")
            if isinstance(modality, tuple):
                region_inputs[region] = modality[1:]
                selector = _with_modality(selector, modality[0])
            selectors[region] = selector
        validate_region_layers(self, selectors)
        routing = {r: sel.modality for r, sel in selectors.items() if sel.modality is not None}
        if len({id(extractor) for extractor in self._extractors.values()}) > 1:
            # With several extractors, a region that names none is recorded from
            # the input family whose extractors have its layers. A layer name
            # found in two families, or in an extractor that cannot list its
            # layers, does not say which: such a region names its extractor.
            unclear = []
            for region, selector in selectors.items():
                if selector.modality is not None:
                    continue
                keys = region_extractor_keys(self, selector)
                families = {canonical_modality(key) for key in keys}
                if len(families) == 1:
                    routing[region] = keys[0] if len(keys) == 1 else families.pop()
                else:
                    unclear.append(region)
            if unclear:
                raise ValueError(
                    f"Subject {self._identifier_str!r}: the layers of regions {sorted(unclear)} "
                    f"are found in extractors of more than one input family (an extractor that "
                    f"cannot list its layers counts as having every layer), so each of these "
                    f"regions names its extractor. "
                    f"Use LayerSelector(name=..., modality=...).")
        self._region_selectors_given = given
        self._region_inputs = region_inputs
        self._region_layer_selectors = selectors
        self._region_layer_map_dict = {r: sel.layer_path for r, sel in selectors.items()}
        self._region_modality_map = routing

    @property
    def region_layer_map(self) -> Mapping[str, Union[str, UnitSelector]]:
        """Read-only, lossless recording configuration.

        Simple entries remain layer strings. Composite units and modality routing
        remain selectors, so a model built with this mapping has the same regions.
        The mapping is a declaration: it is fixed at construction.
        """
        return MappingProxyType({
            # A selector that its own layer path promotes to is shown as that path.
            region: (selector.layer_path
                     if _promote_to_selector(selector.layer_path) == selector else selector)
            for region, selector in self._region_selectors_given.items()})

    def process(self, row: Mapping[str, Any]) -> Mapping[str, Any]:
        """Answer one step of a loop that a simulator owns: ``row`` maps each input channel
        to its payload, and the policy's outputs come back as a mapping of output channel to payload.

        The model may record its regions during that step, with the tools of an experiment.
        """
        if not isinstance(row, Mapping):
            raise TypeError(
                f"Subject '{self.identifier}' process() takes one row, a mapping of channel -> "
                f"payload; got {type(row).__name__}. Present stimuli with neural_response or "
                f"behavioral_response, and send a StateChange with apply_state_change.")
        return dispatch.act(self, row)

    def participate(self, session) -> None:
        """Run a session through the one capability that claims it.

        The capability sees only the streams this model declares in
        ``in_channels``: the ``Subject`` base narrows the session before this
        body runs, and refuses a second session while one runs (rule 5.5).

        ``BRAINSCORE_REGIONS_PER_PASS`` is read and checked here, once, for every
        kind of session (see ``brainscore._model.channels``), before the plan that
        needs it and before any input is read: the setting belongs to this model,
        so the base, which runs first, does not read it. The session's plan
        (``_model/plan.py``) is built once, before any setup or compute, and the
        capabilities read it; a combination that cannot run is refused there.
        The base keeps what the session notes until this body returns, so the
        plan and the parts reach the score only from a session that succeeded.
        """
        from brainscore_core.score_metadata import note_session
        from ._model.channels import regions_per_pass
        from .model_helpers import provenance
        from ._model.plan import plan_session
        passes = regions_per_pass()
        self._session_plan = plan_session(self, session, passes)
        try:
            # Every part notes its calls in the session's log, from set-up (a readout fit) on.
            with parts.session_log() as log:
                # A task the session configures ends with the session (rule 4.5).
                # Weights are hashed once per session for the activation cache key;
                # inside score() the run's scope is reused.
                with self._behavioral.session_scope(), weight_fingerprint_scope():
                    self._session_plan.capability.participate(self, session)
                    # Once per session: the plan and the parts that ran, with their facts
                    # (no response is changed). This model owns the plan, so it names it.
                    note_session(session, passes, provenance=provenance.session_entry(self, session, log))
        finally:
            self._session_plan = None

    def _detect_modalities(self, stimuli) -> Set[str]:
        """Declared input modalities whose columns appear in ``stimuli``."""
        return dispatch.detect_modalities(self, stimuli)

    def reset(self) -> None:
        # Inside intact() the reset refuses before any part changes.
        self._interventions._refuse_while_intact('reset')
        failures = []
        for component in (self._recording_request, self._behavioral, self._interventions):
            try:
                component.reset()
            except Exception as error:
                failures.append(error)
        for capability in self._capabilities:
            try:
                capability.reset(self)
            except Exception as error:
                failures.append(error)
        failures.extend(self._reset_parts())
        if failures:
            raise RuntimeError('A model part failed to reset; the model is not clean: '
                               + ' | '.join(str(error) for error in failures)) from failures[0]

    def _reset_parts(self) -> list:
        """Clear the episode state of every part once; return the failures.

        A part (policy, answer, reply, likelihood, extractor) that keeps episode
        state declares it with a ``reset()`` method. ``reset()`` is called on a
        part that has one and on the owner of a part that is a bound method
        (``policy=agent.act`` resets ``agent``), once per object: two parts of
        one owner reset it one time.
        """
        parts = [self._policy, self._answer, self._reply, self._likelihood, self._segment_likelihood,
                 *self._extractors.values()]
        seen, failures = set(), []
        for part in parts:
            try:
                self._reset_part(part, seen)
            except Exception as error:
                failures.append(error)
        return failures

    def _begin_episode(self) -> None:
        """What a ``begin`` does: history ``h`` becomes empty; weights, interventions
        and the task setup stay. Clears the kept trials and the episode state of the
        parts (policy, extractors, reply and likelihood functions). The one method
        every session kind calls when an episode begins."""
        self._behavioral.history = []
        failures = self._reset_parts()
        if failures:
            raise RuntimeError('A model part failed to clear its episode state.') from failures[0]

    def _reset_part(self, part, seen: Set[int]) -> None:
        """Call ``reset()`` of one part (a callable or an extractor), or of the owner of
        a bound method, once, if it has one."""
        part = part.__self__ if inspect.ismethod(part) else part
        if part is None or part is self or id(part) in seen:
            return
        seen.add(id(part))
        reset = getattr(part, 'reset', None)
        if callable(reset):
            reset()

    def visual_degrees(self) -> int:
        """The visual field this subject declares (``visual_degrees=``).

        Read at the scoring boundary (``declared_visual_degrees``) and given to
        the legacy benchmark facade, which places vision stimuli by it.
        """
        return self._visual_degrees


def _likelihood_layouts(likelihood):
    """``(continuation part, segment part)`` of a ``likelihood=`` argument: a callable is the
    continuation layout; a mapping names its layouts (``'continuation'``, required, and
    ``'segment'``)."""
    if not isinstance(likelihood, Mapping):
        return likelihood, None
    unknown = set(likelihood) - {'continuation', 'segment'}
    if unknown or 'continuation' not in likelihood:
        raise ValueError(f"likelihood= maps the layouts 'continuation' (required) and 'segment' "
                         f"to their parts; got {sorted(likelihood)}")
    for layout, part in likelihood.items():
        if not callable(part):
            raise ValueError(f"likelihood['{layout}'] is a callable part, not {type(part).__name__}")
    return likelihood['continuation'], likelihood.get('segment')
