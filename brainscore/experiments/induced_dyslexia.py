"""Induced dyslexia (Honarmand et al. 2026, ICLR): an experiment, not a benchmark.

The subject reads the ROAR lexical decision words three times: intact, with its
word-form units switched off, and with as many random units switched off (the
control that rules out "the model just got damaged"). The model is compared with
itself and a threshold; there is no causal reference measured in a brain, so this
is an experiment and has no score.

    from brainscore.experiments.induced_dyslexia import induced_dyslexia

    result = induced_dyslexia(subject, 'vision:image').run()
    trials = result.trials()
    accuracy = (trials['choice'] == trials['image_label']).groupby(trials['condition']).mean()
    dyslexic = accuracy['lesion'] < 0.65 and accuracy['lesion'] < accuracy['random_control']

The word-form units are found by a localizer: the real-vs-pseudo Cohen's d of the
subject's ``neural:<region>`` recording on the training words, the top ``n_units``
of each layer the recording reports. Honarmand et al. localize with word-vs-non-word
images; the ROAR words have only the real/pseudo contrast. A lesion zeros the units
through the subject's own intervention part (``Intervene``), and each lesion is undone
at the end of its condition.
"""
from types import SimpleNamespace

from brainscore_core.compatibility import check_channel_compatibility
from brainscore_core.events import Perturbation, StateChange

from brainscore.selection import FunctionalSelection, RandomSelection

from .runner import Experiment
from .task import Intervene, RecordBehavior, TaskProtocol

__all__ = ['READING_TESTS', 'induced_dyslexia']

READING_TESTS = {'vision:image': 'Yeatman2021-lexical_decision_answer-image',
                 'text': 'Yeatman2021-lexical_decision_answer-text'}


def induced_dyslexia(subject, channel: str = 'vision:image', *, region: str = 'VWFA', n_units: int = 500,
                     seed: int = 0, output_dir=None) -> Experiment:
    """The experiment for ``subject``: conditions ``intact``, ``lesion``, ``random_control``.

    ``channel`` is the form of the words (``'vision:image'`` or ``'text'``); ``region`` is the
    subject's region whose units are localized; ``seed`` draws the random control. A subject that
    does not take the words or ``lesion``, or does not give ``behavior:choice``,
    ``neural:<region>`` and ``perturbation``, or answers only ImageNet labels, is refused with
    ``CompatibilityError`` before the localizer records anything; so is a subject that requires an
    input the readings do not send. An ``output_dir`` that exists raises ``FileExistsError`` then too.
    """
    import brainscore
    if channel not in READING_TESTS:
        raise ValueError(f'channel must be one of {sorted(READING_TESTS)}; got {channel!r}')
    check_channel_compatibility(subject, SimpleNamespace(
        identifier='induced_dyslexia', trial_memory='none',
        required_input_channels={channel, 'instruction', 'lesion'}, essential_input_channels={channel},
        requested_output_channels={'behavior:choice', f'neural:{region}', 'perturbation'},
        required_traits={'choice:any_labels'}))
    reading = brainscore.load_benchmark(READING_TESTS[channel])
    protocol = TaskProtocol(reading.stimulus_set, reading.task, identifier='induced_dyslexia',
                            conditions=('intact', 'lesion', 'random_control'),
                            required_traits={'choice:any_labels'})
    # Every check of the run (the reading sessions, the output folder) passes before the localizer
    # records anything, and the localizer measures the reset subject that each reading starts from.
    Experiment(subject=subject, protocol=protocol, tools=[RecordBehavior()], output_dir=output_dir).validate()
    subject.reset()
    lesions = FunctionalSelection(region, reading._train_stimuli, contrast=(['real'], ['pseudo']),
                                  contrast_column='image_label', n_units=n_units).resolve_layers(subject)
    controls = [RandomSelection(layer=s.layer, n_units=len(s.indices), axis=s.axis,
                                expected_shape=s.expected_shape, n_total=int(s.metadata['n_recorded']),
                                seed=seed, population=s.metadata.get('unit_population')).resolve(subject)
                for s in lesions]
    tools = [Intervene(StateChange(kind='ablation', target=selection, perturbation=Perturbation(kind='zero')),
                       conditions=[condition], name=f'{condition}:{selection.layer}')
             for condition, selections in (('lesion', lesions), ('random_control', controls))
             for selection in selections]
    return Experiment(subject=subject, protocol=protocol, tools=[RecordBehavior(), *tools], output_dir=output_dir)
