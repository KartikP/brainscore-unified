"""
ROAR (Rapid Online Assessment of Reading) — Yeatman 2021 lexical decision.

Protocol replicates Honarmand et al. (2026 ICLR) "Inducing Dyslexia in Vision
Language Models" (https://arxiv.org/abs/2509.24597). Section 3:

    "We present 200 real words and 200 pseudo words drawn from the full
    ROAR-Word corpus as the train set for finding the minimal VWFA mask,
    with the remaining 50 real words and 50 pseudo words serving as the
    test set for lexical evaluation. [...] we evaluate performance solely
    based on the accuracy of lexical decisions. [...] We define 65% ROAR
    performance as the threshold at which subjects are considered as
    dyslexic. This number is one standard deviation below the mean
    ROAR-score of the human population."

Our implementation:
1. Deterministic 400/100 train/test split (200 real + 200 pseudo train,
   50 real + 50 pseudo test) seeded on stimulus_id.
2. The label of each of the 100 test words, in one of two variants (ADR-0088):
   - ``_answer``: the subject states the label. The benchmark asks for the choice
     (``behavior:choice``) of a ``Choice(['real', 'pseudo'])`` task with an instruction
     and no fitting stimuli, in one session over the test words. It lists the trait
     ``choice:any_labels``: the labels are the benchmark's own choice (rule 5.10).
   - ``_readout``: the label is decoded from the subject's activity. The benchmark asks
     for the region it names (``neural:IT`` for word images, ``neural:language_system``
     for word strings), fits ``ProbabilitiesClassifier`` on the 400 training words and
     predicts the 100 test words, the same way for every subject. The score states its
     region (``attrs['region']``).
3. Return model accuracy. Score is ceiling-normalized by human mean
   accuracy on the same 100 test stimuli.
4. `attrs['dyslexic']` flag: True if raw accuracy < 0.65 (paper's threshold).

Data are resolved through the unified data plugin:
`brainscore.load_stimulus_set('Yeatman2021')` and
`brainscore.load_dataset('Yeatman2021')`.

Human assembly schema (verified April 2026):
- `data`: subject response (1 = "real", 0 = "pseudo")
- `correct`: ground-truth label (1 = real word, 0 = pseudo-word) — the
  name is misleading; this is the stimulus label, NOT per-trial accuracy.
  Accuracy is computed as (data == correct).
"""

from typing import List, Optional, Sequence, Tuple

import numpy as np

from brainscore import load_dataset, load_stimulus_set
from brainscore_core.benchmarks import BenchmarkBase
from brainscore_core.compatibility import ExecutionNotFeasibleError
from brainscore_core.metrics import Score
from brainscore_core.contract import TaskContext
from brainscore_core.execution_plan import ExecutionPlan
from brainscore_core.responses import Choice
from brainscore_core.response_formats import argmax
from brainscore_core.streaming_helpers import neural_response, stimulus_session
from brainscore.benchmarks import benchmark_score
from brainscore.presentation import response_stimulus_ids
from brainscore_core.supported_data_standards.brainio.stimuli import StimulusSet


BIBTEX = """@article{yeatman2021rapid,
  title={Rapid online assessment of reading ability},
  author={Yeatman, Jason D and Tang, Kenny An and Donnelly, Patrick M and
          Yablonski, Maya and Ramamurthy, Mahalakshmi and Karipidis, Iliana I and
          Caffarra, Sendy and Takada, Megumi E and Kanopka, Klint and
          Ben-Shachar, Michal and Domingue, Benjamin W},
  journal={Scientific Reports},
  volume={11},
  number={1},
  pages={6396},
  year={2021},
  doi={10.1038/s41598-021-85907-x}
}

@inproceedings{honarmand2026inducing,
  title={Inducing Dyslexia in Vision Language Models},
  author={Honarmand, Melika and Sharma, Ayati and AlKhamissi, Badr and
          Mehrer, Johannes and Schrimpf, Martin},
  booktitle={International Conference on Learning Representations},
  year={2026},
  url={https://arxiv.org/abs/2509.24597}
}"""


# Paper protocol: 200/50 real, 200/50 pseudo
TRAIN_PER_CLASS = 200
TEST_PER_CLASS = 50
DYSLEXIA_THRESHOLD = 0.65  # 1 SD below human mean (Honarmand et al. 2026)
# What the accuracy does with a trial that has no usable reading (Contract Rule 6.2).
ANSWER_POLICY = 'invalid: wrong, counted; missing: wrong, counted'
SPLIT_SEED = 0


def _split_train_test(stimulus_set: StimulusSet,
                      train_per_class: int = TRAIN_PER_CLASS,
                      test_per_class: int = TEST_PER_CLASS,
                      seed: int = SPLIT_SEED) -> Tuple[StimulusSet, StimulusSet]:
    """Deterministic stratified split.

    Returns (train_stimuli, test_stimuli). The split is seeded on
    stimulus_id ordering for reproducibility.
    """
    rng = np.random.default_rng(seed)
    train_ids: List[str] = []
    test_ids: List[str] = []

    for label in ('real', 'pseudo'):
        mask = stimulus_set['image_label'] == label
        ids = sorted(stimulus_set.loc[mask, 'stimulus_id'].tolist())
        if len(ids) < train_per_class + test_per_class:
            raise ValueError(
                f"Not enough {label} stimuli: need "
                f"{train_per_class + test_per_class}, got {len(ids)}.")
        shuffled = rng.permutation(ids)
        train_ids.extend(shuffled[:train_per_class].tolist())
        test_ids.extend(shuffled[train_per_class:train_per_class + test_per_class].tolist())

    train = _slice_stimulus_set(stimulus_set, train_ids, suffix='train')
    test = _slice_stimulus_set(stimulus_set, test_ids, suffix='test')
    return train, test


def _slice_stimulus_set(stimulus_set: StimulusSet, ids: List[str],
                        suffix: str) -> StimulusSet:
    subset_df = stimulus_set[stimulus_set['stimulus_id'].isin(ids)].reset_index(drop=True)
    new_set = StimulusSet(subset_df)
    new_set.identifier = f'{stimulus_set.identifier}-{suffix}'
    new_set.stimulus_paths = {
        sid: stimulus_set.stimulus_paths[sid] for sid in subset_df['stimulus_id']
    }
    return new_set


def _human_accuracy_on_stimuli(ds, stimulus_ids: List[str]) -> float:
    """Mean human accuracy across subjects and the given stimuli."""
    accuracy = (ds['data'].values == ds['correct'].values).astype(float)
    stim_ids = ds['stimulus_id'].values
    mask = np.isin(stim_ids, stimulus_ids)
    if mask.sum() == 0:
        raise ValueError("No human trials matched the given stimulus_ids")
    return float(accuracy[mask].mean())


# Columns to retain per channel. Anything not in the retained set is dropped from
# the projected stimulus set, so the subject sees one input format and no stimulus
# row carries a column the benchmark isn't presenting.
_CHANNEL_COLUMNS = {
    'vision:image': {'image_file_name'},
    'text': {'sentence'},
}


def _project_to_channel(stimulus_set: StimulusSet, channel: str) -> StimulusSet:
    """Return a view of the stimulus set restricted to one input channel.

    Drops the columns belonging to the other channel so that the session sends
    one input format. Preserves all metadata columns (label, word, etc.) and
    the stimulus_paths mapping.
    """
    drop = set()
    for other, cols in _CHANNEL_COLUMNS.items():
        if other != channel:
            drop |= cols
    keep_cols = [c for c in stimulus_set.columns if c not in drop]
    df = stimulus_set[keep_cols].copy()

    projected = StimulusSet(df)
    projected.identifier = f"{stimulus_set.identifier}-{channel.split(':')[-1]}"   # -image, -text
    if channel == 'vision:image':
        # Images resolve stimulus paths via stimulus_paths.
        projected.stimulus_paths = dict(stimulus_set.stimulus_paths)
    return projected


class Yeatman2021LexicalDecision(BenchmarkBase):
    """ROAR lexical decision — paper-replication (Honarmand et al. 2026).

    Test on 100 stimuli (50 real + 50 pseudo). With no ``region`` (the ``_answer``
    variant) the subject states the label of each word; there are no fitting stimuli.
    With a ``region`` (the ``_readout`` variant) the benchmark records that region on the
    400 training words and on the 100 test words and fits the readout itself.
    Metric: model accuracy on test set, ceiling-normalized by human
    mean accuracy on the same test stimuli.

    Each leaderboard benchmark declares exactly one input format, so each variant is
    registered for word images and for word strings. All share the same train/test
    split, ceiling, and metric.

    Toolbox use: construct directly with `channels=('vision:image',)` or
    `channels=('text',)`, and `region=` for the readout. ``identifier`` is
    required; a registry line passes its key.

    Limit: the ``_readout`` variant refuses a region recording that keeps a time axis of two or
    more bins (``time_bin``), after the recording: its readout fits one feature vector per word,
    and no reduction over time is chosen. One bin holds the same values and is removed.
    """

    # Pre-flight reads the inputs from stimulus_set and task: the word, and the question of the
    # _answer variant.

    def __init__(self, channels: Sequence[str] = ('vision:image',), region: Optional[str] = None, *,
                 identifier: str):
        channels = tuple(channels)
        if len(channels) != 1 or channels[0] not in _CHANNEL_COLUMNS:
            raise ValueError(
                f"channels must be one of {[(c,) for c in _CHANNEL_COLUMNS]}; "
                f"got {channels!r}")
        channel = channels[0]
        self.region = region
        if region is None:
            # The labels 'real' and 'pseudo' are the benchmark's own choice (rule 5.10): a subject
            # that answers only ImageNet labels (an ImageNet classifier) is N/A from the declarations.
            self.requested_output_channels = frozenset({'behavior:choice'})
            self.required_traits = frozenset({'choice:any_labels'})
        else:
            self.requested_output_channels = frozenset({f'neural:{region}'})

        full_stimulus_set = load_stimulus_set('Yeatman2021')
        # Split first on the full set so the train/test partition is the
        # same across the variants. Then project each side to the
        # chosen channel.
        train_full, test_full = _split_train_test(full_stimulus_set)
        self._train_stimuli = _project_to_channel(train_full, channel)
        self.stimulus_set = _project_to_channel(test_full, channel)
        self._human_ds = load_dataset('Yeatman2021')

        test_ids = list(self.stimulus_set['stimulus_id'].values)
        self._human_accuracy = _human_accuracy_on_stimuli(self._human_ds, test_ids)

        super().__init__(
            identifier=identifier,
            version=1,
            parent='behavior',
            ceiling=Score(self._human_accuracy),
            bibtex=BIBTEX,
        )

    @property
    def task(self) -> Optional[TaskContext]:
        """The question and its two answers, with no fitting stimuli; none for the readout
        variant, which records the region with no task."""
        if self.region is not None:
            return None
        return TaskContext(
            instruction='Is this a real word or a pseudo word?',
            response=Choice(['real', 'pseudo']),
        )

    @property
    def execution_plan(self) -> Optional[ExecutionPlan]:
        """The ``_readout`` variant holds the recordings of the training and test words and fits its
        readout on the training words; the ``_answer`` variant fits nothing and states no plan."""
        if self.region is None:
            return None
        return ExecutionPlan(
            n_extraction_presentations=len(self._train_stimuli) + len(self.stimulus_set),
            metric_observations=len(self._train_stimuli), metric_category='behavioral',
            runs_ceiling_metric=False, n_targets=len(set(self._train_stimuli['image_label'])))

    def __call__(self, subject) -> Score:
        if self.region is not None:
            return self._readout_score(subject)
        # The subject's parts decide how it answers: an answer part or a reply.
        # The 100-item test set is what gets answered.
        session = stimulus_session(self.stimulus_set, sorted(self.requested_output_channels), self.task)
        subject.participate(session)
        predictions = session.collect()
        choice_values = list(predictions['choice'].values)

        # The chosen label of a valid trial is the column holding the 1. An invalid or
        # a missing trial (its state, set by core) counts as wrong: it is no reading.
        prob_matrix = predictions.values  # (n_test, n_choices): one-hot rows
        valid = predictions['response_state'].values == 'valid'
        pred_idx = np.nan_to_num(prob_matrix, nan=-1).argmax(axis=1)
        predicted_labels = [choice_values[i] if ok else None
                            for i, ok in zip(pred_idx, valid)]

        stim_ids = list(predictions['stimulus_id'].values)
        return self._score(predicted_labels, stim_ids, answers=predictions, answer_policy=ANSWER_POLICY)

    def _readout_score(self, subject) -> Score:
        """The accuracy of a readout that the benchmark fits on the subject's layer for ``self.region``.

        The training words and the test words are recorded in two calls, as a model readout
        records them (rule 4.5: equal values in the same batch composition). The readout keeps
        the label order of its fit; core's ``argmax`` gives an exact tie to the first label and
        no choice to a row that is not a valid probability row.
        """
        from brainscore.metrics.readout import ProbabilitiesClassifier
        channel, = self.requested_output_channels
        fitting, fitting_ids = _one_vector_per_word(neural_response(subject, self._train_stimuli, [channel]),
                                                    channel, self._train_stimuli)
        test, test_ids = _one_vector_per_word(neural_response(subject, self.stimulus_set, [channel]), channel,
                                              self.stimulus_set)
        label_of = dict(zip(self._train_stimuli['stimulus_id'], self._train_stimuli['image_label']))
        classifier = ProbabilitiesClassifier().fit(fitting, [label_of[sid] for sid in fitting_ids])
        probabilities = classifier.predict_proba(test)
        labels = list(probabilities['choice'].values)
        # Core's argmax, as the _answer path reads it: an invalid row is no choice (counted wrong).
        indices, valid = argmax(probabilities.values)
        predicted = [labels[index] if ok else None for index, ok in zip(indices, valid)]
        return self._score(predicted, test_ids, region=self.region)

    def _score(self, predicted_labels, stim_ids, **attrs) -> Score:
        truth_map = dict(zip(
            self.stimulus_set['stimulus_id'].values,
            self.stimulus_set['image_label'].values,
        ))
        truth = [truth_map[sid] for sid in stim_ids]

        correct = [p == t for p, t in zip(predicted_labels, truth)]
        raw_accuracy = float(np.mean(correct))

        score = benchmark_score(self, raw=raw_accuracy, metric='accuracy', **attrs)
        score.attrs['dyslexia_threshold'] = DYSLEXIA_THRESHOLD
        score.attrs['dyslexic'] = bool(raw_accuracy < DYSLEXIA_THRESHOLD)
        # Breakdown by stimulus class
        truth_arr = np.array(truth)
        correct_arr = np.array(correct)
        for label in ('real', 'pseudo'):
            mask = truth_arr == label
            if mask.any():
                score.attrs[f'accuracy_{label}'] = float(correct_arr[mask].mean())
        return score


def _one_vector_per_word(assembly, channel: str, stimuli):
    """The (presentation, neuroid) features of a region recording and the stimulus id of each row. Each
    word of ``stimuli`` must be answered exactly once, in any order. One time bin (as legacy/CORnet-S gives
    on a static image) is removed; a time axis of two or more bins is refused."""
    ids = list(response_stimulus_ids(assembly, stimuli['stimulus_id']))
    if assembly.sizes.get('time_bin') == 1:
        assembly = assembly.squeeze('time_bin', drop=True)
    if 'time_bin' in assembly.dims:
        raise ExecutionNotFeasibleError(
            f"{channel}: the recording keeps a time axis (time_bin), and the readout of this benchmark "
            "fits one feature vector per word; it does not reduce over time. Map the region to a layer "
            "whose recording has no time axis.")
    return assembly.transpose('presentation', 'neuroid'), ids
