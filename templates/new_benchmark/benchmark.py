"""TODO: one-line description — what measurements, which model capability, which metric.

A benchmark drives the subject and returns a Score: the metric value read against a
measured ceiling, or the raw value when the ceiling is not estimated. It runs the subject
through typed helpers such as `neural_response`, which hand it a session via
`subject.participate(session)`. Any Subject can be scored, including one that implements
only `participate` (no `start_recording` / `process`).

**This file runs as-is, against a real model.** `standin_data.py` builds a small synthetic
target *with real image files on disk*, so `templates/new_model/` can be scored against it
out of the box: see README.md.

Copy the folder, run `pytest`, watch it pass, then swap in your real data and metric a
piece at a time.
"""
import numpy as np

from brainscore_core.assembly_builder import replace_presentation_coord
from brainscore_core.benchmarks import BenchmarkBase
from brainscore_core.metrics import Score
from brainscore_core.streaming_helpers import neural_response
from brainscore import load_metric
from brainscore.benchmarks import across_trial_variance, benchmark_score, restated

from .standin_data import BIBTEX, load_assembly   # TODO: your data package


class YourBenchmark(BenchmarkBase):
    # What the benchmark shows and what it asks for, checked before any compute.
    # Inputs: pre-flight reads them from `self.stimulus_set` (set in __init__): each
    # stimulus column feeds one channel ('image_path' feeds 'vision:image', 'sentence'
    # feeds 'text'). A benchmark with a task keeps it as `self.task`; its instruction is
    # one more input.
    # Outputs: the exact channel you request, e.g. 'neural:<region>' or 'behavior:choice'.
    requested_output_channels = frozenset({'neural:IT'})   # TODO: your region

    def __init__(self):
        # The measurements, one row for each trial: a stimulus shown 4 times has 4 rows,
        # told apart by the `repetition` coord.
        trials = load_assembly()
        # The ceiling: how much of the target is not noise, from the variance across the
        # repetitions. `across_trial_variance` takes stimuli x trials x units, the trials
        # whose mean is the target below, and gives one reliability for each unit; the
        # median over the units goes with a metric that takes the median too.
        # `trials_are`: 'repetition', or 'participant' when each trial is another person.
        # With one trial for each stimulus there is no such estimate. Then give
        #   ceiling=not_estimated('what the raw value is read against')
        # (from brainscore.benchmarks), and in __call__ no `value`: the score is the raw
        # value (normalized=False), which is not comparable to a ceiled score.
        rows, shown = trials.transpose('presentation', 'neuroid').values, trials['stimulus_id'].values
        by_stimulus = np.stack([rows[shown == stimulus] for stimulus in np.unique(shown)])
        reliability = across_trial_variance(by_stimulus, trials_are='repetition')
        super().__init__(identifier='your-benchmark',
                         ceiling=restated(reliability, reliability.median()),
                         version=1,
                         parent='neural',            # 'neural' | 'behavior' | 'engineering'
                         bibtex=BIBTEX)
        # The target of the metric: the mean over the repetitions, one row for each stimulus.
        # Group by every presentation coord except `repetition`.
        self._assembly = trials.multi_groupby(['stimulus_id', 'object_name']).mean(dim='presentation')
        self.stimulus_set = trials.attrs['stimulus_set']
        # TODO: your metric. A predictivity metric REGRESSES model units onto target
        # units, so the two need not have matching unit counts — that is what lets any
        # model be scored against fixed measurements. A model that predicts the measured
        # units itself is scored by a direct step of the benchmark (VoxelBenchmark's
        # direct=), not by a metric.
        #
        # `linear_predictivity` is used here rather than the more common `pls` because
        # PLS defaults to 25 components and raises if a model has fewer units than that
        # ("`n_components` upper bound is 16. Got 25"). Production neural benchmarks
        # generally do use `pls` — switch once your models are wide enough.
        #
        # The split: 10 folds, 90 % of the stimuli to fit and 10 % to test. Keep at least
        # 3 stimuli in each test fold; more give a steadier score. With few stimuli,
        # change the split, for example
        #   load_metric('linear_predictivity',
        #               crossvalidation_kwargs=dict(splits=10, train_size=0.5))
        # (12 stimuli: 6 to fit, 6 to test). docs/guides/write_a_benchmark.md lists the
        # metrics and their arguments.
        self._metric = load_metric('linear_predictivity')

    def __call__(self, subject) -> Score:
        # 1) show the stimuli and record the subject's IT response, 70-170 ms after onset
        predictions = neural_response(
            subject=subject,
            stimuli=self.stimulus_set,
            outputs=sorted(self.requested_output_channels),
            time_bins=[(70, 170)],    # TODO: your time window, in ms
        )
        # 2) label each response with its stimulus category, matched by stimulus_id;
        #    the metric's cross-validation keeps categories balanced across folds
        categories = dict(zip(self.stimulus_set['stimulus_id'], self.stimulus_set['object_name']))
        predictions = replace_presentation_coord(
            predictions,
            coord_name='object_name',
            values=[categories[stimulus_id] for stimulus_id in predictions['stimulus_id'].values],
        )
        # 3) score against the target
        raw = self._metric(predictions, self._assembly)
        # 4) read the correlation r against the ceiling: sign(r) * r ** 2 / reliability, the
        #    formula of Brain-Score 2.0 with the sign kept (r squared and a reliability are
        #    both shares of variance). For an accuracy against people, give no `value`:
        #    benchmark_score then divides raw by the ceiling. It also writes raw, ceiling,
        #    normalized, metric and benchmark_version on the score.
        r = float(raw)
        return benchmark_score(self, raw=raw, metric='linear_predictivity',
                               value=abs(r) * r / float(self.ceiling))
