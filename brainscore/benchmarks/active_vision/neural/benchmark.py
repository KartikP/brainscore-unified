"""Prediction of macaque OFC and VPA activity during visual search (Zhang et al. 2025, Scientific Data 12:779).

The monkey's fixations are replayed to the subject, which reports its region at every step; a ridge regression from
that activity predicts the firing rates before the next fixation (``predictivity``). Not registered: it has not been
run on the real recordings yet. Once it reproduces the paper's values, add to the plugin's ``__init__.py``::

    benchmark_registry['AV.Zhang2025.OFC-ridge'] = lambda: _neural('OFC')
    benchmark_registry['AV.Zhang2025.VPA-ridge'] = lambda: _neural('VPA')
"""
import numpy as np

from brainscore.benchmarks import benchmark_score, not_estimated
from brainscore.benchmarks.active_vision.environments.monkey_replay import MonkeyReplayEnvironment
from brainscore.benchmarks.active_vision.neural import monkey
from brainscore_core.benchmarks import BenchmarkBase
from brainscore_core.streaming_helpers import environment_session

BIBTEX = """@article{zhang2025large,
  title={A large neuronal dataset for natural category-based free-gaze visual search in macaques},
  author={Zhang, Jie and Zhu, Xiaocang and Zhou, Huihui and Wang, Shuo},
  journal={Scientific Data},
  volume={12},
  number={1},
  pages={779},
  year={2025},
  url={https://doi.org/10.1038/s41597-025-05130-5},
}

@inproceedings{pourrahimi2027closing,
  title={Closing the Perception-Action Loop with Human-Aligned Vision-Language Models},
  author={Pourrahimi, Motahareh and Weng, Zihan and Ktari, Aziz and Yan, Jiadong and
          Gomez, Lucas and Gr{\\'e}goire, Philippe-Olivier and Webb, Taylor Whittington and
          Bashivan, Pouya},
  booktitle={International Conference on Learning Representations},
  year={2027},
  url={https://openreview.net/forum?id=HhzviI53Cr},
}

@article{pourrahimi2025neural,
  title={Neural signatures of associational cortex emerge in a goal-directed model of visual search},
  author={Pourrahimi, Motahareh and Bashivan, Pouya},
  journal={bioRxiv},
  pages={2025--06},
  year={2025},
  publisher={Cold Spring Harbor Laboratory},
  url={https://doi.org/10.1101/2025.06.06.658387},
}"""


class MacaqueSearchPredictivity(BenchmarkBase):
    """Mean over neurons of the correlation between predicted and recorded condition averages, for one region."""
    trial_memory = 'none'
    essential_input_channels = frozenset({'vision:image', 'observation'})
    required_input_channels = essential_input_channels | {'instruction'}

    def __init__(self, region, root=None, **fit):
        super().__init__(identifier=f'AV.Zhang2025.{region}-ridge', version=1, parent='neural', bibtex=BIBTEX,
                         ceiling=not_estimated('a correlation of 1; the noise ceiling of the recordings is not estimated'))
        self.region, self._root, self._fit = region, root, fit
        self.requested_output_channels = frozenset({'motor', f'neural:{region}'})

    def __call__(self, subject):
        records, features = monkey.load_records(self._root), {}
        channel = f'neural:{self.region}'
        for record in records:
            trial, fixations = monkey.trial_and_fixations(record, self._root)
            with environment_session(MonkeyReplayEnvironment(trial, fixations), outputs=['motor', channel]) as session:
                subject.participate(session)
            features[trial.trial_id] = np.asarray(session.collect(channel), float).reshape(len(fixations) - 1, -1)
        result = monkey.predictivity(records, features, self.region, root=self._root, **self._fit)
        return benchmark_score(self, raw=result['mean_r'], metric='ridge: mean over neurons of the condition-average r',
                               sem=result['sem_r'], n_neurons=result['n_neurons'], n_sessions=len(result['sessions']),
                               neuron_r={name: session['neuron_r'] for name, session in result['sessions'].items()})
