"""Brain-Score (UMI v2) benchmarks of the active vision benchmark.

Thin layer over ``evaluation``: each benchmark runs the subject through the
closed-loop environments with ``brainscore_core.streaming_helpers.environment_session`` (one
session per trial, the subject's ``participate``), then scores the runs. Scores are built with
``brainscore.benchmarks.benchmark_score`` (the only ``Score(...)`` here is the ceiling).

Identifiers: ``AV.<data>-<family>`` (answer protocol) and ``AV.Chen2021.COCOSearch18.fixate-<family>``
(fixate protocol). See PROTOCOL.md and README.md for the table.
"""
from __future__ import annotations

import hashlib
from functools import cached_property
from typing import Any, Dict, Optional, Sequence

import numpy as np
import pandas as pd

from brainscore_core.benchmarks import BenchmarkBase
from brainscore_core.metrics import Score
from brainscore_core.streaming_helpers import environment_session
from brainscore.benchmarks import benchmark_score

from brainscore.benchmarks.active_vision import evaluation as ev
from brainscore.benchmarks.active_vision.data import DATASETS, load_trials
from brainscore.benchmarks.active_vision.environments.replay import HumanReplayEnvironment
from brainscore.benchmarks.active_vision.environments.search import ActiveVisionEnvironment
from brainscore.benchmarks.active_vision.protocol import ACT_INVALID, ANSWER_POLICY, INVALID_RESULT_FRACTION, PROTOCOL_ANSWER, PROTOCOL_FIXATE

DATA_ID = {"COCO-Search18": "Chen2021.COCOSearch18", "NaturalDesign": "Zhang2018.NaturalDesign",
           "Waldo": "Zhang2018.Waldo", "AiR-D": "Chen2020.AiRD", "VQA-MHUG": "Sood2021.VQAMHUG"}
VERSION = 1

# The papers of this benchmark, then those of its data. AiR-D takes its images and questions from GQA, VQA-MHUG from
# VQA v2. The papers of the metrics are in the README.
BIBTEX = """@inproceedings{pourrahimi2027closing,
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
}

@article{chen2021cocosearch18,
  title={{COCO-Search18} fixation dataset for predicting goal-directed attention control},
  author={Chen, Yupei and Yang, Zhibo and Ahn, Seoyoung and Samaras, Dimitris and
          Hoai, Minh and Zelinsky, Gregory},
  journal={Scientific Reports},
  volume={11},
  number={1},
  pages={8776},
  year={2021},
  url={https://doi.org/10.1038/s41598-021-87715-9},
}

@article{zhang2018finding,
  title={Finding any {Waldo} with zero-shot invariant and efficient visual search},
  author={Zhang, Mengmi and Feng, Jiashi and Ma, Keng Teck and Lim, Joo Hwee and
          Zhao, Qi and Kreiman, Gabriel},
  journal={Nature Communications},
  volume={9},
  number={1},
  pages={3730},
  year={2018},
  url={https://doi.org/10.1038/s41467-018-06217-x},
}

@inproceedings{chen2020air,
  title={{AiR}: Attention with Reasoning Capability},
  author={Chen, Shi and Jiang, Ming and Yang, Jinhui and Zhao, Qi},
  booktitle={European Conference on Computer Vision},
  pages={91--107},
  year={2020},
  url={https://doi.org/10.1007/978-3-030-58452-8_6},
}

@inproceedings{hudson2019gqa,
  title={{GQA}: A New Dataset for Real-World Visual Reasoning and Compositional Question Answering},
  author={Hudson, Drew A and Manning, Christopher D},
  booktitle={IEEE/CVF Conference on Computer Vision and Pattern Recognition},
  pages={6693--6702},
  year={2019},
  url={https://doi.org/10.1109/CVPR.2019.00686},
}

@inproceedings{sood2021vqamhug,
  title={{VQA-MHUG}: A Gaze Dataset to Study Multimodal Neural Attention in Visual Question Answering},
  author={Sood, Ekta and K{\\"o}gel, Fabian and Strohm, Florian and Dhar, Prajit and
          Bulling, Andreas},
  booktitle={Proceedings of the 25th Conference on Computational Natural Language Learning},
  pages={27--43},
  year={2021},
  url={https://doi.org/10.18653/v1/2021.conll-1.3},
}

@inproceedings{goyal2017making,
  title={Making the {V} in {VQA} Matter: Elevating the Role of Image Understanding in Visual Question Answering},
  author={Goyal, Yash and Khot, Tejas and Summers-Stay, Douglas and Batra, Dhruv and
          Parikh, Devi},
  booktitle={IEEE Conference on Computer Vision and Pattern Recognition},
  pages={6904--6913},
  year={2017},
  url={https://doi.org/10.1109/CVPR.2017.670},
}"""

METRIC_NAME = {
    "multimatch": "MultiMatch (mean of shape, direction, length, position) vs participants",
    "sequence_score": "Sequence Score (MeanShift clusters + Needleman-Wunsch) vs participants",
    "correct_mismatch": "Correct Probability Mismatch: sum over steps |model - mean human| cumulative correct curve",
    "completed_mismatch": "Completed Probability Mismatch: sum over steps |model - mean human| cumulative completed curve",
    "saccade_jsd": "mean over 5 saccade/fixation distributions of 1 - JSD/ln2 vs participants",
    "hsp_nss": "HSP normalized scanpath saliency", "hsp_auc": "HSP AUC",
    "hsp_ll": "HSP log-likelihood vs uniform (bits)", "hsp_ig": "HSP information gain vs centre bias (bits)",
}

MAP_POLICY = ("One answer per step: the next-fixation map. A step without a usable map (100 finite values) is invalid "
              "and is left out of the score. A run with more than 10 percent invalid steps is flagged invalid. Motor acts "
              "are ignored: gaze follows the participant.")



def _trial_hash(trials) -> str:
    return hashlib.sha1("|".join(t.trial_id for t in trials).encode()).hexdigest()[:12]


def run_sessions(subject, environments: Sequence, outputs: Sequence[str], optional: Sequence[str] = ()) -> list:
    """One UMI session per trial; per-step ``behavior:probabilities`` are attached to the run.

    ``optional`` outputs are requested only when the subject declares them (UMI refuses an
    answer on a channel the session did not request).
    """
    offered = set(getattr(subject, "out_channels", ()) or ())
    outputs = list(outputs) + [c for c in optional if c in offered and c not in outputs]
    runs = []
    for env in environments:
        with environment_session(env, outputs=list(outputs)) as session:
            subject.participate(session)
        run = env.run
        if "behavior:probabilities" in outputs:
            try:
                probs = session.collect("behavior:probabilities")
                vals = np.asarray(getattr(probs, "values", probs), dtype=float)
                for step, row in zip(run.steps, vals.reshape(len(vals), -1)):
                    step.prob_map = row.reshape(10, 10) if row.size == 100 and np.all(np.isfinite(row)) else None
            except Exception:  # no map was given: the rows stay unscored
                pass
        runs.append(run)      # the session's begin event already resets the subject before each trial
    return runs


def _step_states(runs, usable) -> list:
    """The state of every answer (one per step), for ``benchmark_score``: one table per trial."""
    return [pd.DataFrame({"response_state": ["valid" if usable(s) else "invalid" for s in r.steps]}) for r in runs]


class _AVBenchmark(BenchmarkBase):
    trial_memory = "none"
    essential_input_channels = frozenset({"vision:image", "observation"})
    required_input_channels = frozenset({"vision:image", "observation", "instruction"})

    def __init__(self, dataset: str, family: str, protocol: str = PROTOCOL_ANSWER,
                 n_trials: Optional[int] = None, trials=None, use_cache: bool = True):
        if dataset not in DATASETS:
            raise KeyError(dataset)
        self.dataset, self.family, self.protocol = dataset, family, protocol
        self._n_trials, self._trials_override, self.use_cache = n_trials, trials, use_cache
        suffix = ".fixate" if protocol == PROTOCOL_FIXATE else ""
        identifier = f"AV.{DATA_ID[dataset]}{suffix}-{family}"
        if n_trials is not None or trials is not None:
            identifier += f".subset{_trial_hash(self.trials) if trials is not None else n_trials}"
        super().__init__(identifier=identifier, ceiling=None, version=VERSION,
                         parent=f"AV-{family.split('_')[0] if family.startswith('hsp') else family}",
                         bibtex=BIBTEX)

    @cached_property
    def trials(self):
        return list(self._trials_override) if self._trials_override is not None else load_trials(self.dataset, self._n_trials)

    @cached_property
    def references(self) -> ev.References:
        return ev.References(self.dataset, self.trials, self.protocol, use_cache=self.use_cache)

    def _attrs(self, res: Dict[str, Any], runs) -> Dict[str, Any]:
        extra = {k: v for k, v in res.items() if k not in ("raw", "ceiling", "value")}
        return {"floor": extra.pop("floor"), "details": extra, "protocol": self.protocol, "dataset": self.dataset,
                "n_trials_run": len(runs)}


class FreeRunBenchmark(_AVBenchmark):
    """Model-generated scanpaths (answer or fixate protocol)."""
    requested_output_channels = frozenset({"motor"})

    @cached_property
    def ceiling(self) -> Score:
        return Score(self.references.free_run()[self.family]["ceiling"])

    def _runs(self, subject):
        envs = [ActiveVisionEnvironment(t, self.protocol) for t in self.trials]
        return run_sessions(subject, envs, ["motor"], optional=["behavior:probabilities"])

    def __call__(self, subject) -> Score:
        runs = self._runs(subject)
        metrics = ev.free_run_metrics(runs, self.dataset, self.trials, self.protocol, (self.family,))
        res = ev.score_free_run(self.family, metrics, self.references.free_run())
        return benchmark_score(self, raw=res["raw"], metric=METRIC_NAME[self.family], value=res["value"],
                               answers=_step_states(runs, lambda s: s.act != ACT_INVALID), answer_policy=ANSWER_POLICY,
                               invalid_limit=INVALID_RESULT_FRACTION, **self._attrs(res, runs))


class HSPBenchmark(_AVBenchmark):
    """Human scanpath prediction: replay one participant per trial, score the next-fixation maps."""
    requested_output_channels = frozenset({"motor", "behavior:probabilities"})

    @cached_property
    def ceiling(self) -> Score:
        m = self.family.split("_", 1)[1].upper()
        return Score(self.references.hsp()["Human"][m]["mean"])

    def _runs(self, subject):
        envs = [HumanReplayEnvironment(t, seq, s, r) for (t, s, r, seq) in self.references.replays()]
        return run_sessions(subject, envs, ["motor", "behavior:probabilities"])

    def __call__(self, subject) -> Score:
        from brainscore.benchmarks.active_vision.metrics import hsp
        runs = self._runs(subject)
        model_eval = hsp.evaluate(runs, self.references.human_sequences())
        res = ev.score_hsp(self.family, model_eval, self.references.hsp())
        return benchmark_score(self, raw=res["raw"], metric=METRIC_NAME[self.family], value=res["value"],
                               answers=_step_states(runs, lambda s: s.prob_map is not None), answer_policy=MAP_POLICY,
                               invalid_limit=INVALID_RESULT_FRACTION, **self._attrs(res, runs))
