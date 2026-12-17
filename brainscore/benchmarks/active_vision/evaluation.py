"""Benchmark families: raw metric of a run, human ceiling and chance floor (no Brain-Score import).

Every scored family reports ``raw`` (the source code's metric), ``ceiling`` (the human-human
value, model-independent, leave-one-participant-out as in the sources), ``floor`` (the chance
subject of ``baselines``; for the probability-mismatch metrics the subject that never
answers) and ``value = (raw - floor) / (ceiling - floor)`` clipped below at 0 (not above).
For "lower is better" metrics (probability mismatch) the same formula orients the scale so that
the floor is 0 and the human reference is 1.

Free-run families share one closed-loop run per (subject, dataset, protocol); HSP families share
one replay run per (subject, dataset).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

from brainscore.benchmarks.active_vision import paths
from brainscore.benchmarks.active_vision.protocol import PROTOCOL_ANSWER, TASK_VS, Trial, TrialRun

REFERENCE_VERSION = 3   # 2: HSP floors = chance subjects scored as models; 3: same normalisation
# Human references and chance floors of the full datasets, shipped so that a first score takes seconds
# (computing them takes minutes to hours). The file name hashes the version, dataset, protocol and trials.
SHIPPED_REFERENCES = Path(__file__).resolve().parent / "data" / "references"
FREE_RUN_FAMILIES = ("multimatch", "sequence_score", "correct_mismatch", "completed_mismatch", "saccade_jsd")
HSP_FAMILIES = ("hsp_nss", "hsp_auc", "hsp_ll", "hsp_ig")
# HSP is not scored on Waldo and VQA-MHUG (README.md): there, participants do not predict
# each other's next fixation better than chance, so there is no usable ceiling.
HSP_DATASETS = ("COCO-Search18", "NaturalDesign", "AiR-D")
LOWER_IS_BETTER = {"correct_mismatch", "completed_mismatch"}


def normalized_value(raw: float, floor: float, ceiling: float, lower_is_better: bool = False) -> float:
    """(raw - floor) / (ceiling - floor), at least 0. NaN when the human ceiling is not better than the
    chance floor: such a metric cannot rank models on that data."""
    den = ceiling - floor
    if not np.isfinite(raw) or not np.isfinite(den) or (den >= 0 if lower_is_better else den <= 0):
        return float("nan")
    return float(max(0.0, (raw - floor) / den))


# --------------------------------------------------------------------------------------
# Aligned (grid) scanpaths for the saccade statistics
# --------------------------------------------------------------------------------------

def _lenient(trial: Trial):
    if trial.task != TASK_VS or not trial.target_mask_path:
        return None
    from brainscore.benchmarks.active_vision import scoring
    from brainscore.benchmarks.active_vision.metrics.grid_alignment import lenient_map
    f = trial.frame
    return lenient_map(scoring.load_target_mask(trial.target_mask_path, f.width, f.height), f)


def _aligned(raw_px: np.ndarray, trial: Trial, lenient) -> np.ndarray:
    from brainscore.benchmarks.active_vision.humans import normalize_scanpath_with_center
    from brainscore.benchmarks.active_vision.metrics.grid_alignment import align, to_grid_frame
    xy = normalize_scanpath_with_center(np.asarray(raw_px, float).reshape(-1, 2), trial.frame.size)[1:]
    return align(to_grid_frame(xy, trial.frame), lenient)


def aligned_run_scanpaths(runs: Sequence[TrialRun], trials: Dict[str, Trial], lenients) -> List[np.ndarray]:
    return [_aligned(r.fixations_px, trials[r.trial_key], lenients.get(r.trial_key)) for r in runs]


def aligned_human_scanpaths(dataset: str, trials: Dict[str, Trial], lenients) -> Dict[str, List[np.ndarray]]:
    from brainscore.benchmarks.active_vision.humans import load_humans, mapped_px
    out: Dict[str, List[np.ndarray]] = {}
    for ht in load_humans(dataset):
        t = trials.get(ht.trial_key)
        if t is None or ht.xy.shape[0] == 0:
            continue
        out.setdefault(ht.subject_id, []).append(_aligned(mapped_px(ht, t.frame.size), t, lenients.get(ht.trial_key)))
    return out


def fixate_human_pairs(aligned_humans: Dict[str, List[Tuple[str, np.ndarray]]], lenients, max_x: int = 8):
    """(subject, key, found_at, terminal) for the `fixate` protocol: found_at = first aligned fixation on
    a lenient target cell; per-subject denominators = trials performed."""
    from brainscore.benchmarks.active_vision.metrics.grid_alignment import nearest_cell
    pairs = []
    for subj, items in aligned_humans.items():
        for key, seq in items:
            fa = None
            cells = nearest_cell(seq[1:]) if len(seq) > 1 else []
            for i, c in enumerate(cells):
                if lenients[key][int(c)] == 1:
                    fa = i + 1
                    break
            pairs.append((subj, key, fa, fa if fa is not None else 10 ** 6))
    return pairs


# --------------------------------------------------------------------------------------
# Family computations on runs
# --------------------------------------------------------------------------------------

def free_run_metrics(runs: Sequence[TrialRun], dataset: str, trials: Sequence[Trial], protocol: str,
                     families: Sequence[str] = FREE_RUN_FAMILIES) -> Dict[str, Dict[str, Any]]:
    from brainscore.benchmarks.active_vision.metrics import curves, saccades, scanpath_similarity as ss
    tmap = {t.trial_key: t for t in trials}
    out: Dict[str, Dict[str, Any]] = {}
    if "multimatch" in families or "sequence_score" in families:
        res = ss.compare(runs, dataset, human_between=False)
        mm, sq = res["model"]["multimatch"], res["model"]["sequence_score"]
        out["multimatch"] = {"raw": mm["average"], "components": {c: mm[c] for c in ss.MM_COMPONENTS},
                             "n_trials": mm["n"]}
        out["sequence_score"] = {"raw": sq["score"], "n_trials": sq["n"]}
    if any(f in families for f in ("correct_mismatch", "completed_mismatch")):
        max_x = curves.MAX_X if protocol == PROTOCOL_ANSWER else 8
        mc = curves.model_curves(runs, max_x)
        out["curves"] = {"model": {k: v.tolist() for k, v in mc.items()}}
        out["_model_curves"] = mc
    if "saccade_jsd" in families:
        lenients = {k: _lenient(t) for k, t in tmap.items()}
        model_sp = aligned_run_scanpaths(runs, tmap, lenients)
        out["saccade_jsd"] = {"model_distributions": saccades.distributions(model_sp),
                              "hv_bias": saccades.hv_bias(model_sp)}
    return out


class References:
    """Human references and chance floors of one (dataset, protocol); cached on disk."""

    def __init__(self, dataset: str, trials: Sequence[Trial], protocol: str = PROTOCOL_ANSWER,
                 use_cache: bool = True):
        self.dataset, self.trials, self.protocol = dataset, list(trials), protocol
        self.task = self.trials[0].task
        self.tmap = {t.trial_key: t for t in self.trials}
        self.use_cache = use_cache
        self._free = None
        self._hsp = None

    # --- cache ----------------------------------------------------------------------
    def _cache_path(self, kind: str):
        keys = ",".join(sorted(self.tmap))
        h = hashlib.sha1(f"{REFERENCE_VERSION}|{self.dataset}|{self.protocol}|{kind}|{keys}".encode()).hexdigest()[:16]
        return paths.packaged_root() / "references" / f"{self.dataset}_{self.protocol}_{kind}_{h}.json"

    def _cached(self, kind: str, compute):
        if self.use_cache:
            p = self._cache_path(kind)
            for q in (p, SHIPPED_REFERENCES / p.name):   # yours, then the ones computed on the full datasets
                if q.exists():
                    return json.loads(q.read_text())
        val = compute()
        if self.use_cache:
            p = self._cache_path(kind)
            p.parent.mkdir(parents=True, exist_ok=True)
            tmp = p.with_suffix(".tmp")
            tmp.write_text(json.dumps(val))
            tmp.replace(p)
        return val

    # --- free-run references --------------------------------------------------------
    def free_run(self) -> Dict[str, Any]:
        if self._free is None:
            self._free = self._cached("free_run", self._compute_free_run)
        return self._free

    def _compute_free_run(self) -> Dict[str, Any]:
        from brainscore.benchmarks.active_vision.baselines import UniformPolicy
        from brainscore.benchmarks.active_vision.environments.search import ActiveVisionEnvironment
        from brainscore.benchmarks.active_vision.metrics import curves, saccades, scanpath_similarity as ss
        from brainscore.benchmarks.active_vision.runner import run_trials
        ds, task = self.dataset, self.task
        ref: Dict[str, Any] = {}
        # human-between MultiMatch / Sequence Score over every trial with humans
        humans = ss.human_records(ds, {k: t.frame.size for k, t in self.tmap.items()})
        clusters = ss.build_clusters(humans)
        hmm = ss.multimatch(humans, humans, exclude_same_subject=True)
        hss = ss.sequence_score(humans, clusters, exclude_same_string=True)
        ref["multimatch"] = {"ceiling": hmm["average"], "ceiling_components": {c: hmm[c] for c in ss.MM_COMPONENTS}}
        ref["sequence_score"] = {"ceiling": hss["score"]}
        # chance floor: the uniform subject in the same closed loop
        uni_runs = run_trials(UniformPolicy(42), [ActiveVisionEnvironment(t, self.protocol) for t in self.trials])
        um = free_run_metrics(uni_runs, ds, self.trials, self.protocol, ("multimatch", "sequence_score", "saccade_jsd"))
        ref["multimatch"]["floor"] = um["multimatch"]["raw"]
        ref["sequence_score"]["floor"] = um["sequence_score"]["raw"]
        # curves
        lenients = {k: _lenient(t) for k, t in self.tmap.items()}
        if self.protocol == PROTOCOL_ANSWER:
            pairs = curves._human_pairs(ds, self.tmap.keys(), task, {})
            hc = curves.human_curves(pairs, task, curves.MAX_X)
            hh = curves.human_between_mismatch(pairs, task, curves.MAX_X)
            never = {m: float(np.sum(hc[m])) for m in ("correct", "completed")}
            ref["curves"] = {"human": {m: hc[m].tolist() for m in ("correct", "completed")},
                             "n_subjects": hc["n_subjects"]}
            ref["correct_mismatch"] = {"ceiling": hh["correct"], "floor": never["correct"]}
            ref["completed_mismatch"] = {"ceiling": hh["completed"], "floor": never["completed"]}
        else:
            ah = self._aligned_humans_keyed(lenients)
            pairs = fixate_human_pairs(ah, lenients)
            hc = curves.human_curves(pairs, TASK_VS, 8)
            hh = curves.human_between_mismatch(pairs, TASK_VS, 8)
            ref["curves"] = {"human": {"correct": hc["correct"].tolist()}, "n_subjects": hc["n_subjects"]}
            ref["correct_mismatch"] = {"ceiling": hh["correct"], "floor": float(np.sum(hc["correct"]))}
        # saccade statistics
        ah = aligned_human_scanpaths(ds, self.tmap, lenients)
        hd = [saccades.distributions(v) for _s, v in sorted(ah.items())]
        hb = saccades.human_between(hd)
        floor_jsd = saccades.jsd_to_humans(um["saccade_jsd"]["model_distributions"], hd)
        ref["saccade_jsd"] = {"ceiling": saccades.similarity(hb), "floor": saccades.similarity(floor_jsd),
                              "ceiling_jsd": hb, "floor_jsd": floor_jsd,
                              "human_distributions": [{k: v.tolist() for k, v in d.items()} for d in hd],
                              "human_hv_bias": saccades.hv_bias([s for v in ah.values() for s in v]),
                              "human_hv_bias_per_subject": [saccades.hv_bias(v) for _s, v in sorted(ah.items())]}
        return ref

    def _aligned_humans_keyed(self, lenients):
        from brainscore.benchmarks.active_vision.humans import load_humans, mapped_px
        out: Dict[str, list] = {}
        for ht in load_humans(self.dataset):
            t = self.tmap.get(ht.trial_key)
            if t is None or ht.xy.shape[0] == 0:
                continue
            out.setdefault(ht.subject_id, []).append(
                (ht.trial_key, _aligned(mapped_px(ht, t.frame.size), t, lenients.get(ht.trial_key))))
        return out

    # --- HSP references -------------------------------------------------------------
    def replays(self) -> List[Tuple[Trial, str, int, np.ndarray]]:
        """(trial, subject, repeat, sequence) - one participant per trial, the source seed-0 draw."""
        from brainscore.benchmarks.active_vision.humans import humans_by_key, hsp_sequence_px, select_replay_subject
        hb = humans_by_key(self.dataset)
        out = []
        for t in self.trials:
            recs = [h for h in hb.get(t.trial_key, []) if h.xy.shape[0] > 0]
            if not recs:
                continue
            ht = select_replay_subject(recs, t.trial_id, seed=0)
            out.append((t, str(ht.subject_id), int(getattr(ht, "repeat_idx", 0) or 0),
                        hsp_sequence_px(ht, t.frame.size)))
        return out

    def human_sequences(self):
        from brainscore.benchmarks.active_vision.metrics.hsp import HumanSequences
        return HumanSequences(self.dataset, {k: t.frame.size for k, t in self.tmap.items()})

    def hsp(self) -> Dict[str, Any]:
        if self._hsp is None:
            self._hsp = self._cached("hsp", self._compute_hsp)
        return self._hsp

    def _compute_hsp(self) -> Dict[str, Any]:
        from brainscore.benchmarks.active_vision.metrics import hsp
        reps = [(s, t.trial_key, r, seq) for (t, s, r, seq) in self.replays()]
        return hsp.human_reference(reps, self.human_sequences())


def score_free_run(family: str, metrics: Dict[str, Any], ref: Dict[str, Any]) -> Dict[str, Any]:
    """{'raw', 'ceiling', 'floor', 'value', ...attrs} for one free-run family."""
    from brainscore.benchmarks.active_vision.metrics import curves, saccades
    if family in ("multimatch", "sequence_score"):
        raw, ceil, floor = metrics[family]["raw"], ref[family]["ceiling"], ref[family]["floor"]
        extra = {k: v for k, v in metrics[family].items() if k != "raw"}
        if family == "multimatch":
            extra["ceiling_components"] = ref["multimatch"]["ceiling_components"]
    elif family in ("correct_mismatch", "completed_mismatch"):
        m = "correct" if family == "correct_mismatch" else "completed"
        raw = curves.probability_mismatch(metrics["_model_curves"][m], np.asarray(ref["curves"]["human"][m]))
        ceil, floor = ref[family]["ceiling"], ref[family]["floor"]
        extra = {"model_curve": metrics["_model_curves"][m].tolist(), "human_curve": ref["curves"]["human"][m]}
    elif family == "saccade_jsd":
        hd = [{k: np.asarray(v) for k, v in d.items()} for d in ref["saccade_jsd"]["human_distributions"]]
        jsd = saccades.jsd_to_humans(metrics["saccade_jsd"]["model_distributions"], hd)
        raw, ceil, floor = saccades.similarity(jsd), ref["saccade_jsd"]["ceiling"], ref["saccade_jsd"]["floor"]
        extra = {"jsd": jsd, "ceiling_jsd": ref["saccade_jsd"]["ceiling_jsd"], "hv_bias": metrics["saccade_jsd"]["hv_bias"],
                 "human_hv_bias": ref["saccade_jsd"]["human_hv_bias"]}
    else:
        raise KeyError(family)
    return {"raw": float(raw), "ceiling": float(ceil), "floor": float(floor),
            "value": normalized_value(float(raw), float(floor), float(ceil), family in LOWER_IS_BETTER), **extra}


def score_hsp(family: str, model_eval: Dict[str, Any], ref: Dict[str, Any]) -> Dict[str, Any]:
    m = family.split("_", 1)[1].upper()
    raw = model_eval["Model"][m]["mean"]
    # Floors: the chance subject of each metric scored exactly as a model is (its map smoothed like
    # every model map) - the uniform subject for NSS, AUC and LL; the centre-bias subject for IG
    # (IG's own baseline). A subject that returns that map scores 0.
    from brainscore.benchmarks.active_vision.metrics.hsp import CB_SUBJECT_KEY, UNIFORM_SUBJECT_KEY
    ceil = ref["Human"][m]["mean"]
    floor = ref[CB_SUBJECT_KEY if m == "IG" else UNIFORM_SUBJECT_KEY][m]["mean"]
    return {"raw": float(raw), "ceiling": float(ceil), "floor": float(floor),
            "value": normalized_value(float(raw), float(floor), float(ceil)),
            "sem": model_eval["Model"][m]["sem"], "center_bias": ref["Center Bias"][m]["mean"],
            "matched_rows": {k: model_eval[k][m]["mean"] for k in ("Center Bias", "Uniform", "Human")},
            "coverage": model_eval["coverage"]}
