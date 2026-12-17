"""Neural predictivity during visual search (Zhang et al. 2025 macaque OFC / VPA): the encoding metric.

Port of the collaborator's readout (by Aziz Ktari,
``neural_prediction/regression_cv.py`` and ``neural_prediction/readout/macaque_activation_regression.py``):

* pairs: in a trial with retained fixations 0..n-1, the model's activity after it has seen fixation
  ``i`` (replay row ``i``, i = 0..n-2) is paired with the firing rate stored at row ``i + 1`` of the
  neural file - spikes in [onset_i, onset_{i+1}), the activity preceding the next fixation
  (``build_aligned_sessions``, alignment ``next_pre_action``);
* condition of a pair: (cue category, 10x10 cell of fixation i, 10x10 cell of fixation i + 1);
* per session and region: five-fold cross-validation grouped by trial; on the training trials
  standardise, PCA (512 components, ``random_state=0``) and ridge (alpha = 1e5), predict the held-out
  trials (``fit_method('shared_ridge')``);
* score: held-out predictions and recorded rates are averaged within conditions seen at least twice;
  the per-neuron Pearson r between the two condition-averaged series (``score``, ``condition_mean``).
  A region's predictivity is the mean r over its neurons, pooled over sessions.

The features are whatever the model reports on ``neural:<region>`` at the replay rows (any layer, any
pooling); the paper's source features (image-token MLP activations pooled into 10 bins) are the model's
side, not the benchmark's.
"""
from __future__ import annotations

from typing import Dict, List, Sequence

import numpy as np

from brainscore.metrics.encoding import SklearnRidge

N_PCS = 512
ALPHA = 1e5
N_FOLDS = 5
MIN_REPEATS = 2


def safe_pearson(a: np.ndarray, b: np.ndarray) -> float:
    """``_safe_pearson``: NaN with fewer than 3 finite pairs or a constant series."""
    from scipy.stats import pearsonr
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 3:
        return float("nan")
    a, b = a[ok], b[ok]
    if np.std(a) == 0 or np.std(b) == 0:
        return float("nan")
    return float(pearsonr(a, b).statistic)


def condition_average(y: np.ndarray, pred: np.ndarray, conditions: np.ndarray, min_repeats: int = MIN_REPEATS):
    """``_condition_average``: means within conditions seen at least ``min_repeats`` times."""
    unique, inverse, counts = np.unique(conditions, axis=0, return_inverse=True, return_counts=True)
    inverse = np.asarray(inverse).reshape(-1)
    keep = np.flatnonzero(counts >= min_repeats)
    if len(keep) < 3:
        raise ValueError(f"Only {len(keep)} conditions have at least {min_repeats} repetitions")
    return (np.stack([y[inverse == i].mean(axis=0) for i in keep]),
            np.stack([pred[inverse == i].mean(axis=0) for i in keep]), counts[keep])


def _transform(x_train, x_test, n_pcs):
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler().fit(x_train)
    train, test = scaler.transform(x_train), scaler.transform(x_test)
    resolved = min(n_pcs, train.shape[0] - 1, train.shape[1])
    pca = PCA(resolved, random_state=0).fit(train)
    return pca.transform(train), pca.transform(test), resolved


def cross_validated_predictions(x: np.ndarray, y: np.ndarray, groups: np.ndarray, n_pcs: int = N_PCS,
                                alpha: float = ALPHA, n_folds: int = N_FOLDS):
    """Held-out ridge predictions of ``y`` from ``x`` (``fit_method('shared_ridge')``)."""
    from sklearn.model_selection import GroupKFold
    prediction = np.full_like(y, np.nan, dtype=np.float32)
    folds = []
    for fold, (train, test) in enumerate(GroupKFold(min(n_folds, len(np.unique(groups)))).split(x, y, groups)):
        if set(groups[train]) & set(groups[test]):
            raise AssertionError("a trial is in both the training and the test folds")
        xa, xb, resolved = _transform(x[train], x[test], n_pcs)
        prediction[test] = SklearnRidge().prepare([xa], y[train], [xb]).predict([alpha])
        folds.append({"fold": fold, "resolved_pca": int(resolved), "train_trials": int(len(np.unique(groups[train]))),
                      "test_trials": int(len(np.unique(groups[test])))})
    if not np.isfinite(prediction).all():
        raise ValueError("held-out predictions are incomplete")
    return prediction, folds


def session_predictivity(x: np.ndarray, y: np.ndarray, groups: np.ndarray, conditions: np.ndarray,
                         **kwargs) -> Dict[str, object]:
    """Per-neuron r of one session: on single transitions and on condition means (the paper's)."""
    y = np.asarray(y, np.float32)           # float32 targets and predictions, as the collaborator's code
    pred, folds = cross_validated_predictions(np.asarray(x, float), y, np.asarray(groups), **kwargs)
    out = {"n_samples": int(len(y)), "n_trials": int(len(np.unique(groups))), "folds": folds,
           "transition_r": [safe_pearson(y[:, i], pred[:, i]) for i in range(y.shape[1])]}
    try:
        cy, cp, counts = condition_average(y, pred, np.asarray(conditions))
        out["neuron_r"] = [safe_pearson(cy[:, i], cp[:, i]) for i in range(cy.shape[1])]
        out["n_conditions"] = int(len(counts))
    except ValueError as e:
        out["neuron_r"], out["n_conditions"], out["condition_error"] = [float("nan")] * y.shape[1], 0, str(e)
    return out


def pairs_from_trial(features: np.ndarray, rates: np.ndarray, cells: Sequence[Sequence[int]], cue_category: int):
    """(x, y, conditions) of one trial: ``features`` (n-1, d) from replay rows 0..n-2, ``rates`` (n, units)
    stored by fixation (row i+1 = [onset_i, onset_{i+1})), ``cells`` the (row, col) of each fixation."""
    n = len(cells)
    if n < 2:
        return None
    features = np.asarray(features, float).reshape(n - 1, -1)
    conditions = [(int(cue_category), int(cells[i - 1][0]), int(cells[i - 1][1]), int(cells[i][0]), int(cells[i][1]))
                  for i in range(1, n)]
    return features, np.asarray(rates, np.float32)[1:n], np.asarray(conditions, np.int64)


def region_predictivity(sessions: Dict[str, List[Dict[str, object]]], **kwargs) -> Dict[str, object]:
    """``sessions``: session -> list of {trial_id, features, rates, cells, cue_category}. Returns the
    per-session results and the mean / SEM of the neurons' condition-mean r over all sessions."""
    per_session, all_r = {}, []
    for session, trials in sessions.items():
        xs, ys, gs, cs = [], [], [], []
        for t in trials:
            p = pairs_from_trial(t["features"], t["rates"], t["cells"], t["cue_category"])
            if p is None:
                continue
            xs.append(p[0])
            ys.append(p[1])
            cs.append(p[2])
            gs += [t["trial_id"]] * len(p[1])
        if len(set(gs)) < 2:
            continue
        res = session_predictivity(np.concatenate(xs), np.concatenate(ys), np.asarray(gs), np.concatenate(cs), **kwargs)
        per_session[session] = res
        all_r += [r for r in res["neuron_r"] if np.isfinite(r)]
    r = np.asarray(all_r, float)
    return {"mean_r": float(r.mean()) if r.size else float("nan"),
            "sem_r": float(r.std(ddof=1) / np.sqrt(r.size)) if r.size > 1 else float("nan"),
            "n_neurons": int(r.size), "sessions": per_session}
