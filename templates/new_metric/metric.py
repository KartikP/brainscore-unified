"""TODO: one-line description of what your metric measures and WHICH alignment
axis it is (predictivity / representational / topographic / behavioral / causal).

A metric compares two assemblies and returns a Score (here a mean Pearson r in [-1, 1]:
1 = identical, 0 = no match). It must NOT depend on a particular model — only on the two
assemblies. This example compares rows by position: give it two assemblies in the same
`presentation` order (for example, both sorted by `stimulus_id`).

**This file runs as-is.** It implements mean per-unit Pearson correlation — a real, if
plain, predictivity metric that scores identical inputs at 1.0 and unrelated inputs near
0. Copy the folder, run `pytest`, watch it pass, then replace the marked block with your
own comparison and keep the tests green as you go.
"""
import numpy as np

from brainscore_core.metrics import Metric, Score, per_unit_pearson


class YourMetric(Metric):
    """Mean per-unit Pearson correlation between two (presentation, neuroid) assemblies.

    TODO: describe YOUR comparison here, and document what coords each assembly must
    carry (e.g. matching `presentation` for RSA; per-unit `tissue_x`/`tissue_y` for
    topographic).
    """

    def __init__(self, **params):
        # TODO: stash any configuration (n_bins, n_components, alpha, ...).
        self.params = params

    def __call__(self, assembly1, assembly2) -> Score:
        # assembly1 is typically the model prediction, assembly2 the target measurement.
        # Convention: (presentation, neuroid). Use .transpose('presentation', 'neuroid')
        # for a fixed axis order; read neuroid coords via walk_coords(assembly).
        a = np.asarray(assembly1.transpose('presentation', 'neuroid').values, dtype=float)
        b = np.asarray(assembly2.transpose('presentation', 'neuroid').values, dtype=float)

        # Fail loudly on a mismatch rather than returning a misleading number.
        # Worth keeping whatever your metric ends up doing.
        if a.shape != b.shape:
            raise ValueError('assemblies must have matching shape to compare per unit; '
                             f'got {a.shape} and {b.shape}')
        if a.shape[0] < 2:
            raise ValueError('need at least 2 presentations to correlate')

        # ---- BEGIN: replace this block with your own comparison ----------------
        # Correlate each unit's profile across presentations, then average.
        per_unit = per_unit_pearson(a, b)
        # A unit with no variance carries no information (NaN); drop it.
        usable = ~np.isnan(per_unit)
        if not usable.any():
            raise ValueError('no units with non-zero variance in both assemblies')
        per_unit = per_unit[usable]
        value = float(np.mean(per_unit))
        # ---- END ---------------------------------------------------------------

        score = Score(value)
        score.attrs['metric'] = 'your-metric'
        # Keeping per-unit detail costs nothing and makes later debugging and
        # plotting possible. Most useful metrics expose something like this.
        score.attrs['raw'] = per_unit
        score.attrs['n_units_scored'] = int(usable.sum())
        return score
