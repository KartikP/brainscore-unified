"""Structural tests for the LeBel2023 whole-cortex encoding benchmark.

These run without the source pickle and without model weights: they exercise
the design-matrix and cross-validation logic directly, which is where the
scientific errors live.
"""

import numpy as np
import pytest

from brainscore_core.contract import Subject
from brainscore.benchmarks import region_score
from brainscore.benchmarks.lebel2023.benchmark import (
    DEFAULT_DELAYS,
    _delay_within_stories,
    _encoding_fit,
    _zscore_per_story,
)
from brainscore.metrics.encoding import group_kfold


def _shared_penalty_fit(X_train, Y_train, X_test, stories_train, alpha_grid):
    """The benchmark's fit with a shared penalty: ``(predictions, penalty)``."""
    predictions, chosen = _encoding_fit(alpha_grid)(X_train, Y_train, X_test, stories_train)
    return predictions, chosen.shared[0]

pytestmark = pytest.mark.unit


def _two_stories(n_a=12, n_b=9, n_features=3, seed=0):
    rng = np.random.default_rng(seed)
    stories = np.array(['a'] * n_a + ['b'] * n_b)
    features = rng.normal(size=(n_a + n_b, n_features)).astype(np.float32)
    return features, stories


class TestDelays:
    def test_shape_is_one_block_per_delay(self):
        """Rows are already compacted to those with full history."""
        features, stories = _two_stories()
        delayed, mask = _delay_within_stories(features, stories, (1, 2, 3))
        assert delayed.shape == (mask.sum(), features.shape[1] * 3)
        assert mask.sum() < len(stories)   # the opening rows really are dropped

    def test_delay_shifts_by_the_requested_number_of_rows(self):
        features, stories = _two_stories()
        delayed, mask = _delay_within_stories(features, stories, (2,))
        kept = np.flatnonzero(mask)
        rows_a = np.flatnonzero(stories == 'a')
        # Row `kept[i]` of the output holds the features from two rows earlier.
        wanted = np.searchsorted(kept, rows_a[2:])
        assert np.allclose(delayed[wanted], features[rows_a[:-2]])

    def test_no_feature_crosses_a_story_boundary(self):
        """Story b's rows must never draw on story a's closing rows."""
        features, stories = _two_stories()
        delayed, mask = _delay_within_stories(features, stories, (1, 2, 3, 4))
        kept = np.flatnonzero(mask)
        rows_b = np.flatnonzero(stories == 'b')
        opening = delayed[np.searchsorted(kept, rows_b[4:4 + 3])]
        for row in opening:
            for block in row.reshape(4, -1):
                if block.any():
                    # Any populated block must come from story b itself.
                    assert np.isclose(block, features[rows_b]).all(axis=1).any()

    def test_rows_without_full_history_are_flagged(self):
        features, stories = _two_stories(n_a=12, n_b=9)
        _, has_full_history = _delay_within_stories(
            features, stories, DEFAULT_DELAYS)
        max_delay = max(DEFAULT_DELAYS)
        for story in ('a', 'b'):
            rows = np.flatnonzero(stories == story)
            assert not has_full_history[rows[:max_delay]].any()
            assert has_full_history[rows[max_delay:]].all()

    def test_constant_features_carry_no_signal_after_masking(self):
        """The regression that mattered: story-onset padding must not predict.

        With constant input every retained row of the design matrix has to be
        identical. If it is not, the padding at each story's start is acting as
        an onset marker, and a model with no stimulus information can score
        against the BOLD onset response.
        """
        features = np.ones((30, 4), dtype=np.float32)
        stories = np.array(['a'] * 15 + ['b'] * 15)
        delayed, _ = _delay_within_stories(features, stories, DEFAULT_DELAYS)
        # Every retained row must be identical. Stated as an explicit spread
        # rather than np.ptp, whose `out` handling misbehaves under coverage's
        # tracer and made this assertion fail only when instrumented.
        assert len(delayed) > 0
        spread = delayed.max(axis=0) - delayed.min(axis=0)
        assert float(spread.max()) == 0.0


    def test_compacted_output_matches_the_naive_full_length_build(self):
        """The compacted fill must reproduce what building-then-indexing gave.

        This is the guard on the memory optimization: the wide design matrices
        are built at final size rather than full length and then indexed, and
        that rewrite must not move a single value.
        """
        rng = np.random.default_rng(0)
        stories = np.repeat(['a', 'b', 'c'], 20)
        features = rng.normal(size=(len(stories), 4)).astype(np.float32)
        delays = (1, 2, 3, 4)

        n, p = features.shape
        naive = np.zeros((n, p * len(delays)), dtype=np.float32)
        for story in np.unique(stories):
            rows = np.flatnonzero(stories == story)
            for d_i, delay in enumerate(delays):
                span = slice(d_i * p, (d_i + 1) * p)
                naive[rows[delay:], span] = features[rows][:len(rows) - delay]

        compact, mask = _delay_within_stories(features, stories, delays)
        assert np.array_equal(compact, naive[mask])
        assert len(compact) == int(mask.sum())


class TestZScore:
    def test_each_story_is_standardised_independently(self):
        stories = np.array(['a'] * 10 + ['b'] * 10)
        values = np.concatenate([
            np.linspace(100, 200, 10)[:, None] * np.ones((1, 3)),
            np.linspace(0, 1, 10)[:, None] * np.ones((1, 3)),
        ]).astype(np.float32)
        out = _zscore_per_story(values, stories)
        for story in ('a', 'b'):
            block = out[stories == story]
            assert np.allclose(block.mean(axis=0), 0, atol=1e-5)
            assert np.allclose(block.std(axis=0), 1, atol=1e-5)

    def test_constant_vertex_becomes_zero_not_nan(self):
        stories = np.array(['a'] * 6)
        values = np.ones((6, 2), dtype=np.float32)
        out = _zscore_per_story(values, stories)
        assert np.isfinite(out).all()
        assert np.allclose(out, 0)


class TestStoryFolds:
    def test_no_story_appears_in_both_train_and_test(self):
        stories = np.repeat([f's{i}' for i in range(10)], 7)
        for train_mask, test_mask in group_kfold(stories, n_splits=5):
            assert not (train_mask & test_mask).any()
            overlap = set(stories[train_mask]) & set(stories[test_mask])
            assert not overlap

    def test_every_sample_is_tested_exactly_once(self):
        stories = np.repeat([f's{i}' for i in range(10)], 7)
        counts = np.zeros(len(stories), dtype=int)
        for _, test_mask in group_kfold(stories, n_splits=5):
            counts += test_mask
        assert (counts == 1).all()


class TestGroupedAlphaRidge:
    def test_recovers_a_linear_mapping_with_weak_penalty(self):
        rng = np.random.default_rng(0)
        stories = np.repeat([f's{i}' for i in range(8)], 25)
        X = rng.normal(size=(len(stories), 5))
        W_true = rng.normal(size=(5, 3))
        Y = X @ W_true
        pred, alpha = _shared_penalty_fit(
            X, Y, X, stories, alpha_grid=(1e-6, 1e3))
        assert alpha == 1e-6
        assert np.corrcoef(pred[:, 0], Y[:, 0])[0, 1] > 0.99

    def test_selection_holds_out_whole_stories(self):
        """A penalty must be chosen, and the chosen one must be in the grid."""
        rng = np.random.default_rng(1)
        stories = np.repeat([f's{i}' for i in range(8)], 25)
        X = rng.normal(size=(len(stories), 5))
        Y = rng.normal(size=(len(stories), 3))
        grid = (1e-3, 1.0, 1e3)
        _, alpha = _shared_penalty_fit(X, Y, X, stories, alpha_grid=grid)
        assert alpha in grid


class TestScoringEndToEnd:
    """Drive the whole scoring path on synthetic data.

    The benchmark's __call__ is where the delays, per-story standardisation,
    story-held-out folds and ridge fit are wired together; unit-testing the
    pieces separately leaves that wiring unchecked. A small synthetic assembly
    and a stub subject exercise it without the source pickle or model weights.
    """

    @staticmethod
    def _benchmark(n_stories=6, n_tr=40, n_vertices=8, signal=True, seed=0, constant_vertex=None, **kwargs):
        import pandas as pd
        from brainscore_core.supported_data_standards.brainio.assemblies import NeuroidAssembly
        from brainscore_core.supported_data_standards.brainio.stimuli import StimulusSet
        from brainscore.benchmarks.lebel2023.benchmark import LeBel2023Encoding

        rng = np.random.default_rng(seed)
        stories = np.repeat([f's{i}' for i in range(n_stories)], n_tr)
        n = len(stories)
        ids = [f'{st}_tr{i:03d}' for st, i in
               zip(stories, np.tile(np.arange(n_tr), n_stories))]
        features = rng.normal(size=(n, 5)).astype(np.float32)
        # BOLD is a lagged linear readout of the features when signal=True, so a
        # working pipeline must recover a positive correlation.
        weights = rng.normal(size=(5, n_vertices))
        bold = np.roll(features @ weights, 2, axis=0) if signal else rng.normal(size=(n, n_vertices))
        bold = (bold + rng.normal(scale=0.1, size=bold.shape)) * 100 + 5000  # uncentred, like real BOLD
        if constant_vertex is not None:
            bold[:, constant_vertex] = 5000                  # no variance: no correlation

        stim = StimulusSet(pd.DataFrame({'stimulus_id': ids, 'sentence': ['x'] * n}))
        stim.stimulus_paths = {}
        assembly = NeuroidAssembly(
            bold.astype(np.float32), dims=('presentation', 'neuroid'),
            coords={'stimulus_id': ('presentation', ids),
                    'story_id': ('presentation', stories),
                    'neuroid_id': ('neuroid', [f'v{i}' for i in range(n_vertices)]),
                    'vertex_index': ('neuroid', np.arange(n_vertices))})

        class _Synthetic(LeBel2023Encoding):
            _vertices = n_vertices

            def _tr_table(self):
                return stim

            def _data(self):
                return stim, assembly

            def _model_features(self, subject, stimuli, assembly_):
                return features

        return _Synthetic(identifier='synthetic', n_splits=3, **kwargs)

    def test_scores_above_zero_when_bold_is_driven_by_the_features(self):
        score = self._benchmark(signal=True)(subject=None)
        assert float(score) > 0.1

    def test_scores_near_zero_when_bold_is_unrelated(self):
        score = self._benchmark(signal=False, seed=3)(subject=None)
        assert abs(float(score)) < 0.15

    def test_score_carries_the_documented_attrs(self):
        score = self._benchmark()(subject=None)
        for key in ('raw', 'unit_scores', 'unit_rule', 'mean_r', 'n_targets', 'alphas', 'ceiling',
                    'normalized', 'metric', 'benchmark_version', 'error'):
            assert key in score.attrs, key
        assert len(score.attrs['alphas']) == 3          # one per fold
        assert score.attrs['n_targets'] == 8

    def test_reported_value_is_the_median_of_the_per_vertex_correlations(self):
        score = self._benchmark()(subject=None)
        assert np.isclose(float(score), np.median(score.attrs['unit_scores']['r'].values))
        assert region_score(score) == float(score)          # the number from the table, to the bit
        assert float(score.attrs['raw']) == float(score)
        assert score.attrs['normalized'] is False
        assert score.attrs['ceiling'].attrs['status'] == 'not_estimated'

    def test_a_vertex_without_a_correlation_keeps_its_place_as_nan(self):
        """The table of the units is in target order: a constant vertex stays NaN in its place and does not
        count, and the median, mean and error use the other vertices."""
        score = self._benchmark(constant_vertex=3)(subject=None)
        table = score.attrs['unit_scores']
        r = table['r'].values[0]
        assert r.shape == (8,) and np.isnan(r[3]) and np.isfinite(np.delete(r, 3)).all()
        assert list(table['counted'].values[0]) == [True] * 3 + [False] + [True] * 4
        assert region_score(score) == float(score)
        finite = np.delete(r, 3)
        assert float(score) == np.median(finite) and score.attrs['mean_r'] == np.mean(finite)
        assert score.attrs['error'] == np.std(finite) / np.sqrt(7)
        assert score.attrs['n_vertices_scored'] == 7

    def test_max_targets_subsamples_and_records_the_index(self):
        score = self._benchmark(n_vertices=8, max_targets=4)(subject=None)
        assert score.attrs['n_targets'] == 4
        index = score.attrs['unit_scores']['index'].values
        assert len(index) == 4 and list(index) == sorted(index) and index.max() < 8

    def test_feature_rows_are_matched_by_stimulus_id_not_position(self):
        """Extraction may reorder or cache rows, so alignment must be by id."""
        from brainscore.benchmarks.lebel2023.benchmark import LeBel2023Encoding
        benchmark = self._benchmark()
        stim, assembly = benchmark._data()
        n = len(assembly['stimulus_id'])

        class _Predictions:
            def __init__(self, order):
                self._order = order
                self.values = np.arange(n * 2, dtype=np.float32).reshape(n, 2)[order]
            def __getitem__(self, key):
                assert key == 'stimulus_id'
                ids = np.asarray(assembly['stimulus_id'].values)[self._order]
                return type('C', (), {'values': ids})()

        shuffled = np.random.default_rng(0).permutation(n)
        aligned = LeBel2023Encoding._align_features(
            benchmark, _Predictions(shuffled), assembly)
        expected = np.arange(n * 2, dtype=np.float32).reshape(n, 2)
        assert np.array_equal(aligned, expected)

    def test_missing_features_raise_rather_than_silently_misalign(self):
        from brainscore.benchmarks.lebel2023.benchmark import LeBel2023Encoding
        benchmark = self._benchmark()
        _, assembly = benchmark._data()

        class _Short:
            values = np.zeros((2, 2), dtype=np.float32)
            def __getitem__(self, key):
                return type('C', (), {'values': np.array(['nope_a', 'nope_b'])})()

        with pytest.raises(ValueError, match='no features'):
            LeBel2023Encoding._align_features(benchmark, _Short(), assembly)


class TestWideFeaturePath:
    """The dual branch is what large models take; it must be exercised too.

    A 27B model contributes 5120 features per delay, far more than there are
    training rows, so ``_shared_penalty_fit`` takes its dual branch. The other
    scoring tests use narrow features and never reach it.
    """

    def test_dual_branch_scores_the_same_signal_as_the_primal_branch(self):
        rng = np.random.default_rng(0)
        stories = np.repeat([f's{i}' for i in range(6)], 12)
        n = len(stories)
        # p > n after delays, forcing the dual form
        X = rng.normal(size=(n, 200))
        Y = X[:, :4] @ rng.normal(size=(4, 3)) + rng.normal(scale=0.01, size=(n, 3))
        pred, alpha = _shared_penalty_fit(X, Y, X, stories, alpha_grid=(1e-3, 1.0, 1e3))
        assert X.shape[1] > (~np.isin(stories, np.unique(stories)[:1])).sum() // 2
        assert alpha in (1e-3, 1.0, 1e3)
        assert np.corrcoef(pred[:, 0], Y[:, 0])[0, 1] > 0.5


def _text_stimuli(ids):
    import pandas as pd
    from brainscore_core.supported_data_standards.brainio.stimuli import StimulusSet
    stimuli = StimulusSet(pd.DataFrame({
        'stimulus_id': list(ids), 'sentence': [f'words {i}' for i in ids]}))
    stimuli.identifier = 'lebel-seam'
    return stimuli


class _ParticipateOnlyListener(Subject):
    """Answers a neural:language_system request through participate only.

    It reads every sentence the session sends and returns one feature row
    per sentence, in reverse order, so alignment by stimulus_id is exercised.
    """
    identifier = 'participate-only-listener'
    in_channels = {'text'}
    out_channels = {'neural:language_system'}

    def __init__(self, width=3):
        self.width, self.sessions, self.seen = width, [], []

    def participate(self, session):
        from brainscore_core.streaming import StreamEvent
        from brainscore_core.supported_data_standards.brainio.assemblies import (
            NeuroidAssembly)
        self.sessions.append(tuple(session.outputs))
        ids = []
        while (event := session.next_input()) is not None:
            self.seen.append(event.payload)
            ids.append(event.meta['stimulus_id'])
        ids = ids[::-1]
        values = np.array([[float(i[1:])] * self.width for i in ids], dtype=np.float32)
        session.respond(StreamEvent('neural:language_system', NeuroidAssembly(
            values, dims=['presentation', 'neuroid'],
            # Two coords per dim keep stimulus_id readable on this xarray.
            coords={'stimulus_id': ('presentation', ids),
                    'order': ('presentation', list(range(len(ids)))),
                    'neuroid_id': ('neuroid', list(range(self.width))),
                    'layer': ('neuroid', ['fixture'] * self.width)}), None, {}))


class TestModelFeaturesSeam:
    def test_default_path_runs_a_participate_only_subject(self):
        """The default _model_features reads features through participate only."""
        from brainscore.benchmarks.lebel2023.benchmark import LeBel2023Encoding

        ids = [f'i{i}' for i in range(4)]

        class _Assembly:
            def __getitem__(self, key):
                assert key == 'stimulus_id'
                return type('C', (), {'values': np.array(ids)})()

        subject = _ParticipateOnlyListener()
        assert not hasattr(subject, 'process')
        assert not hasattr(subject, 'start_recording')
        benchmark = LeBel2023Encoding(identifier='seam')
        out = benchmark._model_features(subject, _text_stimuli(ids), _Assembly())

        assert subject.sessions == [('neural:language_system',)]
        assert subject.seen == [f'words {i}' for i in ids]
        expected = np.repeat(np.arange(4, dtype=np.float32)[:, None], 3, axis=1)
        assert np.array_equal(out, expected)


def test_a_value_that_is_not_a_number_is_an_error_of_the_run_not_a_score():
    """A NaN in the response stops the run before the delays and the fit (Contract Rule 6.2)."""
    import brainscore
    from brainscore_core.supported_data_standards.brainio.assemblies import NeuroidAssembly
    from brainscore.benchmarks.lebel2023.benchmark import LeBel2023Encoding

    ids = [f'i{i}' for i in range(60)]
    assembly = NeuroidAssembly(
        np.random.default_rng(0).normal(size=(60, 4)), dims=('presentation', 'neuroid'),
        coords={'stimulus_id': ('presentation', ids),
                'story_id': ('presentation', np.repeat([f's{i}' for i in range(6)], 10)),
                'neuroid_id': ('neuroid', [f'v{i}' for i in range(4)])})

    class Synthetic(LeBel2023Encoding):
        def _data(self):
            return _text_stimuli(ids), assembly

    class Spoiled(_ParticipateOnlyListener):
        def participate(self, session):
            respond = session.respond

            def spoil(event):           # one unit of one stimulus
                event.payload.values[2, 1] = np.nan
                respond(event)
            session.respond = spoil
            super().participate(session)

    with pytest.raises(ValueError) as error:
        brainscore.score(Spoiled(), Synthetic(identifier='synthetic', n_splits=3), check_mem=False)
    message = str(error.value)
    assert 'participate-only-listener: the response on neural:language_system' in message
    assert 'holds 1 values that are not numbers' in message and "['fixture']" in message


class TestRegistration:
    def test_all_variants_are_registered(self):
        from brainscore import benchmark_registry
        for identifier in ('LeBel2023-UTS03-encoding',
                           'LeBel2023-UTS03-encoding-smoke',
                           'LeBel2023-UTS03-encoding-contextwindow'):
            assert identifier in benchmark_registry, identifier

    def test_smoke_variant_subsamples_targets(self):
        from brainscore import benchmark_registry
        smoke = benchmark_registry['LeBel2023-UTS03-encoding-smoke']()
        full = benchmark_registry['LeBel2023-UTS03-encoding']()
        assert smoke._max_targets == 2000
        assert full._max_targets is None

    def test_default_reads_words_and_resamples(self):
        """The default must be the word-level path, not the per-TR one.

        Collapsing each TR to its last token discards ~6 words per sample and
        costs about 20% of the score, so which path is default is the whole
        point of the variant split.
        """
        from brainscore import benchmark_registry
        from brainscore.benchmarks.lebel2023.benchmark import (
            LeBel2023Encoding, LeBel2023EncodingWordLevel)
        default = benchmark_registry['LeBel2023-UTS03-encoding']()
        assert isinstance(default, LeBel2023EncodingWordLevel)
        assert default._pooling == 'lanczos'

        retained = benchmark_registry['LeBel2023-UTS03-encoding-contextwindow']()
        assert isinstance(retained, LeBel2023Encoding)
        assert not isinstance(retained, LeBel2023EncodingWordLevel)

    def test_each_class_has_the_identifier_of_its_own_variant_by_default(self):
        from brainscore import benchmark_registry
        from brainscore.benchmarks.lebel2023.benchmark import LeBel2023Encoding, LeBel2023EncodingWordLevel
        for cls, identifier in ((LeBel2023Encoding, 'LeBel2023-UTS03-encoding-contextwindow'),
                                (LeBel2023EncodingWordLevel, 'LeBel2023-UTS03-encoding')):
            assert cls().identifier == identifier and type(benchmark_registry[identifier]()) is cls

    def test_pooling_choices_are_validated(self):
        from brainscore.benchmarks.lebel2023.benchmark import LeBel2023EncodingWordLevel
        with pytest.raises(ValueError, match='pooling must be one of'):
            LeBel2023EncodingWordLevel(pooling='nearest')


class TestPoolPredictionsSeam:
    """Pooling must be reachable without re-extracting.

    A depth sweep records every layer in one pass — an hour of forward passes
    for Qwen3.6-27B — and then scores each layer from that shared recording.
    That only works if resampling word-time features onto the fMRI grid is
    callable on predictions the benchmark did not fetch itself.
    """

    @staticmethod
    def _stub(benchmark):
        import pandas as pd
        words = pd.DataFrame({
            'stimulus_id': ['a0', 'a1', 'b0', 'b1'],
            'story_id': ['a', 'a', 'b', 'b'],
            'word_time_sec': [0.5, 1.5, 0.5, 1.5],
        })
        assembly = {'story_id': type('C', (), {'values': np.array(['a', 'b'])})()}

        class _Assembly:
            def __getitem__(self, key):
                return assembly[key]

        tr_times = {'a': np.array([2.0]), 'b': np.array([2.0])}
        benchmark._word_cached = (words, None, tr_times)
        return words, _Assembly()

    def _predictions(self, ids, values):
        class _Predictions:
            def __init__(self):
                self.values = values
            def __getitem__(self, key):
                assert key == 'stimulus_id'
                return type('C', (), {'values': np.asarray(ids)})()
        return _Predictions()

    def test_pools_predictions_it_did_not_fetch(self):
        from brainscore.benchmarks.lebel2023.benchmark import LeBel2023EncodingWordLevel
        benchmark = LeBel2023EncodingWordLevel(pooling='last', identifier='seam')
        _, assembly = self._stub(benchmark)
        values = np.array([[1.], [2.], [3.], [4.]], dtype=np.float32)
        out = benchmark._pool_predictions(
            self._predictions(['a0', 'a1', 'b0', 'b1'], values), assembly)
        # one row per TR; 'last' takes the final word before each story's TR
        assert out.shape == (2, 1)
        assert out[0, 0] == 2. and out[1, 0] == 4.

    def test_pooling_reorders_by_stimulus_id(self):
        """A sweep slices a shared recording, so row order is not guaranteed."""
        from brainscore.benchmarks.lebel2023.benchmark import LeBel2023EncodingWordLevel
        benchmark = LeBel2023EncodingWordLevel(pooling='last', identifier='seam')
        _, assembly = self._stub(benchmark)
        shuffled = np.array([[4.], [1.], [3.], [2.]], dtype=np.float32)
        out = benchmark._pool_predictions(
            self._predictions(['b1', 'a0', 'b0', 'a1'], shuffled), assembly)
        assert out[0, 0] == 2. and out[1, 0] == 4.

    def test_model_features_routes_through_the_seam(self):
        """Overriding pooling alone must change what _model_features returns."""
        from brainscore.benchmarks.lebel2023.benchmark import LeBel2023EncodingWordLevel

        class _Subclass(LeBel2023EncodingWordLevel):
            def _pool_predictions(self, predictions, assembly):
                return 'pooled'

        benchmark = _Subclass(identifier='seam')
        words, assembly = self._stub(benchmark)
        words = _text_stimuli(list(words['stimulus_id']))
        benchmark._word_cached = (words,) + benchmark._word_cached[1:]

        subject = _ParticipateOnlyListener()
        assert benchmark._model_features(subject, 'STIM', assembly) == 'pooled'
        # The word rows, not the per-TR set passed in, reach the subject.
        assert subject.seen == [f'words {i}' for i in words['stimulus_id']]


class TestDeclarations:
    """Contract Rules 5.1, 5.2, 5.12: what it sends, asks for, and how trials relate."""

    @pytest.mark.parametrize('identifier', [
        'LeBel2023-UTS03-encoding', 'LeBel2023-UTS03-encoding-smoke',
        'LeBel2023-UTS03-encoding-contextwindow', 'LeBel2023-UTS03-encoding-languagemask'])
    def test_every_variant_declares_text_in_and_the_language_system_out(self, identifier):
        from brainscore import load_benchmark
        from tests.benchmark_declarations import assert_declares, assert_preflight
        benchmark = load_benchmark(identifier)
        assert_declares(benchmark, {'text'}, {'neural:language_system'})
        assert_preflight(benchmark)

    def test_the_requested_region_follows_the_region_argument(self):
        from brainscore.benchmarks.lebel2023.benchmark import LeBel2023Encoding
        assert LeBel2023Encoding(region='A1').requested_output_channels == {'neural:A1'}

    def test_a_whole_score_comes_from_a_participate_only_subject(self):
        import pandas as pd
        from brainscore_core.supported_data_standards.brainio.assemblies import NeuroidAssembly
        from brainscore_core.supported_data_standards.brainio.stimuli import StimulusSet
        from brainscore_core.streaming import StreamEvent
        from brainscore.benchmarks.lebel2023.benchmark import LeBel2023Encoding

        rng = np.random.default_rng(0)
        stories = np.repeat([f's{i}' for i in range(6)], 40)
        ids = [f'{story}_tr{i:03d}' for story, i in zip(stories, np.tile(np.arange(40), 6))]
        stimuli = StimulusSet(pd.DataFrame({'stimulus_id': ids, 'sentence': ['x'] * len(ids)}))
        stimuli.stimulus_paths = {}
        assembly = NeuroidAssembly(
            rng.normal(size=(len(ids), 4)).astype(np.float32), dims=('presentation', 'neuroid'),
            coords={'stimulus_id': ('presentation', ids), 'story_id': ('presentation', stories),
                    'neuroid_id': ('neuroid', [f'v{i}' for i in range(4)]),
                    'vertex_index': ('neuroid', np.arange(4))})

        class Listener(_ParticipateOnlyListener):
            def participate(self, session):
                self.sessions.append(tuple(session.outputs))
                sent = []
                while (event := session.next_input()) is not None:
                    sent.append(event.meta['stimulus_id'])
                values = np.stack([np.random.default_rng(sum(map(ord, i))).normal(size=3)
                                   for i in sent]).astype(np.float32)
                session.respond(StreamEvent('neural:language_system', NeuroidAssembly(
                    values, dims=['presentation', 'neuroid'],
                    coords={'stimulus_id': ('presentation', sent),
                            'order': ('presentation', list(range(len(sent)))),
                            'neuroid_id': ('neuroid', list(range(3))),
                            'layer': ('neuroid', ['fixture'] * 3)}), None, {}))

        class Synthetic(LeBel2023Encoding):
            def _data(self):
                return stimuli, assembly

        subject = Listener()
        score = Synthetic(identifier='synthetic', n_splits=3)(subject)
        assert np.isfinite(float(score))
        assert subject.sessions == [('neural:language_system',)]


@pytest.mark.parametrize('max_targets, targets', [(None, 20484), (2000, 2000)])
def test_the_word_level_plan_reads_the_stimulus_tables_not_the_responses(max_targets, targets):
    """Rows shown: the words; fit rows: the TRs past the longest delay in each story; targets: the vertices."""
    import pandas as pd
    from brainscore_core.supported_data_standards.brainio.stimuli import StimulusSet
    from brainscore.benchmarks.lebel2023.benchmark import LeBel2023EncodingWordLevel
    trs = StimulusSet(pd.DataFrame({'stimulus_id': [f's{s}_tr{i:04d}' for s in range(3) for i in range(10)]}))
    words = StimulusSet(pd.DataFrame({'stimulus_id': [f'w{i}' for i in range(70)], 'sentence': ['x'] * 70}))
    benchmark = LeBel2023EncodingWordLevel(identifier='synthetic', max_targets=max_targets)
    benchmark._trs, benchmark._words = trs, words      # the two small tables; the responses are never read
    plan = benchmark.execution_plan
    assert plan.n_extraction_presentations == 70 and len(plan.probe_stimuli) == 1
    assert plan.metric_observations == 3 * (10 - max(DEFAULT_DELAYS))
    assert plan.n_targets == targets and plan.data_bytes == 2 * 30 * 20484 * 4
