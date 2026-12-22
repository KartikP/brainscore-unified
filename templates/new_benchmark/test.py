"""Tests are the spec. A benchmark should: register + load by benchmark identifier, expose
identifier/ceiling/version, and produce a Score from a subject.

These run offline against a tiny dummy subject, so the wiring is exercised without
weights or data. Once your benchmark loads real measurements, enable the slow test at
the bottom. Adapt freely.
"""
import os

# Set BEFORE anything imports brainscore. The composition test below runs a real model,
# whose feature extraction otherwise writes to ~/.result_caching — and a template test
# has no business depending on the state of the user's home directory (it can be
# missing, read-only, or a symlink to an unmounted drive).
os.environ.setdefault('RESULTCACHING_DISABLE', '1')

import numpy as np
import pytest

from brainscore_core.contract import Subject
from brainscore_core.supported_data_standards.brainio.assemblies import NeuroidAssembly
from brainscore_core.streaming import StreamEvent


class DummySubject(Subject):
    """The smallest subject this benchmark can score: it implements only participate.

    A benchmark reaches a subject through a session (`neural_response` builds one and
    calls `subject.participate(session)`), so this is enough to exercise one. No
    start_recording, no process: if your benchmark needs more from a subject than
    this, that is worth knowing early, because every subject will have to provide it.
    """

    identifier = 'dummy-subject'
    in_channels = {'vision:image'}
    out_channels = {'neural:IT'}

    def __init__(self, n_neuroids=16, seed=0):
        self.n_neuroids, self.seed = n_neuroids, seed
        self.requested = None

    def participate(self, session):
        self.requested = tuple(session.outputs)
        rng = np.random.RandomState(self.seed)
        # One input event per stimulus; answer each with a one-stimulus response.
        while (event := session.next_input()) is not None:
            response = NeuroidAssembly(
                rng.randn(1, self.n_neuroids),
                coords={
                    # which stimulus this row answers (two coords per axis, so
                    # metrics can index them)
                    'stimulus_id': ('presentation', [event.meta['stimulus_id']]),
                    'stimulus_index': ('presentation', [event.meta['stimulus_index']]),
                    # which recorded unit each column is
                    'neuroid_id': ('neuroid', [f'IT.{unit}' for unit in range(self.n_neuroids)]),
                    'region': ('neuroid', ['IT'] * self.n_neuroids),
                },
                dims=['presentation', 'neuroid'],
            )
            session.respond(StreamEvent(
                channel='neural:IT',
                payload=response,
                t_ms=event.t_ms,
                meta=dict(event.meta),
            ))


def test_registered_and_loads():
    import brainscore
    assert 'your-benchmark' in brainscore.benchmark_registry
    bench = brainscore.load_benchmark('your-benchmark')
    assert bench.identifier == 'your-benchmark'
    assert bench.ceiling is not None
    assert bench.version >= 1


def test_the_ceiling_and_the_target_come_from_the_repetitions():
    """The ceiling is a reliability of the trials; the metric sees one row for each stimulus."""
    import brainscore
    bench = brainscore.load_benchmark('your-benchmark')
    assert 0 < float(bench.ceiling) <= 1, f'a reliability is between 0 and 1, got {float(bench.ceiling)}'
    assert sorted(bench._assembly['stimulus_id'].values) == sorted(bench.stimulus_set['stimulus_id'])


def test_scores_a_candidate():
    import brainscore
    bench = brainscore.load_benchmark('your-benchmark')
    score = bench(DummySubject())
    assert np.isfinite(float(score)), 'benchmark returned a non-finite score'
    assert 'raw' in score.attrs and 'ceiling' in score.attrs, \
        'report the unceiled value and the ceiling used, so the number stays interpretable'
    r = float(score.attrs['raw'])
    assert float(score) == pytest.approx(abs(r) * r / float(bench.ceiling))


def test_declares_inputs_outputs_and_protocol():
    """What the benchmark sends, asks for, and how its trials relate."""
    import brainscore
    bench = brainscore.load_benchmark('your-benchmark')
    from brainscore_core.compatibility import benchmark_required_input_channels
    assert benchmark_required_input_channels(bench) == {'vision:image'}    # read from its stimulus_set
    assert set(bench.requested_output_channels) == {'neural:IT'}
    assert bench.trial_memory == 'none'


def test_preflight_accepts_a_match_and_refuses_a_missing_input_or_output():
    import brainscore
    from brainscore_core.compatibility import CompatibilityError, check_compatibility
    bench = brainscore.load_benchmark('your-benchmark')
    assert check_compatibility(DummySubject(), bench).kind == 'full'

    class NoVision(DummySubject):
        in_channels = {'text'}

    class NoIT(DummySubject):
        out_channels = {'neural:V4'}

    with pytest.raises(CompatibilityError, match='takes in none of the inputs'):
        check_compatibility(NoVision(), bench)
    with pytest.raises(CompatibilityError, match='cannot produce output channels'):
        check_compatibility(NoIT(), bench)


def test_asks_the_candidate_for_its_region():
    """The session must tell the subject which response to produce."""
    import brainscore
    subject = DummySubject()
    brainscore.load_benchmark('your-benchmark')(subject)
    assert subject.requested == ('neural:IT',), \
        'the session did not request the region this benchmark scores'


def test_composes_with_a_real_model():
    """The obvious first thing a newcomer tries: score a model on MY benchmark.

    Regression test. This combination used to fail three separate ways — stimulus paths
    pointing at files that did not exist, a metric requiring matching unit counts, and a
    prediction missing the coord the CV splitter stratifies on. Every one of them failed
    only for a REAL subject, so the other template tests stayed green throughout.
    'pixels' is registered in every checkout and install: no weights, no download.
    """
    import brainscore
    bench = brainscore.load_benchmark('your-benchmark')
    score = bench(brainscore.load_model('pixels'))
    assert np.isfinite(float(score))
    # Pixels against random targets: near zero, either sign. The point is that it RUNS
    # end to end, not that the number means anything.
    assert abs(float(score)) < 0.9, f'implausible score {float(score)} for pixels vs random targets'


@pytest.mark.slow
def test_scores_a_real_model():
    """TODO: enable once your benchmark loads real data.

    Point it at a small registered model and assert the score lands in a plausible
    range (0 to ~1.2 once ceiled).
    """
    pytest.skip('enable when real data and a registered model are available')
