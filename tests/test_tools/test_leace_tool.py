"""LEACE is checked against saved output of its reference implementation, offline and in a subject."""
from contextlib import contextmanager
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import torch

from brainscore.experiments import Experiment, SessionProtocol, TorchInstrumentation
from brainscore.run_record import RunRecord
from brainscore import load_tool
from brainscore.tools import attach_tools
from brainscore_core.events import Selection
from brainscore_core.streaming import Session, StreamEvent
from brainscore_core.supported_data_standards.brainio.assemblies import NeuroidAssembly
from tests.test_tools.test_ablation_tool_loader import FixtureSubject

pytestmark = pytest.mark.unit

# Made one time with LeaceEraser.fit of concept-erasure 0.2.4 on torch 2.6.0 (float64, affine=True), on the
# rows of examples(case). held_out_output is its output for held_out(case). The library is right for the
# one-unit case of the file (each output is the mean), but its shrinkage fails for some other one-unit data.
REFERENCE = json.loads(Path(__file__).with_name('leace_reference.json').read_text())
# Here svd_tol removes a singular value that carries label information, so some of it stays by design.
PARTIAL = 'removed-singular-value'
# The one stated difference from the library 0.2.4: its shrinkage factor is negative here, and the fit limits it to 0.
LIMITED = 'small-correlation'


def activity(values, units=None):
    values = np.asarray(values)
    units = list(range(values.shape[-1])) if units is None else list(units)
    return NeuroidAssembly(values, dims=('presentation', 'neuroid'), coords={
        'stimulus_id': ('presentation', [f'item-{i}' for i in range(len(values))]),
        'stimulus_number': ('presentation', list(range(len(values)))),
        'unit_index': ('neuroid', units), 'layer': ('neuroid', ['population'] * len(units)),
    })


def discovery(classes=2, dependent_units=False):
    rng = np.random.RandomState(31)
    indices = rng.randint(classes, size=120)
    values = rng.normal(size=(120, 4))
    values[:, :classes] += np.eye(classes)[indices] * 3
    if dependent_units:
        values[:, 3] = values[:, 0] + values[:, 1]      # the covariance is not of full rank
    labels = np.asarray([f'class-{i}' for i in indices])
    return activity(values), labels


def fitted(**configuration):
    features, labels = discovery()
    return load_tool('leace', target='population', **configuration).fit(
        features, labels, provenance={'checkpoint': 'fixture-v1', 'split': 'discovery'})


def corners(units, repeats):
    """All combinations of -1 and 1, repeated: the units have no correlation and equal variance."""
    return np.tile(np.stack(np.meshgrid(*[[-1., 1.]] * units), -1).reshape(-1, units), (repeats, 1))


def examples(case):
    """The fitting activity and labels of one reference case."""
    reference = REFERENCE[case]
    if case == LIMITED:     # almost isotropic, but not equal: the shrinkage formula applies
        values = corners(4, 64) / 4
        values[:, 1] += 2. ** -43 * values[:, 0]        # exact in float64
        return activity(values), np.where(values[:, 0] > 0, 'class-1', 'class-0')
    if 'fitting_activity' in reference:
        values = np.asarray(reference['fitting_activity'])
        return activity(values), np.asarray(['class-0', 'class-1'] * (len(values) // 2))
    return discovery(reference['classes'], reference['dependent_units'])


def held_out(case='2-classes'):
    if 'held_out' in REFERENCE[case]:
        return activity(REFERENCE[case]['held_out'])
    return activity(np.random.RandomState(8).normal(size=(17, 4)))


def label_covariance(values, labels):
    one_hot = (np.asarray(labels)[:, None] == np.unique(labels)).astype(float)
    return (values - values.mean(0)).T @ (one_hot - one_hot.mean(0)) / (len(values) - 1)


def fitted_case(case, **changes):
    """The fitting activity and labels of one reference case, and the tool fitted on them."""
    features, labels = examples(case)
    settings = {**REFERENCE[case]['settings'], **changes}
    return features, labels, load_tool('leace', target='population', **settings).fit(features, labels)


def reference_map(dtype=torch.float64):
    """The map of the reference implementation for discovery() and the default settings, as a function of a tensor."""
    left, right, bias = (torch.tensor(REFERENCE['2-classes'][key], dtype=torch.float64).to(dtype)
                         for key in ('proj_left', 'proj_right', 'bias'))
    return lambda x: x - ((x - bias) @ right.mH) @ left.mH


def parameters(tool, path):
    tool.save(path)
    return json.loads(path.read_text())['payload']['parameters']


@pytest.mark.parametrize('case', REFERENCE)
def test_held_out_transform_matches_reference_without_refitting(case):
    features, labels = examples(case)
    learner = load_tool('leace', target='population', **REFERENCE[case]['settings'])
    eraser = learner.fit(features, labels)
    unseen = held_out(case)
    transformed = eraser.transform(unseen)
    assert not learner.fitted and eraser.fitted
    assert isinstance(transformed, NeuroidAssembly)
    if case == LIMITED:
        assert 1e-9 < np.abs(transformed.values - REFERENCE[case]['held_out_output']).max() < 1e-3
    else:
        np.testing.assert_allclose(transformed.values, REFERENCE[case]['held_out_output'], rtol=1e-9, atol=1e-9)
    np.testing.assert_array_equal(transformed['stimulus_id'].values, unseen['stimulus_id'].values)
    np.testing.assert_array_equal(unseen.values, held_out(case).values)


@pytest.mark.parametrize('case', REFERENCE)
def test_erased_fitting_activity_has_no_covariance_with_the_labels(case):
    features, labels, eraser = fitted_case(case)
    before = label_covariance(features.values, labels)
    after = label_covariance(eraser.transform(features).values, labels)
    assert np.abs(before).max() > 0.1
    if case == PARTIAL:
        assert 1e-3 < np.linalg.norm(after) < np.linalg.norm(before)
    else:
        np.testing.assert_allclose(after, 0, atol=1e-12)


@pytest.mark.parametrize('case', REFERENCE)
def test_the_fit_never_increases_the_covariance_trace(case, tmp_path):
    """So constrain_cov_trace has nothing to limit: on and off give the same map."""
    from brainscore.tools._leace_fit import _shrunk
    features, _, limited = fitted_case(case, constrain_cov_trace=True)
    _, _, free = fitted_case(case, constrain_cov_trace=False)
    one, other = parameters(limited, tmp_path / 'limited.json'), parameters(free, tmp_path / 'free.json')
    assert one['settings']['constrain_cov_trace'] is True and other['settings']['constrain_cov_trace'] is False
    for key in ('proj_left', 'proj_right', 'bias'):
        np.testing.assert_array_equal(one[key], other[key])
    n = len(features)
    covariance = np.atleast_2d(np.cov(features.values.T))
    if REFERENCE[case]['settings']['shrinkage']:
        covariance = _shrunk(covariance * (n - 1) / n, n)       # the covariance that the fit used
    projection = np.eye(len(covariance)) - np.asarray(one['proj_left']) @ np.asarray(one['proj_right'])
    assert np.trace(projection @ covariance @ projection.T) <= np.trace(covariance) * (1 + 1e-12)


@pytest.mark.parametrize('classes', [2, 3])
def test_one_unit_is_erased_for_each_seed(classes):
    """The covariance of one unit equals the target of the shrinkage, so there is nothing to shrink."""
    labels = np.asarray([f'class-{i % classes}' for i in range(100)])
    for seed in range(50):
        values = np.random.RandomState(seed).normal(size=(100, 1)) + 3 * (labels == 'class-0')[:, None]
        eraser = load_tool('leace', target='population').fit(activity(values), labels)
        assert np.abs(label_covariance(values, labels)).max() > 0.1
        np.testing.assert_allclose(label_covariance(eraser.transform(activity(values)).values, labels), 0,
                                   atol=1e-12, err_msg=f'seed {seed}')


@pytest.mark.parametrize('units', [2, 3])
@pytest.mark.parametrize('scale', [3., 10.])
def test_units_with_an_exactly_isotropic_covariance_are_erased(units, scale):
    """Whole numbers, so the covariance equals scale ** 2 times the identity without rounding."""
    values = corners(units, 4) * scale
    labels = np.where(values[:, 0] > 0, 'high', 'low')
    eraser = load_tool('leace', target='population').fit(activity(values), labels)
    np.testing.assert_allclose(label_covariance(eraser.transform(activity(values)).values, labels), 0, atol=1e-12)


def isotropic_target(covariance):
    return np.eye(len(covariance)) * np.trace(covariance) / len(covariance)


def test_a_negative_shrinkage_factor_gives_the_isotropic_target():
    from brainscore.tools._leace_fit import _shrunk
    values = examples(LIMITED)[0].values
    covariance = np.cov(values.T, bias=True)
    target = isotropic_target(covariance)
    assert not np.array_equal(covariance, target)
    np.testing.assert_allclose(_shrunk(covariance, len(values)), target, rtol=1e-14, atol=0)


def random_units(seed):
    """Two units of equal variance with a weak label signal."""
    labels = np.asarray(['class-0', 'class-1'] * 50)
    values = np.random.RandomState(seed).normal(size=(100, 2))
    values[:, 0] += .1 * (labels == 'class-0')
    return values, labels


def whitened_units(rows, units, scale):
    """Orthogonal columns of equal variance: the covariance is isotropic except for rounding."""
    def data(seed):
        values = np.random.RandomState(seed).normal(size=(rows, units))
        values = np.linalg.qr(values - values.mean(0))[0] * np.sqrt(rows) * scale
        return values, np.asarray([f'class-{i % 2}' for i in range(rows)])
    return data


# Without the limits, label information stays in 14 of 1000 random fits and in 144, 150 and 150 of 150 whitened fits.
# With the lower limit alone it stays in 33, 81 and 67 of the whitened fits.
@pytest.mark.parametrize('data,seeds,at_target', [
    pytest.param(random_units, 1000, 600, id='random'),     # the factor is negative before the limit in 626 fits
    pytest.param(whitened_units(8, 5, 1.), 150, 1, id='whitened-5-units'),
    pytest.param(whitened_units(23, 20, 3.), 150, 1, id='whitened-20-units'),
    pytest.param(whitened_units(101, 50, 3.), 150, 1, id='whitened-50-units')])
def test_units_with_an_almost_isotropic_covariance_are_erased(data, seeds, at_target):
    from brainscore.tools._leace_fit import _shrunk
    limited = 0
    for seed in range(seeds):
        values, labels = data(seed)
        covariance = np.cov(values.T, bias=True)
        shrunk = _shrunk(covariance, len(values))
        assert np.linalg.eigvalsh(shrunk)[0] >= -1e-12 * np.trace(covariance), f'seed {seed}'
        limited += np.allclose(shrunk, isotropic_target(covariance), rtol=1e-14, atol=0)
        # The default svd_tol of 0.01 removes a weak label direction by design; this test is about the shrinkage.
        eraser = load_tool('leace', target='population', svd_tol=1e-12).fit(activity(values), labels)
        after = label_covariance(eraser.transform(activity(values)).values, labels)
        assert np.abs(after).max() < 1e-10 * np.abs(values).max(), f'seed {seed}'
    assert limited >= at_target


def test_float32_activity_is_fitted_in_float64(tmp_path):
    features, labels = discovery()
    single = activity(features.values.astype(np.float32))
    eraser = load_tool('leace', target='population').fit(single, labels)
    double = load_tool('leace', target='population').fit(activity(single.values.astype(np.float64)), labels)
    assert parameters(eraser, tmp_path / 'single.json') == parameters(double, tmp_path / 'double.json')
    assert eraser.provenance['fitting_dtype'] == 'float64'
    one_hot = (labels[:, None] == np.unique(labels)).astype(float)
    erased = eraser.transform(activity(single.values.astype(np.float64))).values
    np.testing.assert_allclose((erased - erased.mean(0)).T @ (one_hot - one_hot.mean(0)), 0, atol=1e-10)


def test_a_missing_value_in_the_fitting_activity_is_an_error():
    features, labels = discovery()
    values = features.values.copy()
    values[3, 1] = np.nan
    with pytest.raises(ValueError, match='finite'):
        load_tool('leace', target='population').fit(activity(values), labels)


def test_the_fit_record_states_the_numpy_version():
    assert fitted().provenance['numpy_version'] == np.__version__


def test_the_fit_loads_no_tensor_library():
    script = '''
import sys
import numpy as np
from brainscore import load_tool
from brainscore_core.supported_data_standards.brainio.assemblies import NeuroidAssembly
values = np.random.RandomState(0).normal(size=(20, 3))
labels = ['a', 'b'] * 10
activity = NeuroidAssembly(values, dims=('presentation', 'neuroid'), coords={
    'stimulus_id': ('presentation', [str(i) for i in range(20)]), 'stimulus_number': ('presentation', list(range(20))),
    'layer': ('neuroid', ['population'] * 3), 'unit_index': ('neuroid', [0, 1, 2])})
assert load_tool('leace', target='population').fit(activity, labels).fitted
assert not ({'torch', 'transformers', 'sklearn'} & set(sys.modules))
'''
    result = subprocess.run([sys.executable, '-c', script], capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stdout + result.stderr


def test_strict_sample_erasure_removes_fitting_cross_covariance():
    features, labels = discovery()
    eraser = load_tool('leace', target='population', shrinkage=False,
                       constrain_cov_trace=False, svd_tol=1e-10).fit(features, labels)
    erased = eraser.transform(features).values
    _, encoded = np.unique(labels, return_inverse=True)
    centered_labels = encoded - encoded.mean()
    assert np.linalg.norm((features.values - features.values.mean(0)).T @ centered_labels) > 1
    np.testing.assert_allclose((erased - erased.mean(0)).T @ centered_labels, 0, atol=1e-10)


def test_artifact_roundtrip_checks_identity_and_preserves_fitting_settings(tmp_path):
    eraser = fitted(shrinkage=False, svd_tol=1e-8)
    artifact = tmp_path / 'eraser.json'
    eraser.save(artifact)
    loaded = load_tool('leace', artifact=artifact, name='loaded', conditions=['lesioned'])
    features, _ = discovery()
    np.testing.assert_array_equal(loaded.transform(features), eraser.transform(features))
    assert loaded.provenance == eraser.provenance and loaded.shrinkage is False
    assert loaded.name == 'loaded' and loaded.conditions == ('lesioned',)
    with pytest.raises(FileExistsError):
        loaded.save(artifact)
    payload = json.loads(artifact.read_text())
    payload['payload']['parameters']['bias'][0] += 1
    artifact.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match='checksum'):
        load_tool('leace', artifact=artifact)


def test_subset_live_transform_composes_with_recording_and_restores(tmp_path):
    subject = FixtureSubject()
    features, labels = discovery()
    features = activity(features.values[:, :2], units=[1, 3])
    eraser = load_tool('leace', target='population').fit(features, labels)
    original = subject.layer.register_forward_hook(lambda *args: None)
    values = np.array([[1., 2., 3., 4.]], dtype=np.float32)
    with attach_tools(subject, tools=[load_tool('record-io'),
                      load_tool('record-activity', targets=['population'], when='before', name='before'),
                      eraser, load_tool('record-activity', targets=['population'], name='after')],
                      instrumentation=TorchInstrumentation({'population': subject.layer}),
                      output_dir=tmp_path / 'run'):
        output = subject.layer(torch.from_numpy(values))
        expected = values.copy()
        expected[:, [1, 3]] = eraser.transform(activity(values[:, [1, 3]], units=[1, 3])).values
        np.testing.assert_allclose(output.numpy(), expected, atol=1e-6)
        np.testing.assert_array_equal(output.numpy()[:, [0, 2]], values[:, [0, 2]])
        # Repeated calls are supported; unlike exact donor patching, this is a reusable transform.
        np.testing.assert_allclose(subject.layer(torch.from_numpy(values)).numpy(), expected, atol=1e-6)
    assert list(subject.layer._forward_hooks) == [original.id]
    np.testing.assert_array_equal(subject.layer(torch.from_numpy(values)).numpy(), values)
    events = list(RunRecord(tmp_path / 'run').events())
    assert any(e['kind'] == 'tool_artifact' and e['source'] == 'leace' for e in events)
    original.remove()


def test_session_conditions_keep_baseline_and_restore_model(tmp_path):
    subject = FixtureSubject()
    eraser = fitted(conditions=['lesioned'])
    values = np.array([[1., 2., 3., 4.]], dtype=np.float32)

    @contextmanager
    def factory(trial):
        yield Session([StreamEvent('observation', values, None)])

    result = Experiment(subject=subject,
        protocol=SessionProtocol('leace', factory, conditions=['baseline', 'lesioned', 'restored'],
                                 required_input_channels=['observation'], requested_output_channels=['behavior']),
        tools=[load_tool('record-io'), eraser],
        instrumentation=TorchInstrumentation({'population': subject.layer}),
        output_dir=tmp_path / 'run').run()
    outputs = list(result.record.outputs())
    np.testing.assert_array_equal(outputs[0].payload, outputs[2].payload)
    np.testing.assert_allclose(outputs[1].payload, eraser.transform(activity(values)).values, atol=1e-6)
    assert not subject.layer._forward_hooks


@pytest.mark.parametrize('failure', ['interrupt', 'missing_forward', 'shape'])
def test_failed_transform_restores_existing_hooks(tmp_path, failure):
    subject = FixtureSubject()
    original = subject.layer.register_forward_hook(lambda *args: None)
    error = KeyboardInterrupt if failure == 'interrupt' else (RuntimeError if failure == 'missing_forward' else ValueError)
    with pytest.raises(error):
        with attach_tools(subject, tools=[load_tool('record-io'), fitted()],
                          instrumentation=TorchInstrumentation({'population': subject.layer}),
                          output_dir=tmp_path / 'run'):
            if failure == 'interrupt':
                subject.layer(torch.ones(1, 4))
                raise KeyboardInterrupt()
            if failure == 'shape':
                subject.layer(torch.ones(1, 2))
    assert list(subject.layer._forward_hooks) == [original.id]
    assert RunRecord(tmp_path / 'run').manifest['status'] == 'failed'
    original.remove()


def test_unfitted_tool_fails_preflight_and_mismatched_units_fail_offline(tmp_path):
    subject = FixtureSubject()
    with pytest.raises(RuntimeError, match='fit'):
        with attach_tools(subject, tools=[load_tool('leace', target='population')],
                          instrumentation=TorchInstrumentation({'population': subject.layer}),
                          output_dir=tmp_path / 'run'):
            pytest.fail('unfitted eraser entered scope')
    assert not (tmp_path / 'run').exists()
    features, _ = discovery()
    with pytest.raises(ValueError):
        fitted().transform(features.isel(neuroid=[3, 2, 1, 0]))


@pytest.mark.parametrize('axis,shape', [(-1, (1, 2, 4)), (1, (1, 4, 2)), (None, (1, 2, 2))])
def test_live_axes_match_offline_transforms_without_pooling(tmp_path, axis, shape):
    subject = FixtureSubject()
    features, labels = discovery()
    target = Selection('population', axis=axis, expected_shape=shape[1:] if axis is None else None)
    eraser = load_tool('leace', target=target).fit(features, labels)
    values = np.arange(np.prod(shape), dtype=np.float32).reshape(shape)
    with attach_tools(subject, tools=[eraser],
                      instrumentation=TorchInstrumentation({'population': subject.layer}),
                      output_dir=tmp_path / 'run'):
        result = subject.layer(torch.from_numpy(values)).numpy()
    positioned = values.reshape(1, -1) if axis is None else np.moveaxis(values, axis, -1)
    expected = eraser.transform(activity(positioned.reshape(-1, 4))).values.reshape(positioned.shape)
    expected = expected.reshape(shape) if axis is None else np.moveaxis(expected, -1, axis)
    np.testing.assert_allclose(result, expected, atol=1e-6)


def test_live_tuple_output_and_gradients_match_reference_and_preserve_rng(tmp_path):
    class TupleLayer(torch.nn.Module):
        def forward(self, value):
            return value, 'untouched-cache'

    features, labels = discovery()
    native = reference_map()
    eraser = load_tool('leace', target='population').fit(features, labels)
    subject = FixtureSubject()
    subject.layer = TupleLayer()
    inputs = torch.tensor([[1., 2., 3., 4.]], dtype=torch.float64, requires_grad=True)
    expected = native(inputs)
    expected_gradient = torch.autograd.grad(expected.sum(), inputs)[0]
    random_state = torch.random.get_rng_state().clone()
    with attach_tools(subject, tools=[eraser],
                      instrumentation=TorchInstrumentation({'population': subject.layer}),
                      output_dir=tmp_path / 'run'):
        result, cache = subject.layer(inputs)
        assert cache == 'untouched-cache' and subject.layer.training
        torch.testing.assert_close(result, expected, rtol=1e-9, atol=1e-9)
        torch.testing.assert_close(torch.autograd.grad(result.sum(), inputs)[0], expected_gradient,
                                   rtol=1e-9, atol=1e-9)
    torch.testing.assert_close(torch.random.get_rng_state(), random_state, rtol=0, atol=0)
    torch.testing.assert_close(subject.layer(inputs)[0], inputs, rtol=0, atol=0)


@pytest.mark.parametrize('invalid', ['parameters', 'method', 'version', 'units', 'provenance'])
def test_valid_checksum_does_not_bypass_artifact_validation(tmp_path, invalid):
    from brainscore.tools._activity_data import _checksum
    path = tmp_path / 'eraser.json'
    fitted().save(path)
    saved = json.loads(path.read_text())
    payload = saved['payload']
    if invalid == 'parameters':
        payload['parameters']['proj_right'] = [[]]
    elif invalid == 'method':
        payload['method'] = 'another-method'
    elif invalid == 'version':
        payload['schema_version'] = 99
    elif invalid == 'units':
        payload['target']['indices'] = [0, 0, 2, 3]
    else:
        payload['provenance'] = []
    saved['sha256'] = _checksum(payload)
    path.write_text(json.dumps(saved))
    with pytest.raises(ValueError):
        load_tool('leace', artifact=path)


def test_fitted_target_and_artifact_fitting_settings_cannot_silently_change(tmp_path):
    eraser = fitted()
    path = tmp_path / 'eraser.json'
    eraser.save(path)
    with pytest.raises(TypeError, match='fixed by the artifact'):
        load_tool('leace', artifact=path, shrinkage=False)
    eraser.targets[0].indices = (3, 2, 1, 0)
    features, _ = discovery()
    with pytest.raises(ValueError, match='target changed'):
        eraser.transform(features)


@pytest.mark.parametrize('invalid', ['dtype', 'shape', 'nonfinite', 'not_tensor'])
def test_backend_transform_rejects_invalid_maps_and_detaches(invalid):
    subject = FixtureSubject()
    provider = TorchInstrumentation({'population': subject.layer})

    def apply(value):
        if invalid == 'dtype':
            return value.double()
        if invalid == 'shape':
            return value[..., :1]
        if invalid == 'nonfinite':
            return value * float('nan')
        return None

    values = torch.ones(1, 4)
    with pytest.raises(ValueError):
        with provider.transform(['population'], apply=apply):
            subject.layer(values)
    assert not subject.layer._forward_hooks
    torch.testing.assert_close(values, torch.ones(1, 4), rtol=0, atol=0)


@pytest.mark.parametrize('dtype', [torch.float16, torch.bfloat16])
def test_low_precision_live_application_matches_cast_reference(tmp_path, dtype):
    native = reference_map(dtype)
    subject = FixtureSubject()
    values = torch.tensor([[1., 2., 3., 4.]], dtype=dtype)
    expected = native(values)
    with attach_tools(subject, tools=[fitted()],
                      instrumentation=TorchInstrumentation({'population': subject.layer}),
                      output_dir=tmp_path / 'run'):
        output = subject.layer(values)
        assert output.dtype == dtype and output.device == values.device
        torch.testing.assert_close(output, expected, rtol=0, atol=0)
    torch.testing.assert_close(subject.layer(values), values, rtol=0, atol=0)


def test_backend_without_transform_support_fails_preflight(tmp_path):
    class RecordOnly:
        def validate(self, operation, targets):
            raise ValueError(f'Unsupported operation: {operation}')

    with pytest.raises(ValueError, match='transform'):
        with attach_tools(FixtureSubject(), tools=[fitted()], instrumentation=RecordOnly(),
                          output_dir=tmp_path / 'run'):
            pytest.fail('unsupported backend entered scope')
    assert not (tmp_path / 'run').exists()
