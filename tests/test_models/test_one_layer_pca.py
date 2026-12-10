"""The fit of ``one_layer_pca`` on a small synthetic layer: past the index limit of LAPACK (a patched limit, not real
memory) and below it."""
import sys
from types import SimpleNamespace

import numpy as np
import scipy.linalg
from sklearn.decomposition import PCA

from brainscore.models._shared import one_layer_pca

N_PICTURES, N_UNITS, LIMIT = 6, 40, 100     # 240 elements, past the patched limit


class _Activations:
    """The ImageNet activations of one layer, as LayerPCA reads them."""
    def __init__(self, layer, values):
        self.layer, self.values = layer, values

    def __getitem__(self, key):
        return [self.layer]

    def sel(self, layer):
        return SimpleNamespace(values=self.values)


class _Extractor:
    identifier = 'synthetic'

    def __init__(self, values):
        self.values = values

    def __call__(self, paths, layers):
        return _Activations(layers[0], self.values)


def _fit(monkeypatch, values, n_components):
    """The fit of one_layer_pca for one layer of ``values`` (pictures x units)."""
    from brainscore_vision.model_helpers.activations import pca as vision_pca
    monkeypatch.setattr(vision_pca, '_get_imagenet_val', lambda num_images: [f'{i}.png' for i in range(num_images)])
    fit = one_layer_pca()(_Extractor(values), n_components)
    fit.handle = SimpleNamespace(disable=lambda: None, enable=lambda: None)
    return fit._compute_pcas('synthetic', ['layer'], n_components, None)['layer']


def _limit_lapack(monkeypatch, limit=LIMIT):
    """scipy's refusal of an SVD input of more elements than LAPACK can index, at a small patched limit: a layer past
    it that does not take the Gram fit fails, so a fit that passes took it."""
    svd = scipy.linalg.svd

    def limited_svd(a, *args, **kwargs):
        if np.asarray(a).size > limit:
            raise ValueError(f'Indexing a matrix of {np.asarray(a).size} elements would incur an in integer '
                             'overflow in LAPACK.')
        return svd(a, *args, **kwargs)
    monkeypatch.setattr(scipy.linalg, 'svd', limited_svd)
    # The module object of the public one_layer_pca; an error when the name is gone.
    monkeypatch.setattr(sys.modules[one_layer_pca.__module__], '_LAPACK_INDEX_LIMIT', limit)


def test_a_layer_past_the_lapack_limit_gets_the_components_of_the_full_svd(monkeypatch):
    values = np.random.default_rng(0).standard_normal((N_PICTURES, N_UNITS))
    n_components = N_PICTURES - 1       # the components of nonzero singular value; the last one has no direction
    expected = PCA(n_components=n_components, random_state=0).fit(values)
    _limit_lapack(monkeypatch)
    fit = _fit(monkeypatch, values, n_components)
    np.testing.assert_allclose(fit.components_, expected.components_, atol=1e-10)
    np.testing.assert_allclose(fit.explained_variance_, expected.explained_variance_, rtol=1e-10)
    np.testing.assert_allclose(fit.explained_variance_ratio_, expected.explained_variance_ratio_, rtol=1e-10)
    pictures = np.random.default_rng(1).standard_normal((3, N_UNITS))
    np.testing.assert_allclose(fit.transform(pictures), expected.transform(pictures), atol=1e-10)


def test_a_layer_below_the_limit_gets_the_bits_of_the_sklearn_fit(monkeypatch):
    values = np.random.default_rng(0).standard_normal((N_PICTURES, N_UNITS)).astype(np.float32)
    expected = PCA(n_components=N_PICTURES, random_state=0).fit(values)      # as many components as pictures
    fit = _fit(monkeypatch, values, N_PICTURES)
    assert np.array_equal(fit.components_, expected.components_)
    assert np.array_equal(fit.mean_, expected.mean_)
    pictures = np.random.default_rng(1).standard_normal((3, N_UNITS)).astype(np.float32)
    assert np.array_equal(fit.transform(pictures), expected.transform(pictures))


def _network_with_reductions(monkeypatch, tmp_path):
    """A small synthetic network of three layers in a ``PytorchWrapper`` with ``one_layer_pca`` (8 components), and
    12 pictures for the passes. One layer is past a patched LAPACK limit (the Gram fit), two are below it."""
    import torch
    from PIL import Image
    from brainscore_vision.model_helpers.activations import pca as vision_pca
    from brainscore_vision.model_helpers.activations.pytorch import PytorchWrapper

    def pictures(count, seed, name):
        paths = []
        for index, values in enumerate(np.random.default_rng(seed).integers(0, 256, (count, 4, 4, 3), dtype=np.uint8)):
            paths.append(str(tmp_path / f'{name}-{index}.png'))
            Image.fromarray(values).save(paths[-1])
        return paths
    corpus = pictures(8, 0, 'corpus')
    monkeypatch.setattr(vision_pca, '_get_imagenet_val', lambda num_images: corpus[:num_images])
    _limit_lapack(monkeypatch, 8 * 50)

    def preprocessing(paths):
        return np.stack([np.asarray(Image.open(path), dtype=np.float32).transpose(2, 0, 1) / 255 for path in paths])
    torch.manual_seed(0)
    network = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(48, 30), torch.nn.Tanh(),
                                  torch.nn.Linear(30, 60), torch.nn.Tanh(), torch.nn.Linear(60, 20)).eval()
    wrapper = PytorchWrapper(model=network, preprocessing=preprocessing, identifier='synthetic-three-layers',
                             batch_size=5)
    reduction = one_layer_pca()(wrapper, n_components=8)
    reduction.handle = wrapper.register_batch_activations_hook(reduction)
    return wrapper, reduction, pictures(12, 1, 'shown')


def test_a_pass_of_one_layer_holds_one_reduction_and_gives_the_bits_of_a_pass_of_every_layer(monkeypatch, tmp_path):
    layers = ['2', '4', '5']        # 30 units, 60 units (past the patched limit: the Gram fit), 20 units
    whole, reduction, shown = _network_with_reductions(monkeypatch, tmp_path)
    every = whole(shown, layers=layers)
    assert sorted(reduction._layer_pcas) == layers       # a pass of every layer holds every reduction
    parts, reduction, shown = _network_with_reductions(monkeypatch, tmp_path)
    for layer in layers:
        one = parts(shown, layers=[layer])
        assert list(reduction._layer_pcas) == [layer]    # the reductions of the layers passed before are released
        old, new = every.sel(layer=layer).values, one.sel(layer=layer).values
        assert old.dtype == new.dtype == np.float32 and old.shape == new.shape == (12, 8)
        assert [value.hex() for value in old.astype(float).ravel()] == [value.hex() for value in
                                                                        new.astype(float).ravel()]


def test_a_fit_puts_back_the_pca_of_the_vision_module_that_was_there(monkeypatch, tmp_path):
    from brainscore_vision.model_helpers.activations import pca as vision_pca
    wrapper, reduction, shown = _network_with_reductions(monkeypatch, tmp_path)
    marker = type('VisionPCA', (PCA,), {})
    monkeypatch.setattr(vision_pca, 'PCA', marker)
    wrapper(shown, layers=['4'])                # the Gram fit
    assert vision_pca.PCA is marker


def test_a_layer_fitted_again_gives_the_basis_of_its_first_fit_or_an_error_that_names_it(monkeypatch, tmp_path):
    import pytest
    from PIL import Image
    from brainscore_vision.model_helpers.activations import pca as vision_pca
    wrapper, reduction, shown = _network_with_reductions(monkeypatch, tmp_path)
    for layer in ('2', '4', '2', '4'):          # released and fitted again from the same pictures: the same basis
        wrapper(shown, layers=[layer])
    other = []
    for index, values in enumerate(np.random.default_rng(7).integers(0, 256, (8, 4, 4, 3), dtype=np.uint8)):
        other.append(str(tmp_path / f'other-{index}.png'))
        Image.fromarray(values).save(other[-1])
    monkeypatch.setattr(vision_pca, '_get_imagenet_val', lambda num_images: other[:num_images])
    wrapper(shown, layers=['5'])                # a first fit, from other pictures: no basis to compare
    with pytest.raises(ValueError, match="layer '2' fitted again has another basis"):
        wrapper(shown, layers=['2'])
