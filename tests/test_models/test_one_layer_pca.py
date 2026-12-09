"""The fit of ``one_layer_pca`` on a small synthetic layer: past the index limit of LAPACK (a patched limit, not real
memory) and below it."""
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


def _limit_lapack(monkeypatch):
    """scipy's refusal of an SVD input of more elements than LAPACK can index, at a small patched limit."""
    svd = scipy.linalg.svd

    def limited_svd(a, *args, **kwargs):
        if np.asarray(a).size > LIMIT:
            raise ValueError(f'Indexing a matrix of {np.asarray(a).size} elements would incur an in integer '
                             'overflow in LAPACK.')
        return svd(a, *args, **kwargs)
    monkeypatch.setattr(scipy.linalg, 'svd', limited_svd)
    monkeypatch.setattr('brainscore.models._shared._LAPACK_INDEX_LIMIT', LIMIT, raising=False)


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
