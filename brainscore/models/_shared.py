"""Family plumbing shared by the model registrations, each part once.

- Wav2Vec2-base: ``build_audio_wrapper`` and its wav loader, for the audio
  extractors and the random-init null.
- ``TowersExtractor``: the body of the ``ClipAndSoundExtractor`` of the CLIP and V-JEPA sound pairs.
- ``one_layer_pca``: ``LayerPCA`` that fits one layer at a time (BLIP-2, the study models), also a layer past the
  index limit of LAPACK.

A registration then names its network, layers and real choices only.
"""
import numpy as np
from sklearn.decomposition import PCA
from sklearn.utils.extmath import svd_flip


AUDIO_HF_ID = 'facebook/wav2vec2-base'
AUDIO_LAYER = 'encoder.layers.6'
# The behavior outputs that the answering parts of a picture and language model pair give.
ANSWERED = ('behavior', 'behavior:choice', 'behavior:rating', 'behavior:text', 'behavior:probabilities',
            'behavior:log_probabilities', 'behavior:rt')



def build_audio_wrapper(combo_identifier: str, random_init: bool = False):
    """Wav2Vec2-base AudioWrapper. Identical contract to the
    multimodal_av_vjepa_wav2vec2 audio path; consolidated here so all
    VLM+audio combos share a single source of truth."""
    from transformers import (
        Wav2Vec2Model, Wav2Vec2Config, Wav2Vec2FeatureExtractor)
    from brainscore.model_helpers.audio_wrapper import AudioWrapper
    from scipy.io import wavfile
    import torch

    if random_init:
        config = Wav2Vec2Config.from_pretrained(AUDIO_HF_ID)
        model = Wav2Vec2Model(config)
        model.load_state_dict(_random_wav2vec2_state(config))
        model = model.eval()
    else:
        # float32 named: transformers 5 loads the checkpoint dtype by default, 4.57 loads float32.
        model = Wav2Vec2Model.from_pretrained(AUDIO_HF_ID, dtype=torch.float32).eval()
    processor = Wav2Vec2FeatureExtractor.from_pretrained(AUDIO_HF_ID)

    def _wav_loader(audio_path: str, target_rate: int) -> np.ndarray:
        sr, wav = wavfile.read(audio_path)
        if sr != target_rate:
            raise ValueError(
                f"WAV at {audio_path} has sr={sr}, expected {target_rate}.")
        if wav.dtype.kind == 'i':
            wav = wav.astype(np.float32) / np.iinfo(wav.dtype).max
        else:
            wav = wav.astype(np.float32)
        if wav.ndim > 1:
            wav = wav.mean(axis=-1)
        return wav

    wrapper = AudioWrapper(
        model=model,
        processor=processor,
        identifier=f'{combo_identifier}-audio',
        layer_aggregation='sequence',
        audio_loader=_wav_loader,
    )
    return wrapper, model


def _random_wav2vec2_state(config, seed: int = 0) -> dict:
    """The untrained Wav2Vec2 weights (the ``random_init`` null), made here so that they do not depend on the
    transformers release.

    The draws are those of ``Wav2Vec2Model(config)`` after ``torch.manual_seed(seed)`` on transformers 4.57.6, in
    the same order: each layer is built (the torch default draws), then the model initialises each layer once,
    children before parents (the draws of its ``_init_weights``). Two of those draws leave no value: the
    projection's normal draw, which its parent's uniform draw replaces, and the two draws into the weight that
    the weight norm of the positional convolution computes. They are made all the same, so the later draws stay
    the same. Only the layout of the registered checkpoint is made: group norm in the first convolution, the norm
    after each encoder layer, no adapter.
    """
    import math
    import torch
    from torch import nn

    if config.feat_extract_norm != 'group' or config.do_stable_layer_norm or config.add_adapter:
        raise ValueError('_random_wav2vec2_state makes the layout of wav2vec2-base only: group norm, '
                         'the norm after each encoder layer, no adapter.')
    torch.manual_seed(seed)
    width, modules, extra = config.hidden_size, {}, {}

    def built(name, module):
        modules[name] = module
        return module

    # The build: the torch default draws of each layer, in the order of the model's constructors.
    for index in range(config.num_feat_extract_layers):
        channels = config.conv_dim[index]
        built(f'feature_extractor.conv_layers.{index}.conv', nn.Conv1d(
            config.conv_dim[index - 1] if index else 1, channels, kernel_size=config.conv_kernel[index],
            stride=config.conv_stride[index], bias=config.conv_bias))
        if index == 0:
            built('feature_extractor.conv_layers.0.layer_norm', nn.GroupNorm(channels, channels, affine=True))
    built('feature_projection.layer_norm', nn.LayerNorm(config.conv_dim[-1]))
    projection = built('feature_projection.projection', nn.Linear(config.conv_dim[-1], width))
    if config.mask_time_prob > 0.0 or config.mask_feature_prob > 0.0:
        extra['masked_spec_embed'] = torch.empty(width).uniform_()
    positional = built('encoder.pos_conv_embed.conv', nn.utils.parametrizations.weight_norm(nn.Conv1d(
        width, width, kernel_size=config.num_conv_pos_embeddings, padding=config.num_conv_pos_embeddings // 2,
        groups=config.num_conv_pos_embedding_groups), name='weight', dim=2))
    built('encoder.layer_norm', nn.LayerNorm(width))
    linears = []
    for layer in range(config.num_hidden_layers):
        block = f'encoder.layers.{layer}'
        linears += [built(f'{block}.attention.{name}', nn.Linear(width, width))
                    for name in ('k_proj', 'v_proj', 'q_proj', 'out_proj')]
        built(f'{block}.layer_norm', nn.LayerNorm(width))
        linears.append(built(f'{block}.feed_forward.intermediate_dense', nn.Linear(width, config.intermediate_size)))
        linears.append(built(f'{block}.feed_forward.output_dense', nn.Linear(config.intermediate_size, width)))
        built(f'{block}.final_layer_norm', nn.LayerNorm(width))

    def conv_init(conv):
        nn.init.kaiming_normal_(conv.weight)
        if conv.bias is not None:
            k = math.sqrt(conv.groups / (conv.in_channels * conv.kernel_size[0]))
            nn.init.uniform_(conv.bias, a=-k, b=k)

    def linear_init(linear):
        linear.weight.data.normal_(mean=0.0, std=config.initializer_range)
        linear.bias.data.zero_()

    # The initialisation, children before parents (the norms keep their built values: weight 1, bias 0).
    with torch.no_grad():
        for index in range(config.num_feat_extract_layers):
            conv_init(modules[f'feature_extractor.conv_layers.{index}.conv'])
        linear_init(projection)
        k = math.sqrt(1 / projection.in_features)
        nn.init.uniform_(projection.weight, a=-k, b=k)
        nn.init.uniform_(projection.bias, a=-k, b=k)
        conv_init(positional)
        nn.init.normal_(positional.weight, mean=0,
                        std=2 * math.sqrt(1 / (positional.kernel_size[0] * positional.in_channels)))
        nn.init.constant_(positional.bias, 0)
        for linear in linears:
            linear_init(linear)
    state = {f'{name}.{key}': value for name, module in modules.items() for key, value in module.state_dict().items()}
    return {**state, **extra}


def one_layer_pca():
    """``LayerPCA`` that extracts and fits the corpus activations of one layer at a time, so the fit holds
    one layer in memory (four layers fitted together ended at 63 GB on a 64 GB machine). A layer's
    components depend on that layer alone (the same pictures, order, number format and random state):
    they are the same bits as a fit of several layers together.

    A batch releases the fitted reductions of the layers it does not carry before it fits its own, so a run in
    parts of one layer (``layers_per_pass=1``) holds the reduction of one layer, not of every layer it passed
    (one is 1000 x the layer's units in float32: 16.8 GB for a layer of 4.2 M units). A layer asked again is
    fitted again, from the same pictures: the same bits when the model's pass is deterministic.

    Limit: two processes that fit the same reduction entry of one model on an empty store at one time
    collide in the store package's temporary file name, and the second fails. Run the first pair of a
    model alone, so that it fills the store before other pairs start.
    Limit: with the store on, the store keeps the reductions of a model in one file, and the reading of one
    layer loads every stored layer; the release bounds the memory with the store off
    (``RESULTCACHING_DISABLE=1``).
    Limit: the memory check does not count the reduction stage of a pass: it reads the process after the layer-width
    probe, which ends with the reduction of one layer kept (the model base B and that reduction X), while each pass of
    the run fits its layer again at about B + 3.8 X (the ImageNet extraction of the layer and the fit; measured on the
    study models, 2026-12-09), about 2.8 X more than the check judges (26 GB for janus-pro-7b, 47 GB for internvl3).
    The probe runs the same stage before the check, so a run that reaches the check has held it once; a run whose
    data adds more than that margin ends out of memory, not refused."""
    from brainscore_vision.model_helpers.activations import pca as vision_pca

    class OneLayerPCA(vision_pca.LayerPCA):
        def _ensure_initialized(self, layers):
            self._layer_pcas = {layer: pca for layer, pca in self._layer_pcas.items() if layer in layers}
            super()._ensure_initialized(layers)

        def _compute_pcas(self, identifier, layers, n_components, extraction_fingerprint):
            # The fit of the vision LayerPCA, with _GramPCA in place of its PCA for the time of the fit: a layer past
            # the index limit of LAPACK is fitted, a layer below it gets sklearn's fit unchanged.
            vision_pca.PCA = _GramPCA
            try:
                return {layer: super(OneLayerPCA, self)._compute_pcas(
                    identifier, [layer], n_components, extraction_fingerprint)[layer] for layer in layers}
            finally:
                vision_pca.PCA = PCA
    # Outside the class body: the fingerprint of a stored reduction hashes the class source (``implementation_config``
    # of core), and this wrapper changes no value, so the keys of the stored reductions and responses stay.
    OneLayerPCA._compute_pcas = _same_basis_at_each_fit(OneLayerPCA._compute_pcas)
    return OneLayerPCA


_BASIS_TOLERANCE = 1e-5     # of a signature value (about 1 for a component of length 1)


def _basis_signature(pca) -> np.ndarray:
    """One float per component of a fitted reduction: its product with one fixed vector (seed 0) of the layer's
    units. Another basis, or a component of the other sign, gives other values."""
    probe = np.random.default_rng(0).standard_normal(pca.components_.shape[1]).astype(pca.components_.dtype)
    return (pca.components_ @ probe).astype(np.float64)


def _same_basis_at_each_fit(compute):
    """``compute`` (the fit of ``OneLayerPCA``), then the vision module's ``PCA`` put back as it was before the fit,
    and each layer's basis compared with that of its first fit in this reduction: a layer released and fitted again
    must give the same basis, else the rows of one layer would come from two bases. Each layer keeps its signature
    (``_basis_signature``: 8 bytes per component, 8 KB at 1,000 components); a value that moves by more than
    ``_BASIS_TOLERANCE`` (a sign flip, another basis) is an error of the run that names the layer."""
    def checked(self, identifier, layers, n_components, extraction_fingerprint):
        from brainscore_vision.model_helpers.activations import pca as vision_pca
        before = vision_pca.PCA
        try:
            fitted = compute(self, identifier, layers, n_components, extraction_fingerprint)
        finally:
            vision_pca.PCA = before
        first = self.__dict__.setdefault('_first_basis', {})
        for layer, pca in fitted.items():
            if pca is None:             # a layer no wider than the components is not reduced
                continue
            signature = _basis_signature(pca)
            if layer not in first:
                first[layer] = signature
            elif not np.allclose(signature, first[layer], rtol=0, atol=_BASIS_TOLERANCE):
                moved = int(np.argmax(np.abs(signature - first[layer])))
                raise ValueError(f'{identifier}: the reduction of layer {layer!r} fitted again has another basis than '
                                 f'its first fit (component {moved} moved by '
                                 f'{abs(signature[moved] - first[layer][moved]):.3g}): the pass of the model on the '
                                 'reduction pictures is not deterministic. Ask the response of this model whole '
                                 '(no layers_per_pass), or run it where its pass is deterministic.')
        return fitted
    return checked


_LAPACK_INDEX_LIMIT = np.iinfo(np.int32).max    # scipy refuses an SVD of a matrix of more elements


class _GramPCA(PCA):
    """sklearn's ``PCA``. A layer of more elements than LAPACK can index (pictures x units past 2^31 - 1; scipy
    refuses its SVD) gets the same decomposition from the Gram matrix of its centered samples Xc: the eigenvectors
    U and eigenvalues S^2 of Xc Xc^T give the components S^-1 U^T Xc (the right singular vectors of Xc), in the order
    and sign of sklearn's full solver. A component of singular value 0 (the last one, when the components equal the
    pictures) has no direction in either method. Below the limit the fit is sklearn's, unchanged.

    Limit: the Gram matrix is samples x samples, so the path serves the LayerPCA form (few pictures, many units).
    Limit: the fingerprint of a stored reduction hashes the source of ``OneLayerPCA`` and the vision ``LayerPCA``, not
    of this class (a key that covered it would change the key of every reduction, also of those below the limit): a
    change of this fit keeps the stored reductions of the old one; clear the store of the models past the limit when
    this fit changes.
    Limit: during a fit of ``OneLayerPCA`` the vision module's ``PCA`` is this class in the whole process; a plain
    vision ``LayerPCA`` that fits in another thread at that time gets this fit (the same bits below the limit; past
    it a fit where sklearn's would fail)."""

    def fit(self, X, y=None):
        if X.size <= _LAPACK_INDEX_LIMIT:
            return super().fit(X, y)
        n_samples, n_features = X.shape
        mean = X.mean(axis=0)
        step = max(1, (1 << 26) // n_samples)   # 512 MB of float64 per block of units
        blocks = [slice(start, start + step) for start in range(0, n_features, step)]

        def centered(block):
            return (X[:, block] - mean[block]).astype(np.float64)
        eigenvalues, vectors = np.linalg.eigh(sum(part @ part.T for part in map(centered, blocks)))
        # A contiguous copy: a matrix product with a reversed view does not use BLAS (about 70 times slower).
        eigenvalues = np.clip(eigenvalues[::-1], 0, None)
        vectors = np.ascontiguousarray(vectors[:, ::-1][:, :self.n_components])
        components = np.empty((self.n_components, n_features), dtype=X.dtype)
        norms = np.zeros(self.n_components)
        for block in blocks:
            components[:, block] = projection = vectors.T @ centered(block)
            norms += (projection ** 2).sum(axis=1)
        norms = np.sqrt(norms)
        components /= np.where(norms > 0, norms, 1)[:, None]
        _, components = svd_flip(None, components, u_based_decision=False)
        variance = (eigenvalues / (n_samples - 1)).astype(X.dtype)
        self.n_features_in_, self.n_samples_, self.n_components_ = n_features, n_samples, self.n_components
        self.mean_, self.components_ = mean, components
        self.explained_variance_ = variance[:self.n_components]
        self.explained_variance_ratio_ = self.explained_variance_ / variance.sum()
        self.singular_values_ = np.sqrt(self.explained_variance_ * (n_samples - 1))
        self.noise_variance_ = variance[self.n_components:].mean() if self.n_components < len(variance) else 0.
        return self


class TowersExtractor:
    """The body of the fused extractor of a picture-and-sound pair: one extractor for several towers, a layer path
    ``<tower>/<layer of that tower>``. Each pair states its own ``ClipAndSoundExtractor(TowersExtractor)``, so the
    ``kind`` in its score record names the pair's module."""

    def __init__(self, identifier: str, towers: dict) -> None:
        self.identifier = identifier
        self._towers = dict(towers)

    def layer_names(self) -> list:
        return [f'{tower}/{layer}' for tower, extractor in self._towers.items() for layer in extractor.layer_names()]

    def __call__(self, stimuli, layers):
        from brainscore_core.assembly_builder import make_assembly, make_layer_neuroid_coords
        layers = list(layers)
        unknown = [layer for layer in layers if layer.partition('/')[0] not in self._towers]
        if unknown:
            raise ValueError(f'{unknown} name no tower; a layer path is <tower>/<layer>, with a tower of '
                             f'{sorted(self._towers)}.')
        rows = [str(i) for i in stimuli['stimulus_id']]
        per_layer = {}
        for tower, extractor in self._towers.items():
            asked = [layer.partition('/')[2] for layer in layers if layer.partition('/')[0] == tower]
            if not asked:
                continue
            response = extractor(stimuli, layers=asked)
            steps = [dim for dim in response.dims if dim not in ('presentation', 'neuroid')]
            if steps not in ([], ['time_bin']):
                raise ValueError(f'the {tower} tower answered dims {response.dims}; a tower answers presentation, '
                                 f'neuroid and at most time_bin.')
            if [str(i) for i in response['stimulus_id'].values] != rows:
                raise ValueError(f'the {tower} tower did not answer the rows of the table in their order.')
            values = np.asarray(response.transpose('presentation', *steps, 'neuroid').values)
            if steps:
                values = values.mean(axis=1)
            labels = np.asarray(response['layer'].values).astype(str)
            for layer in asked:
                per_layer[f'{tower}/{layer}'] = values[:, labels == layer]
        neuroid = {}
        for layer in layers:
            for name, (_, values) in make_layer_neuroid_coords(self.identifier, layer,
                                                                per_layer[layer].shape[1]).items():
                neuroid.setdefault(name, []).extend(values)
        values = np.concatenate([per_layer[layer] for layer in layers], axis=1)
        presentation = {column: ('presentation', list(stimuli[column])) for column in stimuli.columns}
        return make_assembly(values, coords={**presentation,
                                             **{name: ('neuroid', v) for name, v in neuroid.items()}},
                             dims=['presentation', 'neuroid'])


def add_mlp_hidden_modules(blocks) -> None:
    """Give the gated MLP of each block its hidden layer as a module ``hidden``: the forward becomes
    ``down_proj(hidden(act_fn(gate_proj(x)) * up_proj(x)))``, with ``hidden`` an identity, so every value of the model
    stays the same (a test compares the outputs) and a hook can record the product of the two branches. The forward is a
    method bound to its module (``types.MethodType``), so a deep copy computes with its own modules."""
    import types
    import torch
    for block in blocks:
        block.mlp.hidden = torch.nn.Identity()
        block.mlp.forward = types.MethodType(_gated_mlp, block.mlp)


def _gated_mlp(self, x):
    """The forward of a gated MLP with its hidden layer as a module."""
    return self.down_proj(self.hidden(self.act_fn(self.gate_proj(x)) * self.up_proj(x)))
