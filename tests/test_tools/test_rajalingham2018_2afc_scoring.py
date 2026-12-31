"""Tests for the faithful Rajalingham2018 2-AFC scoring core.

Uses small synthetic human data (no S3 download) to verify the choice->assembly
->d-prime->correlate pipeline: random model choices score ~0, while a model that
copies the human majority scores clearly higher. The real-data calibration
(i2n raw -0.02 for random, 0.33 for human-majority) lives in the build notes.
"""
import numpy as np
import pandas as pd
import pytest

from brainscore.tools.rajalingham2018_2afc import benchmark as B


def _synthetic(seed=0, n_obj=6, imgs_per_obj=8, reps=10):
    """Synthetic 2-AFC data with a BROAD spread of per-condition difficulty, so
    the d-prime response matrix has real variance (degenerate near-constant
    matrices give NaN correlations)."""
    rng = np.random.RandomState(seed)
    objs = [f'o{i}' for i in range(n_obj)]
    rows = []          # human per-trial rows
    conds = []         # one row per (image, dist) condition
    for obj in objs:
        for k in range(imgs_per_obj):
            iid = f'{obj}_img{k}'
            for dist in objs:
                if dist == obj:
                    continue
                conds.append({'image_id': iid, 'sample_obj': obj, 'dist_obj': dist})
                # difficulty spans chance->easy so conditions differ (signal to correlate on)
                p = rng.uniform(0.5, 0.98)
                for _ in range(reps):
                    choice = obj if rng.rand() < p else dist
                    rows.append({'image_id': iid, 'sample_obj': obj, 'dist_obj': dist, 'choice': choice})
    return pd.DataFrame(rows), pd.DataFrame(conds), objs


def test_choices_to_assembly_coords():
    _, conds, _ = _synthetic()
    conds['choice'] = conds['sample_obj']
    asm = B.choices_to_assembly(conds)
    assert asm.dims == ('presentation',)
    # in xarray 2022.3 these are MultiIndex levels on 'presentation', not top-level coords
    names = set(asm.indexes['presentation'].names)
    for c in ('stimulus_id', 'sample_obj', 'dist_obj', 'truth'):
        assert c in names
    assert (asm['truth'].values == asm['sample_obj'].values).all()


def test_a_text_column_goes_into_the_assembly_as_a_numpy_array(monkeypatch):
    """On pandas 3 ``.values`` of a text column is a pandas array, which a later xarray cannot index. pandas 2.3 has
    that text dtype behind an option."""
    _, conds, _ = _synthetic()
    expected, given = B.choices_to_assembly(conds.assign(choice=conds['sample_obj'])), {}

    def keep(values, coords, dims):
        given.update({name: column for name, (_, column) in coords.items()}, values=values)
        return type(expected)(values, coords=coords, dims=dims)
    monkeypatch.setattr(B, 'BehavioralAssembly', keep)
    with pd.option_context('future.infer_string', True):
        _, conds, _ = _synthetic()
        assert isinstance(conds['sample_obj'].dtype, pd.StringDtype)
        found = B.choices_to_assembly(conds.assign(choice=conds['sample_obj']))
    assert all(type(column) is np.ndarray and column.dtype == object for column in given.values()), given
    assert found.identical(expected)


def test_random_scores_near_zero_and_copy_scores_higher():
    human_df, conds, _ = _synthetic(seed=1)
    rng = np.random.RandomState(7)

    rand = conds.copy()
    flip = rng.rand(len(rand)) < 0.5
    rand['choice'] = np.where(flip, rand['sample_obj'], rand['dist_obj'])

    # model copies the human-majority choice per condition
    maj = (human_df.assign(cs=(human_df['choice'] == human_df['sample_obj']).astype(float))
           .groupby(['image_id', 'sample_obj', 'dist_obj'])['cs'].mean().reset_index())
    maj['choice'] = np.where(maj['cs'] >= 0.5, maj['sample_obj'], maj['dist_obj'])
    copy = maj[['image_id', 'sample_obj', 'dist_obj', 'choice']]

    r_rand = B.score_choices(rand, human_df=human_df, metric_name='i2n', repetitions=5)
    r_copy = B.score_choices(copy, human_df=human_df, metric_name='i2n', repetitions=5)

    assert np.isfinite(r_rand['raw']) and np.isfinite(r_copy['raw'])
    assert abs(r_rand['raw']) < 0.2          # random ~ 0
    assert r_copy['raw'] > r_rand['raw'] + 0.1   # copying humans clearly beats random


def test_two_afc_model_runs_through_participate():
    """A subject with an answer part answers through participate; trials that share an
    image (both sides of one condition) stay separate because the driver joins
    answers to its own trial table by the trial stimulus_id."""
    from brainscore import BrainScoreModel
    from brainscore.tools.rajalingham2018_2afc.score_2afc import INSTRUCTION_DIRECT, run_trials
    stim = pd.DataFrame([
        {'stimulus_id': 'trial_00000L', 'image_path': 'm0', 'image_id': 'img0',
         'sample_obj': 'wrench', 'dist_obj': 'rhino', 'left_obj': 'wrench', 'right_obj': 'rhino'},
        {'stimulus_id': 'trial_00000R', 'image_path': 'm1', 'image_id': 'img0',
         'sample_obj': 'wrench', 'dist_obj': 'rhino', 'left_obj': 'rhino', 'right_obj': 'wrench'},
    ])
    model = BrainScoreModel('left', in_channels={'vision:image'},
                            answer=lambda stimulus_row, instruction, label_set: 'LEFT')
    assert set(model.in_channels) == {'vision:image', 'instruction', 'control'}
    choices = run_trials(model, stim, INSTRUCTION_DIRECT)
    assert list(choices['choice']) == ['wrench', 'rhino']
    assert list(choices['image_id']) == ['img0', 'img0']
    assert list(choices['left_obj']) == ['wrench', 'rhino']


def test_the_csv_files_are_read_from_the_data_plugin():
    from brainscore.data import rajalingham2018_2afc as data
    assert data.TRIALS_CSV.is_file() and data.TOKENS_CSV.is_file()
    assert B.TRIALS_CSV == data.TRIALS_CSV
    assert len(B.load_trials()) == 5018 and len(B.load_tokens()) == 24


def _tiny_clip():
    """A tiny untrained CLIP network: no weights are downloaded."""
    import torch
    import transformers
    config = transformers.CLIPConfig(
        text_config=dict(vocab_size=32, hidden_size=8, intermediate_size=16, num_hidden_layers=1,
                         num_attention_heads=2, max_position_embeddings=32),
        vision_config=dict(image_size=8, patch_size=4, hidden_size=8, intermediate_size=16,
                           num_hidden_layers=1, num_attention_heads=2),
        projection_dim=4)
    torch.manual_seed(0)
    return transformers.CLIPModel(config).eval()


def test_similarity_chooser_picks_the_token_that_is_the_sample(monkeypatch, tmp_path):
    """The CLIP chooser embeds through the network on every transformers release."""
    import torch
    import transformers
    from PIL import Image
    from brainscore.tools.rajalingham2018_2afc import score_2afc
    network = _tiny_clip()

    class _Pixels(dict):
        def to(self, device):
            return _Pixels({key: value.to(device) for key, value in self.items()})

    class _Processor:
        def __call__(self, images, return_tensors):
            array = np.asarray(images, dtype=np.float32) / 255
            return _Pixels(pixel_values=torch.from_numpy(array).permute(2, 0, 1)[None])

    monkeypatch.setattr(transformers.CLIPModel, 'from_pretrained', staticmethod(lambda _, **kwargs: network))
    monkeypatch.setattr(transformers.CLIPProcessor, 'from_pretrained', staticmethod(lambda _: _Processor()))
    monkeypatch.setattr(score_2afc, 'pin_image_processor', lambda processor, _: processor)
    monkeypatch.setattr(score_2afc, 'select_device', lambda device=None: torch.device('cpu'))
    paths = []
    for seed in range(2):
        path = tmp_path / f'{seed}.png'
        Image.fromarray(np.random.RandomState(seed).randint(0, 255, (8, 8, 3), dtype=np.uint8)).save(path)
        paths.append(str(path))
    # The features the chooser takes: the output of the projection, read by a hook.
    taken = []
    network.visual_projection.register_forward_hook(lambda module, args, output: taken.append(output.clone()))
    choose, _ = score_2afc.build_similarity_chooser('tiny')
    assert choose({'sample_path': paths[0], 'left_path': paths[1], 'right_path': paths[0]}) == 'RIGHT'
    assert choose({'sample_path': paths[1], 'left_path': paths[1], 'right_path': paths[0]}) == 'LEFT'
    taken = list(taken)
    assert len(taken) == 2                                    # one for each picture: the rest from the cache
    if int(transformers.__version__.split('.')[0]) < 5:      # a tensor on transformers 4 only
        processor = _Processor()
        with torch.no_grad():
            for path, features in zip(paths, taken):
                pixels = processor(images=Image.open(path).convert('RGB'), return_tensors='pt')
                assert torch.equal(features, network.get_image_features(**pixels))
