"""Which step moves ``parametrizations.weight.original0`` of the random wav2vec2 between torch releases.

  python fact1_weight_norm.py dump OUT.pt      states made by this torch release (torch and numpy only)
  python fact1_weight_norm.py compare REF.pt   compare this release with the frozen fixture and with REF.pt
"""
import ast
import json
import platform
import sys
from pathlib import Path
from types import SimpleNamespace

import torch

ROOT = Path(__file__).resolve().parents[1]
G = 'encoder.pos_conv_embed.conv.parametrizations.weight.original0'
V = 'encoder.pos_conv_embed.conv.parametrizations.weight.original1'
# The values of facebook/wav2vec2-base that the state builder reads (the defaults of Wav2Vec2Config).
BASE = dict(hidden_size=768, num_hidden_layers=12, num_attention_heads=12, intermediate_size=3072,
            conv_dim=(512,) * 7, conv_stride=(5, 2, 2, 2, 2, 2, 2), conv_kernel=(10, 3, 3, 3, 3, 2, 2),
            num_conv_pos_embeddings=128, num_conv_pos_embedding_groups=16)


def state_builder():
    """``_random_wav2vec2_state`` of the product file, taken by its source: no Brain-Score import."""
    tree = ast.parse((ROOT / 'brainscore' / 'models' / '_shared.py').read_text())
    function = next(node for node in tree.body
                    if isinstance(node, ast.FunctionDef) and node.name == '_random_wav2vec2_state')
    space = {}
    exec(compile(ast.Module([function], []), '_shared.py', 'exec'), space)
    return space['_random_wav2vec2_state']


def config_of(values, conv_bias):
    rest = dict(num_feat_extract_layers=len(values['conv_dim']), conv_bias=conv_bias, feat_extract_norm='group',
                do_stable_layer_norm=False, add_adapter=False, mask_time_prob=0.05, mask_feature_prob=0.0,
                initializer_range=0.02)
    return SimpleNamespace(**{**rest, **values})


def fixture():
    return json.loads((ROOT / 'tests' / 'fixtures' / 'wav2vec2-tiny-seed0.json').read_text())


def states():
    build = state_builder()
    tiny = fixture()['config']
    return {'tiny-False': build(config_of(tiny, False)), 'tiny-True': build(config_of(tiny, True)),
            'base': build(config_of(tiny if '--tiny' in sys.argv else BASE, False))}


def difference(new, old):
    new, old = new.double(), old.double()
    gap = (new - old).abs()
    relative = (gap / old.abs().clamp_min(1e-300)).max().item() if gap.any() else 0.0
    return f'abs {gap.max().item():.3e}  rel {relative:.3e}  differ {int((gap > 0).sum())}/{gap.numel()}'


def compare_states(title, new, old):
    print(f'-- {title}')
    assert new.keys() == old.keys()
    equal = 0
    for key in new:
        if torch.equal(new[key], old[key]):
            equal += 1
        else:
            print(f'   {key}: {difference(new[key], old[key])}')
    print(f'   bit-equal keys: {equal} of {len(new)}')


def norm_steps(title, v, old_g):
    """The norm step alone, on one fixed ``v``: this release against the g of torch 2.6.0."""
    print(f'-- norm step alone, {title}: v {tuple(v.shape)}')
    flat = v.contiguous().view(-1, v.shape[-1])
    exact = flat.double().pow(2).sum(0).sqrt()
    ways = {
        'torch.norm_except_dim(v, 2, 2)': torch.norm_except_dim(v, 2, 2).flatten(),
        'flat.norm(2, 0)': flat.norm(2, 0),
        'linalg.vector_norm(flat, dim=0)': torch.linalg.vector_norm(flat, dim=0),
        'vector_norm(flat.t().contiguous(), dim=1)': torch.linalg.vector_norm(flat.t().contiguous(), dim=1),
        'flat.pow(2).sum(0).sqrt()': flat.pow(2).sum(0).sqrt(),
        'float64 norm, rounded': exact.float(),
    }
    running = torch.zeros(flat.shape[1])
    for row in flat:
        running = running + row * row
    ways['sequential float32 sum of squares'] = running.sqrt()
    print(f'   g of torch 2.6.0 against the exact norm: {difference(old_g.flatten(), exact)}')
    for name, value in ways.items():
        print(f'   {name}: to 2.6.0 [{difference(value, old_g.flatten())}]  to exact [{difference(value, exact)}]')


def forward(values, conv_bias, new, old):
    """One pass on fixed random input with each state: every hidden state, on this release."""
    from transformers import Wav2Vec2Config, Wav2Vec2Model
    config = Wav2Vec2Config(**values, conv_bias=conv_bias)
    sound = torch.randn(2, 16000, generator=torch.Generator().manual_seed(1))
    results, weights = [], []
    for state in (new, old, {**old, G: new[G]}):
        model = Wav2Vec2Model(config)
        model.load_state_dict(state)
        model = model.eval()
        weights.append(model.encoder.pos_conv_embed.conv.weight.detach().clone())
        with torch.no_grad():
            output = model(sound, output_hidden_states=True)
        results.append([output.extract_features, *output.hidden_states])
    print(f'   composed weight, all new against all old: {difference(weights[0], weights[1])}')
    print(f'   composed weight, only original0 new:      {difference(weights[2], weights[1])}')
    for title, side in (('all new', 0), ('only original0 new', 2)):
        gaps = [(a - b).abs().max().item() for a, b in zip(results[side], results[1])]
        scale = [b.abs().max().item() for b in results[1]]
        print(f'   activations, {title}: greatest abs by layer {["%.2e" % gap for gap in gaps]}')
        print(f'      greatest value by layer {["%.2e" % value for value in scale]}')


def main():
    print(f'torch {torch.__version__}  python {platform.python_version()}  {platform.system()} {platform.machine()}  '
          f'threads {torch.get_num_threads()}  cpu capability {torch.backends.cpu.get_cpu_capability()}')
    made = states()
    if sys.argv[1] == 'dump':
        torch.save(made, sys.argv[2])
        return
    frozen = {name: {key: torch.tensor(item['values'], dtype=torch.float32).reshape(item['shape'])
                     for key, item in fixture()['states'][f'conv_bias={name.split("-")[1]}'].items()}
              for name in ('tiny-False', 'tiny-True')}
    old = torch.load(sys.argv[2])
    for name in frozen:
        compare_states(f'{name}: this release against the fixture (2.6.0, Darwin arm64)', made[name], frozen[name])
        compare_states(f'{name}: 2.6.0 on this machine against the fixture', old[name], frozen[name])
    compare_states('wav2vec2-base size: this release against 2.6.0 on this machine', made['base'], old['base'])
    for name in frozen:
        norm_steps(name, frozen[name][V], frozen[name][G])
    norm_steps('base', old['base'][V], old['base'][G])
    default = torch.get_num_threads()
    for threads in (1, 2, default):
        torch.set_num_threads(threads)
        print(f'-- threads {threads}: norm_except_dim base '
              f'{difference(torch.norm_except_dim(old["base"][V], 2, 2), old["base"][G])}')
    torch.set_num_threads(default)
    if '--no-forward' not in sys.argv:
        tiny = fixture()['config']
        for name in frozen:
            print(f'-- forward {name}')
            forward(tiny, name == 'tiny-True', made[name], frozen[name])
        print('-- forward base size')
        forward(tiny if '--tiny' in sys.argv else BASE, False, made['base'], old['base'])


main()
