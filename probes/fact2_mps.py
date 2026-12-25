"""Which torch operation gives a wrong value on the Apple GPU (torch only, no Brain-Score import)."""
import itertools
import platform

import torch
from torch.nn import functional as F

INDICES = [4, 0, 2]


def gap(result, expected):
    result = result.detach().cpu()
    if result.shape != expected.shape:
        return f'SHAPE {tuple(result.shape)}'
    expected = expected.detach().double()
    worst = (result.double() - expected).abs().max().item()
    # Relative to the greatest value: float32 rounding of a sum over 768 terms stays far below 1e-4.
    return f'{"ok   " if worst <= 1e-4 * expected.abs().max().item() else "WRONG"} {worst:.3e}'


def wrong(result, expected):
    return gap(result, expected)[:5] == 'WRONG'


def linear_steps():
    torch.manual_seed(0)
    module, x = torch.nn.Linear(5, 7), torch.randn(3, 5)
    w, b = module.weight.detach().clone(), module.bias.detach().clone()
    expected = module(x).detach()
    xm, wm, bm = x.to('mps'), w.to('mps'), b.to('mps')
    print('-- the parts of the failing test, each from a correct input')
    print('copy of x, w, b to mps and back  ', gap(xm, x), gap(wm, w), gap(bm, b))
    print('F.linear(x, w, b)                ', gap(F.linear(xm, wm, bm), expected))
    print('F.linear(x, w)                   ', gap(F.linear(xm, wm), x @ w.t()))
    print('x @ w.t()                        ', gap(xm @ wm.t(), x @ w.t()))
    print('x @ w.t() + b                    ', gap(xm @ wm.t() + bm, expected))
    print('addmm(b, x, w.t())               ', gap(torch.addmm(bm, xm, wm.t()), expected))
    module = module.to('mps')
    print('Linear.to(mps)(x), with grad     ', gap(module(xm), expected))
    with torch.no_grad():
        print('Linear.to(mps)(x), no grad       ', gap(module(xm), expected))
        print('Linear.to(mps)(x), again         ', gap(module(xm), expected))
        print('Linear.to(mps)(x).clone()        ', gap(module(xm).clone(), expected))
    index, indexm = torch.tensor(INDICES), torch.tensor(INDICES, device='mps')
    y, ym = expected, expected.to('mps')
    print('clone                            ', gap(ym.clone(), y))
    print('movedim(-1, -1)                  ', gap(torch.movedim(ym, -1, -1), y))
    picked = y.index_select(-1, index)
    print('index_select(-1)                 ', gap(ym.index_select(-1, indexm), picked))
    print('index_select(-1) * 2 + 1         ', gap(ym.index_select(-1, indexm) * 2 + 1, picked * 2 + 1))
    changed = y.clone().index_copy(-1, index, picked * 2 + 1)
    values = (picked * 2 + 1).to('mps')
    result = ym.clone(); result[..., indexm] = values
    print('clone()[..., idx] = values       ', gap(result, changed))
    result = ym.clone(); result[:, indexm] = values
    print('clone()[:, idx] = values         ', gap(result, changed))
    result = ym.clone(); result.index_put_((torch.arange(3, device='mps')[:, None], indexm), values)
    print('index_put_ with two index tensors', gap(result, changed))
    result = ym.clone(); result.scatter_(1, indexm.expand(3, 3), values)
    print('scatter_                         ', gap(result, changed))
    try:
        print('index_copy                       ', gap(ym.clone().index_copy(-1, indexm, values), changed))
    except Exception as error:
        print('index_copy                        raises', type(error).__name__)
    result = ym.clone().index_fill_(-1, indexm, 0)
    print('index_fill_                      ', gap(result, y.clone().index_fill_(-1, index, 0)))
    with torch.no_grad():
        live = module(xm)
        print('live output .clone()             ', gap(live.clone(), y))
        result = live.clone(); result[..., indexm] = live.index_select(-1, indexm) * 2 + 1
        print('whole chain, no hook             ', gap(result, changed))
        print('movedim of the result            ', gap(torch.movedim(result, -1, -1).reshape(3, 7), changed))
    print('result on mps\n', result.cpu(), '\nexpected\n', changed)


def sweeps():
    generator = torch.Generator().manual_seed(0)
    draw = lambda *shape: torch.randn(*shape, generator=generator)
    print('-- linear, sweep over batch, in, out (bias yes and no)')
    cases = bad = 0
    for batch, size, out in itertools.product((1, 2, 3, 4, 7, 16, 33), (1, 2, 3, 5, 8, 17, 64, 768), (1, 2, 3, 7, 8, 64, 513)):
        x, w, b = draw(batch, size), draw(out, size), draw(out)
        for name, bias in (('bias', b), ('none', None)):
            cases += 1
            good = F.linear(x, w, bias)
            if wrong(F.linear(x.to('mps'), w.to('mps'), None if bias is None else bias.to('mps')), good):
                bad += 1
                if bad <= 40:
                    print('   wrong:', name, 'batch', batch, 'in', size, 'out', out)
    print(f'   {bad} of {cases} wrong')
    print('-- index assignment on the last axis, sweep over rows, width, number of indices')
    cases = bad = 0
    for rows, width, count in itertools.product((1, 2, 3, 7, 32), (3, 5, 7, 8, 64, 768), (1, 2, 3, 5, 33)):
        if count > width:
            continue
        base, index, values = draw(rows, width), torch.randperm(width, generator=generator)[:count], draw(rows, count)
        good = base.clone(); good[..., index] = values
        for name in ('ellipsis', 'slice'):
            cases += 1
            result = base.to('mps').clone()
            result[(..., index.to('mps')) if name == 'ellipsis' else (slice(None), index.to('mps'))] = values.to('mps')
            if wrong(result, good):
                bad += 1
                if bad <= 40:
                    print('   wrong:', name, 'rows', rows, 'width', width, 'count', count)
    print(f'   {bad} of {cases} wrong')
    print('-- the hook chain on a live linear output (clone, select, assign), 2 and 3 axes')
    for shape, size, out in (((3,), 5, 7), ((1,), 5, 7), ((8,), 64, 64), ((32,), 768, 3072), ((2, 5), 8, 7),
                             ((2, 50), 768, 768), ((2, 50), 768, 3072)):
        layer, x = torch.nn.Linear(size, out), draw(*shape, size)
        index = torch.randperm(out, generator=generator)[:3]
        with torch.no_grad():
            plain = layer(x)
            good = plain.clone(); good[..., index] = plain[..., index] * 2 + 1
            layer = layer.to('mps')
            live = layer(x.to('mps'))
            copy = live.clone()
            result = live.clone(); result[..., index.to('mps')] = live.index_select(-1, index.to('mps')) * 2 + 1
        print(f'   {shape} in {size} out {out}: linear {gap(live, plain)} | clone {gap(copy, plain)} | chain {gap(result, good)}')


print(f'torch {torch.__version__}  python {platform.python_version()}  macOS {platform.mac_ver()[0]}  '
      f'mps {torch.backends.mps.is_available()}')
if hasattr(torch.backends.mps, 'get_name'):
    print('gpu', torch.backends.mps.get_name())
linear_steps()
sweeps()
