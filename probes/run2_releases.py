"""Both defects on one torch release, one short line each, then the details of the MPS one (torch only)."""
import platform
import sys

import torch
from torch.nn import functional as F


def minimal(rows=2, dtype=torch.float32):
    """The smallest case: x and w are zero, so the result is the bias, 1. Returns the result on mps."""
    x, w, b = torch.zeros(rows, 1), torch.zeros(1, 1), torch.ones(1)
    return F.linear(*(part.to('mps', dtype) for part in (x, w, b))).flatten().tolist()


def linear_keeps_bias(device):
    """The guard of the repair proposal: one tiny pass, true when the device adds the bias."""
    w, b = torch.zeros(1, 1, device=device), torch.ones(1, device=device)
    return all(bool((F.linear(torch.zeros(rows, 1, device=device), w, b) == 1).all()) for rows in (1, 2))


def norm_line():
    """The norm of one fixed draw of the size of wav2vec2-base, against the exact norm."""
    v = torch.empty(768 * 48, 128).uniform_(-0.144, 0.144, generator=torch.Generator().manual_seed(0))
    exact = v.double().pow(2).sum(0).sqrt()
    got = torch.norm_except_dim(v.view(768, 48, 128), 2, 2).flatten()
    running = torch.zeros(128)
    for row in v:
        running += row * row
    gap = lambda a: ((a.double() - exact).abs() / exact).max().item()
    return f'cpu norm_except_dim to exact, rel {gap(got):.2e} (plain running sum {gap(running.sqrt()):.2e})'


print(f'RELEASE torch {torch.__version__} macOS {platform.mac_ver()[0]} | F.linear(0, 0, 1) on mps, 2 rows '
      f'{minimal()} 1 row {minimal(1)} | guard cpu {linear_keeps_bias("cpu")} mps {linear_keeps_bias("mps")} | {norm_line()}',
      flush=True)
if '--detail' not in sys.argv:
    sys.exit()

worst = lambda a, b: (a.detach().cpu().double() - b.detach().cpu().double()).abs().max().item()
for dtype in (torch.float32, torch.float16, torch.bfloat16):
    print(f'   {dtype}: 2 rows {minimal(2, dtype)}')
layer = torch.nn.Linear(5, 7)
for shape in ((5,), (1, 5), (2, 5), (1, 1, 5), (1, 2, 5), (2, 1, 5), (2, 3, 5), (2, 1, 1, 5)):
    x = torch.randn(*shape)
    good, no_bias = layer.cpu()(x), F.linear(x, layer.cpu().weight)
    got = layer.to('mps')(x.to('mps'))
    print(f'   input {shape}: to cpu {worst(got, good):.1e}  to cpu without bias {worst(got, no_bias):.1e}')
x = torch.randn(3, 5)
grads = []
for device in ('cpu', 'mps'):
    layer = layer.to(device)
    layer.zero_grad()
    (layer(x.to(device)) ** 2).sum().backward()
    grads.append((layer.weight.grad.cpu().clone(), layer.bias.grad.cpu().clone()))
print(f'   gradients: weight {worst(grads[1][0], grads[0][0]):.1e}  bias {worst(grads[1][1], grads[0][1]):.1e}')
modules = {
    'Conv1d': (torch.nn.Conv1d(4, 6, 3), torch.randn(2, 4, 9)),
    'Conv2d': (torch.nn.Conv2d(4, 6, 3), torch.randn(2, 4, 9, 9)),
    'LayerNorm': (torch.nn.LayerNorm(8), torch.randn(2, 4, 8)),
    'MLP of two Linear': (torch.nn.Sequential(torch.nn.Linear(8, 16), torch.nn.GELU(), torch.nn.Linear(16, 8)), torch.randn(4, 8)),
    'TransformerEncoderLayer': (torch.nn.TransformerEncoderLayer(16, 2, 32, batch_first=True), torch.randn(2, 5, 16)),
    'LSTM': (torch.nn.LSTM(8, 8, batch_first=True), torch.randn(2, 5, 8)),
}
first = lambda value: value[0] if isinstance(value, tuple) else value
with torch.no_grad():
    for name, (module, x) in modules.items():
        module = module.eval()
        good = first(module(x))
        print(f'   {name}: mps to cpu {worst(first(module.to("mps")(x.to("mps"))), good):.1e}  (values to {good.abs().max():.1f})')
    x, w, b = torch.randn(3, 5), torch.randn(7, 5), torch.randn(7)
    good = F.linear(x, w, b)
    xm, wm, bm = x.to('mps'), w.to('mps'), b.to('mps')
    print(f'   other forms: F.linear(x, w) + b {worst(F.linear(xm, wm) + bm, good):.1e}  '
          f'addmm {worst(torch.addmm(bm, xm, wm.t()), good):.1e}')
