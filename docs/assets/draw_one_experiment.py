"""Draws the animated figure of the README: a person and a model take the same experiment, one task after the other.

    python docs/assets/draw_one_experiment.py              # writes one-experiment-flat.svg and -flat-dark.svg here
    python docs/assets/draw_one_experiment.py 1.3 5.6      # also writes frame-1.3.svg and frame-5.6.svg, still pictures
                                                           # of the light figure at these seconds, to check a change

Needs numpy, scipy, nibabel and nilearn (for the outline of the cortex, the fsaverage5 surface in the nilearn package).
The activity, the choices and the score bars are an illustration: SPOTS, CHOICE and AGREE below, no data.

The motion is CSS only, because GitHub shows the file in an <img>, where no script runs. With "reduce motion" in the
system settings the figure is a still picture of the first task. Browsers and GitHub keep an old copy of a file:
after a change, give the files a new name (NAME below) and change the two paths in README.md.
"""
import sys
from pathlib import Path

import nibabel
import nilearn
import numpy as np
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
NAME = 'one-experiment-flat'
W, H = 1200, 378
C = W // 2                                  # the center: the experiment and the score
HEAD_X, MAP_X, MAP_Y = 106, 342, 226        # the head and the activity map of the person; the model is the mirror image

SLOT, N = 3.0, 6                            # seconds for each task; number of tasks
T = SLOT * N
# The activity of each task, as spots: (position in mm (back to front, low to high), width in mm, height 0 to 1).
SPOTS = [[((-92, 0), 20, 1), ((-58, -18), 17, .85)],                                   # image
         [((-92, -2), 11, .6), ((-42, 4), 17, .9), ((34, 14), 13, .95)],               # text
         [((-18, 4), 18, 1), ((-44, 16), 11, .5)],                                     # sound
         [((-90, 4), 18, .9), ((-66, 12), 15, 1), ((-40, 2), 12, .6)],                 # video
         [((-88, 4), 15, .7), ((-58, 50), 16, .9), ((-12, 54), 14, .9)],               # game
         [((-56, 44), 14, .7), ((34, 34), 18, 1)]]                                     # choice
CHOICE = [(1, 1), (2, 2), (0, 0), (2, 1), (1, 1), (0, 0)]    # the option (0 to 2) of the person and of the model
AGREE = [.8, .66, .72, .48, .6, .7]                          # the length of the score bar (0 to 1)

LIGHT = dict(ink='#1f2328', soft='#59636e', line='#c9d1d9', card='#ffffff')
DARK = dict(ink='#e6edf3', soft='#9aa5b1', line='#3d4651', card='#161b22')
WHITE = '#ffffff'
GREEN, BLUE = np.array([0x45, 0xC5, 0x77]), np.array([0x4D, 0xA5, 0xCE])      # the two colors of the logo

HEAD = ('M52 232 C54 205 46 190 30 170 C4 138 -4 84 26 42 C54 4 112 -10 152 12 C180 28 190 54 188 80 C188 92 192 100 '
        '202 116 C208 126 204 130 192 132 C190 140 194 146 190 152 C192 158 188 162 187 168 C188 186 176 194 156 190 '
        'C142 188 134 194 134 208 L136 232')

_SURFACE = Path(nilearn.__file__).parent / 'datasets/data/fsaverage5/pial_left.gii.gz'
_SIDE = nibabel.load(_SURFACE).darrays[0].data[:, 1:]        # the side view: (back to front, low to high) in mm
_LOW, _HIGH, _TREE = _SIDE.min(0), _SIDE.max(0), cKDTree(_SIDE)


def color(t):
    """Green (0) to blue (1)."""
    return '#%02x%02x%02x' % tuple(np.round(GREEN + (BLUE - GREEN) * np.clip(t, 0, 1)).astype(int))


# ---- the parts -----------------------------------------------------------------------------------------------------

def cortex(cx, cy, width, step, front_right):
    """The dots of a cortex in side view, ``step`` apart: x, y, the depth (0 top, 1 bottom) and the position in mm."""
    scale = width / (_HIGH[0] - _LOW[0])
    height = (_HIGH[1] - _LOW[1]) * scale
    for row, y in enumerate(np.arange(step / 2, height, step * .866)):
        for x in np.arange(step / 2 + (row % 2) * step / 2, width, step):
            position = np.array([_LOW[0] + x / scale, _HIGH[1] - y / scale])
            if _TREE.query(position)[0] <= 2.2:
                yield cx - width / 2 + (x if front_right else width - x), cy - height / 2 + y, y / height, position


def brain_in_head(cx, cy, width=140, step=12, activity=.62):
    return ''.join(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{step * (.2 + .28 * activity):.1f}" fill="{color(depth)}" '
                   f'opacity="{.42 + .58 * activity:.2f}"/>' for x, y, depth, _ in cortex(cx, cy, width, step, True))


def activity_maps(cx, cy, person, seed, width=196, step=8.8):
    """The faint cortex, and for each task its active dots. The map of the person has noise."""
    rng = np.random.default_rng(seed)
    base, active = [], [[] for _ in range(N)]
    for x, y, depth, position in cortex(cx, cy, width, step, person):
        base.append(f'<circle cx="{x:.0f}" cy="{y:.0f}" r="1.9" fill="{color(depth)}"/>')
        for t, spots in enumerate(SPOTS):
            a = sum(h * np.exp(-((position - np.array(c)) ** 2).sum() / (2 * s * s)) for c, s, h in spots)
            a = min(1, a + (rng.normal() * .14 if person else 0))
            if a > .16:
                active[t].append(f'<circle cx="{x:.0f}" cy="{y:.0f}" r="{step * (.2 + .29 * a):.1f}" fill="{color(depth)}"/>')
    return (f'<g opacity=".5">{"".join(base)}</g>'
            + ''.join(f'<g class="m t{t}">{"".join(dots)}</g>' for t, dots in enumerate(active)))


def network(x, y, line):
    """The layers of the model: four columns of four units."""
    columns = [(x - 62, 15), (x - 16, 12), (x + 26, 9.5), (x + 62, 7.5)]       # position, radius
    at = lambda i, r: y + (i - 1.5) * 2.75 * r
    out = [f'<line x1="{x1}" y1="{at(i, r1):.0f}" x2="{x2}" y2="{at(j, r2):.0f}" stroke="{line}"/>'
           for (x1, r1), (x2, r2) in zip(columns, columns[1:]) for i in range(4) for j in range(4)]
    out += [f'<circle class="l d{c + 1}" cx="{cx}" cy="{at(i, r):.1f}" r="{r}" fill="{color(i / 3)}"/>'
            for c, (cx, r) in enumerate(columns) for i in range(4)]
    return ''.join(out)


def task_tiles():
    """Six tiles, one for each kind of task, in the order of SPOTS."""
    pen = f'stroke="{WHITE}" stroke-width="4" fill="none" stroke-linecap="round" stroke-linejoin="round"'
    icons = [
        f'<circle cx="11" cy="-10" r="5" fill="{WHITE}"/><path d="M-20 16 L-7 -6 L2 8 L8 1 L20 16Z" fill="{WHITE}"/>',  # image
        f'<path d="M-17 -13 H17 M-17 0 H17 M-17 13 H5" {pen}/>',                                                  # text
        f'<path d="M-20 -4 V4 M-10 -12 V12 M0 -19 V19 M10 -10 V10 M20 -5 V5" {pen}/>',                            # sound
        f'<path d="M-11 -17 L18 0 L-11 17Z" fill="{WHITE}" stroke="{WHITE}" stroke-width="3" stroke-linejoin="round"/>',  # video
        f'<rect x="-22" y="-13" width="44" height="26" rx="13" fill="{WHITE}"/><path d="M-16 0 H-6 M-11 -5 V5" '
        f'stroke="TILE" stroke-width="3.5" stroke-linecap="round"/><circle cx="8" cy="4" r="3.2" fill="TILE"/>'
        f'<circle cx="14" cy="-4" r="3.2" fill="TILE"/>',                                                         # game
        f'<circle cx="-13" cy="-11" r="5.5" fill="{WHITE}"/><path d="M0 -11 H18" {pen}/><circle cx="-13" cy="11" r="4.5" '
        f'fill="none" stroke="{WHITE}" stroke-width="3"/><path d="M0 11 H18" {pen}/>',                             # choice
    ]
    out = []
    for t, icon in enumerate(icons):
        column, row = t % 3, t // 3
        fill = color(column * .22 + row * .5)
        out.append(f'<g class="tile t{t}"><g transform="translate({(column - 1) * 72},{(row - .5) * 84:g})">'
                   f'<rect x="-30" y="-34" width="60" height="68" rx="13" fill="{fill}"/>{icon.replace("TILE", fill)}</g></g>')
    return ''.join(out)


# ---- the motion ----------------------------------------------------------------------------------------------------

def css(at=None):
    """The style sheet. Class t0 to t5: the task of an element; d0 to d4: a small delay, so that the layers light up one
    after the other; p1 to p3: the pulse on the arrows (experiment, activity, score). ``at``: stop at this second."""
    def slot(*stops):       # key frames of one task: (part of its slot, value); hidden in the slots of the other tasks
        return ''.join(f'{100 * s / N:.2f}%{{{v}}}' for s, v in stops) + f'100%{{{stops[-1][1]}}}'

    def pulse(start, shown, end, hidden):       # percent of one slot
        return (f'0%,{start}%{{opacity:0;stroke-dashoffset:16}}{shown}%{{opacity:1}}{end}%{{opacity:1;stroke-dashoffset:-84}}'
                f'{hidden}%,100%{{opacity:0;stroke-dashoffset:-84}}')
    off, on, short, full = 'opacity:0', 'opacity:1', 'transform:scaleX(0)', 'transform:scaleX(1)'
    rules = f'''
.tile{{animation:tile {T}s infinite both}}.m{{opacity:0;animation:map {T}s infinite both}}.b{{opacity:0;animation:beh {T}s infinite both}}
.s{{transform:scaleX(0);transform-box:fill-box;transform-origin:left;animation:bar {T}s infinite both}}
.m.t0,.b.t0{{opacity:1}}.s.t0{{transform:scaleX(1)}}
.p{{opacity:0;stroke-dasharray:16 300;stroke-linecap:round;stroke-width:6;fill:none;stroke:#45c577}}
.p1{{animation:p1 {SLOT}s infinite both}}.p2{{animation:p2 {SLOT}s infinite both}}.p3{{animation:p3 {SLOT}s infinite both}}
.l{{transform-box:fill-box;transform-origin:center;animation:lay {SLOT}s infinite both}}
.lh{{transform-box:fill-box;transform-origin:center;animation:layh {SLOT}s infinite both}}
.score{{transform-box:fill-box;transform-origin:center;animation:score {SLOT}s infinite both}}
@keyframes tile{{{slot((0, 'opacity:.3'), (.08, on), (.92, on), (1, 'opacity:.3'))}}}
@keyframes map{{{slot((0, off), (.42, off), (.56, on), (.92, on), (1, off))}}}
@keyframes beh{{{slot((0, off), (.5, off), (.6, on), (.92, on), (1, off))}}}
@keyframes bar{{{slot((0, short), (.74, short), (.86, full), (.96, full), (1, short))}}}
@keyframes p1{{{pulse(4, 6, 20, 22)}}}
@keyframes p2{{{pulse(38, 39, 47, 49)}}}
@keyframes p3{{{pulse(58, 60, 75, 77)}}}
@keyframes lay{{0%,12%{{transform:scale(1)}}18%{{transform:scale(1.22)}}28%,100%{{transform:scale(1)}}}}
@keyframes layh{{0%,12%{{transform:scale(1)}}20%{{transform:scale(1.07)}}34%,100%{{transform:scale(1)}}}}
@keyframes score{{0%,74%{{transform:scale(1)}}82%{{transform:scale(1.06)}}92%,100%{{transform:scale(1)}}}}
@media (prefers-reduced-motion:reduce){{*{{animation:none!important}}}}
'''
    shift = at or 0
    rules += ''.join(f'.t{t}{{animation-delay:{t * SLOT - shift:g}s!important}}' for t in range(N))
    rules += ''.join(f'.d{i}{{animation-delay:{i * .16 - shift:g}s!important}}' for i in range(5))
    if at is not None:
        rules += '*{animation-play-state:paused!important}'
    return '<style>' + rules.replace('\n', '') + '</style>'


# ---- the figure ----------------------------------------------------------------------------------------------------

def draw(ink, soft, line, card, at=None):
    """The SVG text in the given colors; ``at``: a still picture at this second."""
    o = []

    def text(x, y, words, size=20, fill=ink, weight=400, anchor='middle'):
        o.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{fill}" font-weight="{weight}" '
                 f'text-anchor="{anchor}">{words}</text>')

    def box(x, y, width, height, radius, pen=3):        # x: the center
        o.append(f'<rect x="{x - width / 2:g}" y="{y}" width="{width}" height="{height}" rx="{radius}" fill="{card}" '
                 f'stroke="{ink}" stroke-width="{pen}"/>')

    def arrow(d, phase):
        o.append(f'<path d="{d}" fill="none" stroke="{soft}" stroke-width="2.5" marker-end="url(#a)"/>'
                 f'<path class="p p{phase} d0" pathLength="100" d="{d}"/>')

    for x, name in ((HEAD_X, 'Person'), (C, 'Same experiment'), (W - HEAD_X, 'Model')):
        text(x, 26, name, 25, weight=600)
    # the person, the model and the experiment
    o.append(f'<g transform="translate({HEAD_X - 100},54)"><path d="{HEAD}" fill="{card}" stroke="{ink}" stroke-width="3" '
             f'stroke-linecap="round" stroke-linejoin="round"/></g><g class="lh d2">{brain_in_head(HEAD_X - 6, 126)}</g>')
    box(W - HEAD_X, 60, 200, 200, 26)
    o.append(network(W - HEAD_X, 160, line))
    box(C, 42, 184, 134, 18)
    o.append(f'<g transform="translate({C},109) scale(.72)">{task_tiles()}</g>')
    # the activity and the behavior of the person (side 0) and, mirrored, of the model (side 1)
    for side, name in enumerate(('recorded', 'predicted')):
        at_x = (lambda x: W - x) if side else (lambda x: x)
        arrow(f'M{at_x(C - 106)} 109 H{at_x(HEAD_X + 112)}', 1)
        arrow(f'M{at_x(HEAD_X + (112 if side else 92))} {MAP_Y} H{at_x(MAP_X - 106)}', 2)
        o.append(activity_maps(at_x(MAP_X), MAP_Y, person=not side, seed=1 + side))
        text(at_x(MAP_X), 320, f'{name} brain activity', 18, soft)
        arrow(f'M{at_x(MAP_X + 108)} {MAP_Y} H{at_x(C - 92)}', 3)
        text(at_x(MAP_X - 20), 357, 'behavior', 18, soft, anchor='start' if side else 'end')
        x = at_x(MAP_X + 46)
        box(x, 335, 96, 34, 17, pen=2)
        o += [f'<circle cx="{x + (k - 1) * 25}" cy="352" r="7.5" stroke="{color(.5)}" stroke-width="2.5" fill="none"/>'
              for k in range(3)]
        o += [f'<circle class="b t{t}" cx="{x + (CHOICE[t][side] - 1) * 25}" cy="352" r="7.5" fill="{color(.5)}"/>'
              for t in range(N)]
        arrow(f'M{at_x(MAP_X + 106)} 352 H{at_x(C - 60)} Q{at_x(C - 40)} 352 {at_x(C - 40)} 334 V314', 3)
    # the score
    o.append(f'<g class="score d0"><rect x="{C - 82}" y="194" width="164" height="110" rx="24" fill="url(#g)"/>')
    text(C, 226, 'How similar?', 20, WHITE, 600)
    text(C, 259, 'Score', 28, WHITE, 700)
    o.append(f'<rect x="{C - 54}" y="276" width="108" height="10" rx="5" fill="{WHITE}" opacity=".3"/>')
    o += [f'<rect class="s t{t}" x="{C - 54}" y="276" width="{108 * a:.0f}" height="10" rx="5" fill="{WHITE}"/>'
          for t, a in enumerate(AGREE)]
    o.append('</g>')
    defs = (f'<defs><marker id="a" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto">'
            f'<path d="M0 0 L10 5 L0 10Z" fill="{soft}"/></marker><linearGradient id="g" x1="0" y1="0" x2="0" y2="1">'
            f'<stop offset="0" stop-color="#2f9e5c"/><stop offset="1" stop-color="#2f7fa8"/></linearGradient></defs>')
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" '
            f'font-family="-apple-system, \'Segoe UI\', Helvetica, Arial, sans-serif">{css(at)}{defs}{"".join(o)}</svg>\n')


if __name__ == '__main__':
    (HERE / f'{NAME}.svg').write_text(draw(**LIGHT))
    (HERE / f'{NAME}-dark.svg').write_text(draw(**DARK))
    for second in map(float, sys.argv[1:]):
        (HERE / f'frame-{second:g}.svg').write_text(draw(**LIGHT, at=second))
