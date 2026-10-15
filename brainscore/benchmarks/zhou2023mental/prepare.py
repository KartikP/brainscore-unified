"""Prepare an auditable released-code reconstruction; never download model weights.

Run with ``python -m brainscore.benchmarks.zhou2023mental.prepare --help``.
Source files are fetched only from the pinned upstream commit. They remain
outside the installed package, together with rendered videos and checksums.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
from urllib.request import urlopen

from brainscore.harnesses.eml import ProtocolError
from brainscore.data.zhou2023mental.data import load_bundle
from .protocol import SOURCE_REVISION


TASKS = ('exp1_selection', 'exp1_pred_resp', 'exp2_selection', 'exp2_pred_resp',
         'exp3_pred', 'exp3_resp')
TEXTURES = ('brick.png', 'ground.png', 'table_leg.png', 'table_top.png', 'wallpaper.png')


def source_paths(task):
    engine = ('brick_world.js' if task.startswith('exp3') else 'brick_engine.js'
              if task.startswith('exp2') else 'brick_interface_exp.js'
              if task.endswith('selection') else 'counterfactual_brick.js')
    names = ['templates/trial.html', 'templates/physics_world.html', 'static/js/task.js',
             'static/js/config.js', 'static/json/stim.json',
             'static/lib/Box2dWeb-2.1.a.3.js', f'static/lib/{engine}']
    names += [f'static/images/{name}' for name in TEXTURES]
    names += [f'static/images/stimuli/snapshot_{i}.json' for i in range(5)]
    names += ['static/images/stimuli/example_tower.png']
    if task.endswith('selection'):
        names += ['static/images/stimuli/example_tower_selected.png']
    if task.startswith('exp3'):
        names += ['static/images/brick_special.png', 'static/images/brick_white.png']
    return [f'code/experiments/{task}/{name}' for name in names]


def main_source_paths(task, source):
    if task.endswith('selection'):
        return []
    base = f'code/experiments/{task}/'
    trials = json.loads((source / base / 'static/json/stim.json').read_text())['stim']
    prefix = 'initial_' if task.startswith('exp1') else ''
    return [base + (f'static/stimuli/{t["ID"]}.json' if task.startswith('exp3') else
                    f'static/images/stimuli/{prefix}{t["image"]}.png') for t in trials]


def fetch_sources(destination):
    """Use a revision-specific directory so other source versions cannot collide."""
    def fetch(name):
        path = destination / name
        if path.is_file():
            return
        url = f'https://raw.githubusercontent.com/cicl-stanford/mental_jenga/{SOURCE_REVISION}/{name}'
        with urlopen(url, timeout=60) as response:
            data = response.read()
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + '.tmp')
        temporary.write_bytes(data)
        temporary.replace(path)
    for phase in (0, 1):
        paths = {p for task in TASKS for p in (source_paths(task) if phase == 0 else
                                              main_source_paths(task, destination))}
        with ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(fetch, sorted(paths)))


def render_video(trajectory, textures, output):
    """Rasterize original body poses/textures at 800x600 and 60 physics steps/s.

    Pillow replaces IvanK's browser rasterizer. This is a documented rendering
    adaptation, not a claim of pixel equivalence to a participant's browser.
    """
    import math
    from PIL import Image
    names = set(TEXTURES) | {b.get('image', 'brick.png') for f in trajectory['frames'] for b in f}
    sprites = {name: Image.open(textures / name).convert('RGBA') for name in names}
    def place(canvas, name, x, y, angle=0):
        sprite = sprites[name]
        sprite = sprite.resize((round(sprite.width * 1.05), round(sprite.height * 1.05)),
                               Image.Resampling.BICUBIC)
        sprite = sprite.rotate(-math.degrees(angle), resample=Image.Resampling.BICUBIC,
                               expand=True)
        canvas.alpha_composite(sprite, (round(x * 100 - sprite.width / 2),
                                        round(y * 100 - sprite.height / 2)))
    background = sprites['wallpaper.png'].resize((800, 600)).copy()
    for name, x, y in [('ground.png', 4, 5.9), ('table_leg.png', 3, 5.4),
                       ('table_leg.png', 5, 5.4), ('table_top.png', 4, 4.92)]:
        place(background, name, x, y)
    def rasterize(poses):
        frame = background.copy()
        for brick in poses:
            if brick['x'] != -5:
                place(frame, brick.get('image', 'brick.png'), brick['x'], brick['y'], brick['angle'])
        return frame.convert('RGB')
    if output.suffix == '.png':
        rasterize(trajectory['frames'][0]).save(output)
        return
    command = ['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
               '-s', '800x600', '-r', str(trajectory['fps']), '-i', '-', '-an',
               '-c:v', 'libx264', '-crf', '18', '-pix_fmt', 'yuv420p', str(output)]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as process:
        try:
            for poses in trajectory['frames']:
                process.stdin.write(rasterize(poses).tobytes())
        finally:
            process.stdin.close()
        if process.wait():
            raise ProtocolError('Warm-up video encoding failed')


def _jsonl(path, values):
    path.write_text(''.join(json.dumps(v, ensure_ascii=False) + '\n' for v in values))


def validate_exp3_mapping(study, source, definition, ordinal):
    """Check identity evaluator-side; no symbolic geometry is shown to subjects."""
    authored = json.loads(source.read_text())
    mapped = json.loads((study / 'exp3/symbolic_representation' / f'exp3_{ordinal:02d}.json').read_text())
    keys = ('name', 'x', 'y', 'angle')
    if [{k: b[k] for k in keys} for b in authored] != [{k: b[k] for k in keys} for b in mapped]:
        raise ProtocolError(f'Original/EML tower geometry differs at exp3 trial {ordinal}')
    if not mapped[definition['a']].get('is_black') or not mapped[definition['b']].get('is_white'):
        raise ProtocolError(f'Original/EML colored brick mapping differs at exp3 trial {ordinal}')


def prepare(study, output, source):
    from bs4 import BeautifulSoup, Comment
    if output.exists():
        raise ProtocolError(f'Output already exists; choose a new directory: {output}')
    if not shutil.which('node') or not shutil.which('ffmpeg'):
        raise ProtocolError('Preparation requires Node.js and ffmpeg')
    fetch_sources(source)
    for experiment in (1, 2, 3):
        shutil.copytree(study / f'exp{experiment}', output / f'exp{experiment}')
        bundle = load_bundle(experiment, output)
        root = output / 'original' / f'exp{experiment}'
        root.mkdir(parents=True)
        shutil.copytree(bundle['root'] / 'assets', root / 'assets')
        trials = [deepcopy(t) for t in bundle['trials']
                  if t.get('metadata', {}).get('role') != 'comprehension']
        trial_map = {t['id']: t for t in trials}
        config = deepcopy(bundle['config'])
        instructions, warmups, sources, render_info = [], {}, {}, {}
        for flow in config['experimentFlow']:
            condition = flow['condition']
            task = (f'exp{experiment}_selection' if condition == 'selection' else
                    f'exp{experiment}_pred_resp' if experiment < 3 else
                    f'exp3_{"pred" if condition == "prediction" else "resp"}')
            task_root = source / 'code' / 'experiments' / task
            for name in source_paths(task) + main_source_paths(task, source):
                sources[name] = hashlib.sha256((source / name).read_bytes()).hexdigest()
            soup = BeautifulSoup((task_root / 'templates/trial.html').read_text(), 'html.parser')
            for comment in soup.find_all(string=lambda s: isinstance(s, Comment)):
                comment.extract()
            index = 1 if experiment < 3 and condition == 'responsibility' else 0
            instruction = soup.find(id=f'instructions-training-{index}')
            prefix = f'{condition}_'
            # Keep text and examples in source DOM order, including figure captions.
            images = instruction.find_all('img')
            for number, img in enumerate(images):
                relative = f'assets/{task}_example_{number}.png'
                shutil.copyfile(task_root / img['src'], root / relative)
                img.replace_with(f'\n[Example image {number + 1}]\n')
                instructions.append({'id': prefix + f'example_{number}', 'type': 'instruction',
                                     'text': '', 'media_url': [relative]})
            for button in instruction.find_all('button'):
                button.decompose()
            instructions.append({'id': prefix + 'instructions', 'type': 'instruction',
                                 'text': instruction.get_text(' ', strip=True)})
            # Text includes figure references; image events follow in their original order.
            intro_ids = [prefix + 'instructions'] + [prefix + f'example_{i}' for i in range(len(images))]
            practice = soup.find(id='practice')
            for button in practice.find_all('button'):
                button.decompose()
            instructions.append({'id': prefix + 'practice', 'type': 'instruction',
                                 'text': practice.get_text(' ', strip=True)})
            practice_ids = [prefix + 'practice']
            warmups[condition] = []
            for number in range(5):
                relative = f'assets/{task}_warmup_{number}.mp4'
                path = root / relative
                if not path.exists():
                    result = subprocess.run(['node', str(Path(__file__).with_name('_simulate.js')),
                                             str(source), task, str(number)],
                                            check=True, capture_output=True, text=True)
                    trajectory = json.loads(result.stdout)
                    render_video(trajectory, task_root / 'static/images', path)
                    render_info[relative] = {'fps': trajectory['fps'],
                                             'frames': len(trajectory['frames'])}
                warmups[condition].append(relative)
                sid = prefix + f'warmup_{number}'
                instructions.append({'id': sid, 'type': 'instruction', 'text': '', 'media_url': [relative]})
                practice_ids.append(sid)
            check = soup.find(id='comprehension_check' if experiment == 3 else 'comprehension')
            questions = []
            for number, paragraph in enumerate(check.find_all('p')):
                inputs = paragraph.find_all('input')
                if not inputs:
                    continue
                options = [i['value'] for i in inputs]
                prompt = str(paragraph).split('<input', 1)[0]
                q = {'prompt': prompt, 'tag': f'check_{number}', 'type': 'multi-choice',
                     'option': options, 'required': True, 'randomize_order': False}
                if experiment == 3:
                    q['answer'] = options.index('red' if 'red' in options else 'stable')
                questions.append(q)
            check_id = prefix + 'check'
            feedback = soup.find(id='comprehension_check_fail')
            if feedback:
                for button in feedback.find_all('button'):
                    button.decompose()
            instructions.append({'id': check_id,
                                 'type': 'comprehension_quiz' if experiment == 3 else 'postcheck',
                                 'queries': questions, 'stimuli': [],
                                 'feedback': feedback.get_text(' ', strip=True) if feedback else None})
            task_definition = json.loads((task_root / 'static/json/stim.json').read_text())
            questions_source = task_definition['questions']
            for sequence in flow['sequences']:
                main = [sid for block in sequence['blocks'] for sid in block if sid in trial_map]
                sequence['blocks'] = [intro_ids + ([check_id] if experiment == 3 else []) + practice_ids,
                                      main] + ([] if experiment == 3 else [[check_id]])
                for sid in main:
                    q = trial_map[sid]['queries'][0]
                    q['prompt'] = questions_source[index]['q']
                    if condition == 'selection':
                        q['prompt'] += ('\nUse the displayed brick numbers to encode your selections. '
                                        'Continuing without selecting any bricks is an all-zero vector; '
                                        'the None option is an equivalent explicit empty selection.')
                    else:
                        # Original Continue requires moving the slider, even at zero.
                        q['required'] = True
                        ordinal = int(sid.rsplit('_', 1)[1])
                        definition = task_definition['stim'][ordinal - 1]
                        relative = f'assets/{task}_trial_{ordinal}.png'
                        path = root / relative
                        if not path.exists():
                            if experiment < 3:
                                prefix_image = 'initial_' if experiment == 1 else ''
                                shutil.copyfile(task_root / f'static/images/stimuli/{prefix_image}{definition["image"]}.png', path)
                            else:
                                validate_exp3_mapping(study, task_root / f'static/stimuli/{definition["ID"]}.json',
                                                      definition, ordinal)
                                result = subprocess.run(['node', str(Path(__file__).with_name('_simulate.js')),
                                    str(source), task, f'trial:{definition["ID"]}',
                                    str(definition['a']), str(definition['b'])],
                                    check=True, capture_output=True, text=True)
                                render_video(json.loads(result.stdout), task_root / 'static/images', path)
                        trial_map[sid]['stimuli'] = [{'input_type': 'img', 'media_url': [relative]}]
            print(f'Prepared {task}: {condition}', flush=True)
        _jsonl(root / 'trial.jsonl', trials)
        _jsonl(root / 'instruction.jsonl', instructions)
        (root / 'config.json').write_text(json.dumps(config, indent=2))
        files = {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
                 for p in sorted(root.rglob('*')) if p.is_file()}
        manifest = {'source_revision': SOURCE_REVISION, 'sources': sources,
                    'preparation': {'version': 1,
                        'python_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                        'simulator_sha256': hashlib.sha256(Path(__file__).with_name('_simulate.js').read_bytes()).hexdigest(),
                        'node': subprocess.check_output(['node', '--version'], text=True).strip(),
                        'ffmpeg': subprocess.check_output(['ffmpeg', '-version'], text=True).splitlines()[0]},
                    'interpretation': 'released-code flow, not asserted to be the deployed paper version',
                    'adaptations': [
                        'Exactly the first five warmups; optional extra simulations omitted.',
                        'Released flow: exp1/2 post-task check; exp3 comprehension before practice.',
                        'Experiment 3 prediction anchors follow code: not at all / very much.',
                        'Selection images retain EML numbers for click-to-option mapping; slider images use original sources.',
                        'Brick clicks encoded as multi-hot JSON; sliders as numbers; no mouse timing.',
                        'Text and example images serialized; HTML layout and button operation omitted.',
                        'Original Box2D trajectories, Pillow rasterizer, 60 fps H.264; not pixel verified.',
                        'Experiment 3 warmup remove(-1) removes brick 0, as in released code.',
                        'Experiment 2 prediction/responsibility warmup loader path is inconsistent; use released images/stimuli/snapshot files.',
                        'EML permutations instantiate the original randomized main-trial order.',
                        'Demographics omitted; comprehension retries capped by benchmark configuration.',
                    ], 'warmups': warmups, 'rendering': render_info, 'files': files}
        (root / 'provenance.json').write_text(json.dumps(manifest, indent=2))
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--source-cache', type=Path, required=True,
                        help='Directory for this pinned revision only')
    args = parser.parse_args()
    prepare(args.study.resolve(), args.output.resolve(), args.source_cache.resolve())


if __name__ == '__main__':
    main()
