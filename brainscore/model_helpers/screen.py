"""The channels of a task on a screen, the general act part, and the policy parts of a model that acts on a task
with keys or a pointer and also plays the grid game.

The general act part (``build_act_policy``) is one stated conversion from a model's text reply to acts on
``motor:key`` or ``motor:pointer`` (Contract Rules 4.11, 5.15), the same for every library: the reply is the
catalog's own acts (core's ``MOTOR_ACTS``) as JSON lines, checked by core's ``validate``. A harness sends the
screen and the task rules on the common channels and executes the acts; it brings no parser of its own. The model
builders attach the part (``screen_and_grid_parts``): a model plugin names no library.

A model plugin and a harness both read these, so they live here: a model plugin imports no harness
(Contract Rules 3.8).
"""
import json
from typing import Callable, Optional
from pathlib import Path
import shutil
import tempfile
import weakref

import numpy as np
from brainscore_core.io_catalog import MOTOR_ACTS, validate
from brainscore_core.streaming import StreamEvent
from brainscore._model import parts

__all__ = ['SCREEN_INPUTS', 'SCREEN_FORMS', 'changed_frames', 'requested_act_form', 'build_act_policy',
           'screen_and_grid_parts']

# A task on a screen: the inputs each row sends (the screen, the frames since the last turn in the participant view,
# the task rules, the facts of the turn) and the act forms a subject can act on (Contract Rules 5.15).
SCREEN_INPUTS = ('vision:image', 'vision:video', 'instruction', 'observation')
SCREEN_FORMS = ('motor:key', 'motor:pointer')

# The general act part. Its version names the words and the reader below: a change of either takes a new version.
_CONVERSION = 'reply to motor acts, version 1'
_POSITION_GRID = 1000     # positions on a 0 to 1000 grid of the picture (owner, 2026-12-09)
_TURNS_KEPT = 8           # the earlier turns, as text, in every view (owner, 2026-12-09)
_FRAMES_SHOWN = 4         # the most changed frames of vision:video one turn shows
# What each act of the catalog does, in the part's words. An act of the catalog with no line here is still listed,
# with its fields.
_ACT_WORDS = {
    'press': 'presses KEY; it stays down until its release',
    'release': 'releases KEY',
    'type': 'types TEXT: a press and a release of a key for each character',
    'wait': 'lets MS milliseconds pass',
    'look': 'takes a picture of the screen at that moment, shown to you as ID at your next turn (only when the '
            'task offers it)',
    'move': 'moves the pointer to (X, Y)',
    'down': "presses the pointer's button; it stays down until up",
    'up': "releases the pointer's button",
    'stroke': 'moves the pointer through POINTS, a list of [X, Y], in one smooth movement (optional: "force", '
              'from above 0 to 1)',
}


def changed_frames(video, times, last, most: int):
    """The frames of ``video`` that differ from the frame before them (the first from ``last``), at most
    ``most`` of them, spread evenly: ``[(time ms, frame)]``."""
    if video is None:
        return []
    changed, before = [], last
    for frame, at in zip(video, times):
        if before is None or frame.shape != before.shape or not np.array_equal(frame, before):
            changed.append((at, frame))
        before = frame
    if len(changed) <= most:
        return changed
    return [changed[round(i * (len(changed) - 1) / (most - 1))] for i in range(most)] if most > 1 else changed[-1:]


def requested_act_form() -> str:
    """The act form (``SCREEN_FORMS``) that the running session requests, read from its requested outputs
    (Contract Rules 5.15), for a policy that writes its acts in one form. Outside a session (``process(row)``) no
    output is requested: the policy refuses with this reason."""
    serving = parts.serving_now()
    forms = [channel for channel in serving if channel in SCREEN_FORMS]
    if len(forms) > 1:
        raise ValueError(f'the session requests both act forms {forms}; this policy writes the acts of one form a '
                         'step, so a session requests one of them (Contract Rule 3.7: each act form is its own '
                         'channel, and a channel matches only the same name).')
    if not forms:
        raise ValueError(f'this policy acts on the act form its session requests ({" or ".join(SCREEN_FORMS)}), '
                         f'and the call serves {list(serving) or "no output (outside a session)"}: run a task with '
                         'keys or a pointer in an environment session (environment_session), not by process(row).')
    return forms[0]


def _rules(form: str, grid: Optional[int]) -> str:
    """The part's words for ``form``: the reply's grammar (the catalog's acts) and the position frame."""
    kind = form.split(':')[1]
    lines = [f'You take part in a task. You answer each turn with {"keyboard" if kind == "key" else "pointer"} '
             'acts. Write each act as one JSON object on a line of its own; the acts are done in order. A line with '
             'no { and no [ is not read: you may write your thoughts on such lines. A line with { or [ must be '
             'exactly one JSON object, an act. The acts:']
    for name, (required, _) in MOTOR_ACTS[kind].items():
        fields = ''.join(f', "{field}": {field.upper()}' for field in sorted(required))
        lines.append(f'{{"act": "{name}"{fields}}}: {_ACT_WORDS.get(name, "an act of the task")}')
    if kind == 'key':
        lines.append('KEY is the W3C KeyboardEvent code of a key, for example "Space", "Enter", "ArrowLeft", "KeyA" '
                     'or "Digit1".')
    else:
        lines.append(f'Positions are on a grid laid over the picture of the screen: x from 0 at the left edge to '
                     f'{grid} at the right, y from 0 at the top to {grid} at the bottom; a position outside the grid '
                     'is not done.' if grid else
                     'Positions are pixels of the picture of the screen: x from 0 at the left edge, y from 0 at the '
                     'top; a position outside the picture is not done.')
        lines.append('The pointer in the facts of a turn is on the same grid.' if grid else
                     'The pointer in the facts of a turn is in pixels of the picture.')
    lines.append('If a reply has an act that cannot be read or done, no act of the reply is done, and you are told '
                 'why at your next turn.')
    return '\n'.join(lines)


def _read(said: str, form: str, grid: Optional[int], size) -> tuple:
    """The acts of the reply ``said`` on ``form``, checked by core's ``validate``, with positions on ``grid``
    (None: pixels) made pixels of a ``size`` (w, h) picture; and the problems (None acts when there is one). A line
    with no ``{`` and no ``[`` is not read; a line with one that is not exactly one JSON object, or a position off
    the grid (or the picture), makes the whole reply invalid: no act of it is done."""
    acts = []
    for number, line in enumerate(str(said or '').splitlines(), 1):
        line = line.strip().rstrip(',')
        if '{' not in line and '[' not in line:
            continue
        try:
            act = json.loads(line)
        except ValueError:
            act = None
        if not isinstance(act, dict):
            return None, [f'line {number} has {{ or [ and is not exactly one JSON object: {line[:120]}']
        acts.append(act)
    if not acts:
        return None, ['the reply holds no act: write each act as one JSON object on a line of its own']
    problems = validate(form, acts)
    if problems:
        return None, problems
    if size is None:
        return acts, []
    width, height = size
    across, down = (grid, grid) if grid else (width, height)
    places = [(act['act'], point) for act in acts
              for point in ([(act['x'], act['y'])] if 'x' in act else []) + [tuple(p) for p in act.get('points', ())]]
    off = [f'the {name} act\'s position ({x:g}, {y:g}) is off the {"grid" if grid else "picture"}, which is '
           f'{across:g} across and {down:g} down' for name, (x, y) in places if not (0 <= x <= across and 0 <= y <= down)]
    if off:
        return None, off
    if grid:
        def pixel(x, y):
            return [x * width / grid, y * height / grid]
        acts = [{**act, **(dict(zip('xy', pixel(act['x'], act['y']))) if 'x' in act else {}),
                 **({'points': [pixel(*point) for point in act['points']]} if 'points' in act else {})}
                for act in acts]
    return acts, []


def build_act_policy(reply: Callable, *, position_grid: Optional[int] = _POSITION_GRID,
                     turns_kept: int = _TURNS_KEPT, frames: int = _FRAMES_SHOWN, max_tokens: int = 8000,
                     temperature: Optional[float] = None, seed: Optional[int] = None) -> Callable:
    """The general act part: a ``policy(row) -> {act form: acts}`` that asks ``reply`` (a ``reply(prompt)``
    part) each turn and reads its answer as the catalog's acts, on the act form the session requests.

    Each turn the model gets the part's words (the acts of the form, as JSON lines, and the position frame), then
    the task rules the environment sends on ``instruction``; the facts of the turn (the row's ``observation``, as
    JSON); the problems of its last reply; at most ``frames`` changed frames of ``vision:video`` with their times
    (``observation['frame_t_ms']``); the screen (``vision:image``; named pictures: the screen and each look) with
    its size. The last ``turns_kept`` turns come before it, as text only (their facts and the reply; no picture),
    in every view. ``position_grid``: the model writes positions on a grid of that many positions a side of the
    picture, made pixels of the picture; None: pixels. ``max_tokens``, ``temperature`` and ``seed`` are the
    ``Text`` settings of each turn (with a seed, turn ``n`` uses ``seed + n``).

    A reply with an act that core refuses, a line with ``{`` or ``[`` that is not exactly one JSON object, a
    position off the grid (or the picture), or no act is an invalid answer (None) with its reason (Contract
    Rules 6.2): no act of it is done; the reason is shown at the next turn. A reply that the provider ended other
    than normally (its meta's ``stop_reason``: the token limit, a content filter, ...), or one with parts that are
    not text (``dropped_blocks``), says so in the reason and in the record. The meta's ``valid`` says that the reply was read
    (core's ``RESPONSE_META_KEYS``); an environment may still refuse a read reply, and it counts that refusal
    itself. A pointer turn needs the picture of the screen: without one the part refuses the turn (an error, not
    an answer). The score states the path (``converted``), this version and the settings, ``temperature`` and
    ``seed`` among them (Contract Rules 6.3). ``reset()`` clears the turns and the pictures; ``trace`` holds each
    turn's reply, acts and problems. With a grid, the fact ``pointer`` of a turn (``[x, y]`` in pixels of the
    picture, the catalog's frame) is given on the grid too, so one prompt holds one position frame.

    Limit: the grid scales x and y by the picture's width and height: on a picture that is not square a grid
    unit is shorter one way than the other.

    Limit: only the fact named ``pointer`` is put on the grid; another position in an environment's facts stays
    in pixels of the picture.

    Limit: a local model's reply (``chat_parts``) keeps no stop reason: a reply cut at its token limit reads as
    any other text."""
    from brainscore_core.responses import Prompt, Text
    from brainscore.model_helpers.provenance import state_settings_as
    stated = {'act_path': 'converted', 'conversion': _CONVERSION,
              'position_grid': position_grid if position_grid else 'pixels', 'turns_kept': turns_kept,
              'frames_shown': frames, 'max_tokens': max_tokens, 'temperature': temperature, 'seed': seed}
    state = {'history': [], 'last': None, 'problems': [], 'turn': 0, 'folder': None, 'files': 0}
    trace: list = []

    def picture(array) -> str:
        """The picture as a file for the reply part, in the episode's folder (made at its first picture)."""
        from PIL import Image
        if state['folder'] is None:
            state['folder'] = Path(tempfile.mkdtemp(prefix='act-turns-'))
        state['files'] += 1
        path = state['folder'] / f'{state["files"]:06d}.png'
        Image.fromarray(np.asarray(array)).save(path)
        return str(path)

    def clear():
        if state['folder'] is not None:
            shutil.rmtree(state['folder'], ignore_errors=True)
        state.update(folder=None, files=0)

    def prompt_parts(row, form):
        """The parts of this turn's prompt and their names, the screen, the video and the frames shown."""
        seen = dict(row.get('observation') or {})
        times, looks = list(seen.pop('frame_t_ms', [])), seen.pop('looks', {})
        pictures = row.get('vision:image')
        pictures = {} if pictures is None else dict(pictures) if isinstance(pictures, dict) else {'screen': pictures}
        screen, video = pictures.get('screen'), row.get('vision:video')
        if form == 'motor:pointer' and screen is None:
            raise ValueError('a pointer act is placed on the picture of the screen, and this turn sends none: the '
                             'part answers motor:pointer only from vision:image (Contract Rule 2.5: a model answers an '
                             'output only from the inputs that it lists for it).')
        pointer = seen.get('pointer')
        if position_grid and screen is not None and isinstance(pointer, (list, tuple)) and len(pointer) == 2:
            seen['pointer'] = [round(pointer[0] * position_grid / screen.shape[1], 1),
                               round(pointer[1] * position_grid / screen.shape[0], 1)]
        shown = changed_frames(video, times, state['last'], frames)
        system = _rules(form, position_grid)
        if row.get('instruction'):
            system += f'\n\nThe task:\n{row["instruction"]}'
        parts, names = [('text', system)], ['instruction']
        said_now = []
        if seen:
            said_now.append('The facts of this turn: ' + json.dumps(seen, sort_keys=True, default=str))
        if state['problems']:
            said_now.append('Your last reply was not done: ' + '; '.join(state['problems']))
        if said_now:
            parts.append(('text', '\n'.join(said_now)))
            names.append('turn')
        for at, frame in shown:
            parts += [('text', f'A frame since your last turn, at {at / 1000:.3f} s:'), ('image', picture(frame))]
            names += ['frame', 'frame']
        if screen is not None:
            parts += [('text', f'The screen now ({screen.shape[1]} x {screen.shape[0]} pixels):'),
                      ('image', picture(screen))]
            names += ['screen', 'screen']
        for name, look in pictures.items():
            if name != 'screen':
                at = looks.get(name.split(':', 1)[-1])
                parts += [('text', f"The picture of your look {name.split(':', 1)[-1]}"
                                   + (f', at {at / 1000:.3f} s:' if at is not None else ':')),
                          ('image', picture(look))]
                names += ['look', 'look']
        return parts, names, screen, video, shown

    def read_reply(said, meta, form, screen):
        """``(acts, problems, stop reason, dropped parts)`` of the reply; a problem says when the provider ended the
        reply other than normally or dropped parts that are not text."""
        size = None if screen is None else (screen.shape[1], screen.shape[0])
        acts, problems = _read(said, form, position_grid, size)
        stop, dropped = meta.get('stop_reason'), meta.get('dropped_blocks')
        if problems and (stop or dropped):
            why = (f'the reply stopped at the token limit ({max_tokens} tokens)' if stop == 'max_tokens' else
                   f'the provider ended the reply with stop reason {stop}' if stop else 'the reply was read')
            problems = [why + (f'; its parts that are not text were not read: {", ".join(dropped)}' if dropped else ''),
                        *problems]
        return acts, problems, stop, dropped

    def remember(parts, names, said, video, problems):
        """Keep the turn for the next ones and count it."""
        # The kept turns: the facts and the reasons of each turn, as text; no caption of a picture not sent again.
        earlier = [(part, name) for part, name in zip(parts, names) if part[0] == 'text' and name == 'turn']
        state['history'].append((Prompt(parts=tuple(p for p, _ in earlier), names=tuple(n for _, n in earlier)),
                                 said))
        state.update(last=video[-1] if video is not None and len(video) else state['last'], problems=problems,
                     turn=state['turn'] + 1)

    def policy(row):
        form = requested_act_form()
        parts, names, screen, video, shown = prompt_parts(row, form)
        settings = Text(max_tokens=max_tokens, temperature=temperature,
                        seed=None if seed is None else seed + state['turn'])
        history = tuple(state['history'][-turns_kept:]) if turns_kept else ()
        answer = reply(Prompt(parts=tuple(parts), names=tuple(names), response=settings, history=history))
        state_settings_as(reply, stated)
        said = answer.payload if isinstance(answer, StreamEvent) else answer
        meta = answer.meta if isinstance(answer, StreamEvent) else {}
        acts, problems, stop, dropped = read_reply(said, meta, form, screen)
        remember(parts, names, said, video, problems)
        trace.append({'turn': state['turn'], 'reply': said, 'acts': acts, 'problems': problems,
                      'frames_shown': [at for at, _ in shown], 'token_usage': meta.get('token_usage'),
                      'reasoning': meta.get('reasoning')})
        return {form: StreamEvent(form, acts, None, {
            'answer': said, 'valid': not problems, 'frames_shown': [at for at, _ in shown],
            'parse_error': '; '.join(problems) or None, **({'stop_reason': stop} if stop else {}),
            **({'dropped_blocks': dropped} if dropped else {})})}

    def reset():
        clear()
        state.update(history=[], last=None, problems=[], turn=0)
        trace.clear()

    policy.reset, policy.trace, policy.close = reset, trace, clear
    weakref.finalize(policy, clear)       # the pictures go with the policy
    return policy


def screen_and_grid_parts(reply: Callable, grid: Callable, *, pictures=('vision:image',),
                          native: Optional[Callable] = None, **settings) -> dict:
    """The policy parts of a model that answers in text (``reply``), as ``BrainScoreModel`` takes them
    (``policy``, ``policy_in_channels``, ``policy_out_channels``, ``output_inputs``): the general act part
    (``build_act_policy(reply, **settings)``) for a task with keys or a pointer, and ``grid`` (``build_api_policy``)
    for the grid game. ``native``: a policy in the model's own trained action format, in place of the general
    part (the model's own folder states it on the score). ``pictures``: the picture inputs the model takes
    (``vision:image``, and ``vision:video`` for a model that takes clips; none for a text model).

    The one policy is chosen by the session's requested output: bare ``motor`` (the grid game: the board is on
    ``vision:image`` or ``text``) goes to ``grid``; ``motor:key`` or ``motor:pointer`` to the act part, which reads
    its form with ``requested_act_form``. Outside a session (``process(row)``, a loop that a simulator owns) the row
    decides: a row whose ``observation`` holds ``legal_actions`` goes to ``grid``; a task with keys or a pointer
    needs a session. ``motor:pointer`` is declared only for a model with a picture input. ``motor:key`` is answered
    only from ``text`` or a picture the model takes, and ``motor:pointer`` only from ``vision:image``
    (``output_inputs``, Contract Rules 2.5): a text model on a pointer task, or on a key task that sends no text, is
    N/A before any compute. ``reset()`` reaches both policies; ``close()`` is the act part's."""
    screen = native if native is not None else build_act_policy(reply, **settings)
    if native is not None and settings:
        raise ValueError(f'settings {sorted(settings)} are the general act part\'s; a native policy states its own.')

    def policy(row):
        serving = parts.serving_now()
        to_grid = 'motor' in serving if serving else 'legal_actions' in (row.get('observation') or {})
        return (grid if to_grid else screen)(row)

    def reset():
        screen.reset()
        grid.reset()
    policy.reset, policy.close = reset, screen.close
    pictures = tuple(pictures)
    return {'policy': policy,
            'policy_in_channels': ('reward', 'text', 'instruction', 'observation', *pictures),
            'policy_out_channels': ('motor', 'motor:key', *(('motor:pointer',) if pictures else ())),
            'output_inputs': {'motor:key': {'text', *pictures},
                              **({'motor:pointer': {'vision:image'}} if pictures else {})}}
