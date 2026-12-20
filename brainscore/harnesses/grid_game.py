"""Grid navigation environment and policy examples.

GridGameEnvironment declares observations/actions for an EnvironmentSource. A row holds the board in one
form: the rendered frame on ``vision:image`` or the text board on ``text``. The oracle reads privileged _state.
"""
import zlib
from types import SimpleNamespace
from typing import Any, Callable, Dict, Mapping, Optional, Tuple

import numpy as np

from brainscore_core.environment import DiscreteSpec, MappingSpec, TextSpec
from brainscore_core.streaming_helpers import environment_session

__all__ = [
    'ACTIONS', 'GridGame', 'GridGameEnvironment', 'greedy_oracle_policy', 'random_action_policy', 'play_game',
    'evaluate_policy',
]

# Discrete action space. Row 0 is the top of the grid, so "up" decreases row.
ACTIONS: Dict[int, str] = {0: 'up', 1: 'down', 2: 'left', 3: 'right'}
_DELTA: Dict[int, Tuple[int, int]] = {0: (-1, 0), 1: (1, 0), 2: (0, -1), 3: (0, 1)}

# Render palette (R, G, B).
_BG = (235, 235, 235)
_GRID = (200, 200, 200)
_AGENT = (40, 90, 220)     # blue player
_GOAL = (40, 190, 70)      # green goal
_WALL = (30, 30, 30)


def _as_int(action) -> Optional[int]:
    """An applied action as a plain int; ``None`` (an invalid move) stays None."""
    return None if action is None else int(np.asarray(action).item())


def _or_invalid_move(moves: DiscreteSpec):
    """One integer action of ``moves``, or None for an invalid move (an unreadable reply,
    rule 6.2): the agent stays for that step (the benchmark's policy for an invalid move,
    rule 4.12). Every discrete environment here states this one rule."""
    return SimpleNamespace(
        validate=lambda value: None if value is None else moves.validate(value),
        describe=lambda: {**moves.describe(), 'none': 'an invalid move: the agent stays'})


class GridGame:
    """A tiny grid-navigation video game.

    :param size: grid side length (``size`` x ``size`` cells).
    :param n_walls: number of randomly placed impassable wall cells.
    :param seed: RNG seed for agent/goal/wall placement (reproducible).
    :param max_steps: episode length cap before forced termination.
    :param cell_px: pixels per cell in the rendered frame.
    """

    def __init__(self, size: int = 6, n_walls: int = 0, seed: int = 0,
                 max_steps: int = 40, cell_px: int = 32):
        self.size = size
        self.n_walls = n_walls
        self.max_steps = max_steps
        self.cell_px = cell_px
        self._rng = np.random.RandomState(seed)
        self.instruction = ("Navigate the blue player to the green goal. "
                            "Reply with one word: up, down, left, or right.")
        self.agent_pos: Tuple[int, int] = (0, 0)
        self.goal_pos: Tuple[int, int] = (size - 1, size - 1)
        self.walls: set = set()
        self._steps = 0
        self.reset()

    # -- environment API -------------------------------------------------
    def reset(self, *, seed=None) -> Dict[str, Any]:
        if seed is not None:
            self._rng = np.random.RandomState(seed)
        cells = [(r, c) for r in range(self.size) for c in range(self.size)]
        self._rng.shuffle(cells)
        self.agent_pos = cells[0]
        self.goal_pos = cells[1]
        self.walls = set(cells[2:2 + self.n_walls])
        self._steps = 0
        return self._observe()

    def step(self, action: Optional[int]) -> Tuple[Dict[str, Any], float, bool, Dict]:
        """One step. ``None`` (an invalid move) counts as a step, and the agent stays,
        as for a move into a wall."""
        nr, nc = self.agent_pos       # None: the agent stays
        if action is not None:
            dr, dc = _DELTA[DiscreteSpec(len(ACTIONS)).validate(action)]
            nr, nc = self.agent_pos[0] + dr, self.agent_pos[1] + dc
        self._steps += 1              # after the check: a refused action spends no step
        moved = False
        if action is not None and 0 <= nr < self.size and 0 <= nc < self.size and (nr, nc) not in self.walls:
            self.agent_pos = (nr, nc)
            moved = True
        reached = self.agent_pos == self.goal_pos
        if reached:
            reward, done = 1.0, True
        else:
            reward = -0.01
            done = self._steps >= self.max_steps
        info = {'moved': moved, 'reached_goal': reached, 'steps': self._steps,
                'distance': self._manhattan()}
        return self._observe(), reward, done, info

    def render(self) -> np.ndarray:
        """Render the board to an ``(H, W, 3) uint8`` RGB array."""
        return _render(self._state())

    def _state(self) -> Dict[str, Any]:
        return {'agent': self.agent_pos, 'goal': self.goal_pos, 'size': self.size,
                'walls': list(self.walls), 'cell_px': self.cell_px}

    def ascii_board(self) -> str:
        """Text rendering of the board: ``P`` player, ``G`` goal, ``#`` wall,
        ``.`` empty. Gives a *thinking* text model perfect perception so the
        closed loop tests reasoning, not vision — the complement to ``render``.
        """
        rows = []
        for r in range(self.size):
            cells = []
            for c in range(self.size):
                if (r, c) == self.agent_pos:
                    cells.append('P')
                elif (r, c) == self.goal_pos:
                    cells.append('G')
                elif (r, c) in self.walls:
                    cells.append('#')
                else:
                    cells.append('.')
            rows.append(' '.join(cells))
        return '\n'.join(rows)

    # -- helpers ---------------------------------------------------------
    def _manhattan(self) -> int:
        return (abs(self.agent_pos[0] - self.goal_pos[0])
                + abs(self.agent_pos[1] - self.goal_pos[1]))

    def _observe(self) -> Dict[str, Any]:
        return {
            'frame': self.render(),
            'ascii': self.ascii_board(),
            'instruction': self.instruction,
            'legal_actions': dict(ACTIONS),
            # Privileged ground truth — oracle only; policies must ignore
            # keys beginning with '_'.
            '_state': self._state(),
        }


def _render(state: Mapping[str, Any]) -> np.ndarray:
    """The frame of a board state (``GridGame._state``): an ``(H, W, 3) uint8`` RGB array."""
    k, n = state['cell_px'], state['size']
    img = np.zeros((n * k, n * k, 3), dtype=np.uint8)
    img[:, :] = _BG
    # grid lines
    for i in range(n + 1):
        img[min(i * k, n * k - 1), :] = _GRID
        img[:, min(i * k, n * k - 1)] = _GRID

    def fill(cell, color, pad=4):
        r, c = cell
        img[r * k + pad:(r + 1) * k - pad, c * k + pad:(c + 1) * k - pad] = color

    for w in state['walls']:
        fill(w, _WALL, pad=1)
    fill(state['goal'], _GOAL)
    fill(state['agent'], _AGENT)
    return img


# The two forms of the board a row can hold: the channel and the observation entry it carries.
_BOARDS: Dict[str, str] = {'vision:image': 'frame', 'text': 'ascii'}


class GridGameEnvironment:
    """Wrap grid observations and actions for one turn-based environment session.

    A row holds the board in the one form of ``channels``: ``('vision:image',)`` (the rendered frame) or
    ``('text',)`` (the text board). ``observation`` holds the instruction, the legal acts and the privileged
    oracle state, never the board itself. There is no physical clock: steps count decisions and t_ms is unknown.
    """

    def __init__(self, env: GridGame, *, max_steps=None, channels=('vision:image',)):
        self.env = env
        self.max_steps = env.max_steps if max_steps is None else max_steps
        if type(self.max_steps) is not int or self.max_steps < 1:
            raise ValueError('max_steps must be a positive integer')
        self.channels = tuple(channels)
        if len(self.channels) != 1 or self.channels[0] not in _BOARDS:
            raise ValueError(f'A grid row holds the board in one form: pass channels=(form,) with form one of '
                             f'{sorted(_BOARDS)}, not {channels!r}.')
        self._step_num = 0
        self.total_reward = 0.
        self.solved = False
        self.optimal_steps = None

    def observation_spec(self):
        return MappingSpec({
            'instruction': TextSpec(),
            'legal_actions': MappingSpec({key: TextSpec() for key in ACTIONS}),
        }, allow_extra=True)  # _state is privileged input for the oracle demo.

    def action_spec(self):
        return _or_invalid_move(DiscreteSpec(len(ACTIONS)))

    def _row(self, obs) -> Dict[str, Any]:
        board = {channel: obs[_BOARDS[channel]] for channel in self.channels}
        observation = {key: value for key, value in obs.items() if key not in _BOARDS.values()}
        return {'observation': observation, 'instruction': obs['instruction'], **board}

    def reset(self, *, seed=None, options=None) -> Dict[str, Any]:
        if options:
            raise ValueError('GridGameEnvironment has no reset options')
        obs = self.env.reset(seed=seed)
        self._step_num = 0
        self.total_reward = 0.
        self.solved = False
        self.optimal_steps = self.env._manhattan()
        return self._row(obs)

    def step(self, outputs) -> Tuple[Dict[str, Any], Optional[str]]:
        action = self.action_spec().validate(outputs['motor'])
        obs, reward, done, info = self.env.step(action)
        self._step_num += 1
        self.total_reward += reward
        self.solved = bool(info['reached_goal'])
        row = {**self._row(obs), 'reward': reward}
        if self.solved:
            return row, 'terminal'
        return row, 'truncated' if (done or self._step_num >= self.max_steps) else None


def greedy_oracle_policy(row: Mapping[str, Any]) -> Dict[str, int]:
    """Move to reduce Manhattan distance to the goal (reads privileged state).

    A policy: ``row -> {'motor': action}``; it reads ``row['observation']``.
    Optimal on wall-free boards; a strong (not always optimal) baseline with
    walls. Used as the upper-reference in the closed-loop validation.
    """
    st = row['observation']['_state']
    (ar, ac), (gr, gc) = st['agent'], st['goal']
    walls = set(map(tuple, st['walls']))
    size = st['size']
    candidates = []
    for a, (dr, dc) in _DELTA.items():
        nr, nc = ar + dr, ac + dc
        if 0 <= nr < size and 0 <= nc < size and (nr, nc) not in walls:
            candidates.append((abs(nr - gr) + abs(nc - gc), a))
    return {'motor': min(candidates)[1] if candidates else 0}


def random_action_policy(seed: int = 0) -> Callable:
    """Return a uniform-random discrete policy (``row -> {'motor': action}``), the closed-loop null floor."""
    # Seeded by the frame of the first board, drawn from the oracle state: the same draws on both board forms.
    return _seeded_random_policy(seed, lambda row: len(ACTIONS), lambda row: _render(row['observation']['_state']))


def _seeded_random_policy(seed: int, n_actions: Callable, view: Callable) -> Callable:
    """A uniform-random policy whose draws depend only on the seed and the episode.

    ``reset()`` runs when an episode begins. The first view of the episode (``view(row)``, an array) then
    seeds a new generator from ``seed`` and a checksum of that view; the
    generator draws every action of the episode. An episode therefore gets the
    same actions alone, after other episodes, or after a full subject reset.
    """
    state = {'rng': None, 'begun': True}

    def policy(row) -> Dict[str, int]:
        if state['begun']:
            state['begun'] = False
            first = np.ascontiguousarray(view(row)).tobytes()
            state['rng'] = np.random.RandomState([seed, zlib.crc32(first)])
        return {'motor': int(state['rng'].randint(0, n_actions(row)))}

    policy.reset = lambda: state.__setitem__('begun', True)
    return policy


def play_game(subject, env: GridGame, max_steps: Optional[int] = None,
              *, seed=None, channels=('vision:image',)) -> Dict[str, Any]:
    """Run one grid episode through an EnvironmentSource; return the usual score and, for each step, the raw
    reply of the policy (``meta['answer']`` of its motor event; None for a policy that writes none).

    ``channels`` is the one form of the board the rows hold (``GridGameEnvironment``). The caller owns subject
    reset. SessionProtocol provides isolated trials when using tools or comparing conditions.

    Limit: a step is invalid only when the action is None; a legal integer sent with
    ``valid=False`` counts as a valid step. A policy marks an unreadable reply by sending None.
    """
    wrapper = GridGameEnvironment(env, max_steps=max_steps, channels=channels)
    session = environment_session(wrapper, seed=seed, require_specs=True)
    applied = []    # the motor receipts: the applied action and the policy's meta, its reply too
    with session:
        with session.observe(on_output=lambda event: applied.append(event)
                             if event.channel == 'motor' and not event.meta.get('missing') else None):
            subject.participate(session)
        if not session.complete:
            raise RuntimeError('The grid episode ended before it was complete.')
    # None is an invalid move: the agent stayed for that step (rule 4.12).
    actions = [_as_int(event.payload) for event in applied]
    taken = len(actions)
    return {
        'solved': wrapper.solved,
        'steps': taken,
        'total_reward': round(wrapper.total_reward, 4),
        'optimal_steps': wrapper.optimal_steps,
        'efficiency': round(wrapper.optimal_steps / taken, 3) if (wrapper.solved and taken) else 0.0,
        'actions': actions,
        'step_states': ['invalid' if action is None else 'valid' for action in actions],
        'replies': [event.meta.get('answer') for event in applied],
    }


def evaluate_policy(make_model: Callable[[Callable], Any],
                    policy: Callable,
                    n_episodes: int = 20,
                    size: int = 6,
                    n_walls: int = 0,
                    base_seed: int = 100) -> Dict[str, float]:
    """Play ``n_episodes`` fresh games with ``policy`` and aggregate.

    ``make_model(policy)`` builds the ``BrainScoreModel`` wrapping the policy
    (kept as a factory so the caller controls model identity/wrappers). Returns
    success rate, mean steps-to-solve, and mean efficiency.
    """
    solves, steps, effs = [], [], []
    for i in range(n_episodes):
        env = GridGame(size=size, n_walls=n_walls, seed=base_seed + i)
        model = make_model(policy)
        res = play_game(model, env)
        solves.append(1.0 if res['solved'] else 0.0)
        if res['solved']:
            steps.append(res['steps'])
            effs.append(res['efficiency'])
    return {
        'success_rate': float(np.mean(solves)),
        'mean_steps_to_solve': float(np.mean(steps)) if steps else float('nan'),
        'mean_efficiency': float(np.mean(effs)) if effs else 0.0,
        'n_episodes': n_episodes,
    }
