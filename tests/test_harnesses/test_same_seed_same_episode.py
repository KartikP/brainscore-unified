"""Same seed, same episode: two runs with one seed give the same complete sequence of observations, requests and
actions; a run with another seed differs where the environment uses the seed.

Stand-in simulators run in the normal tests. One test for each harness runs the real environment and is skipped,
with the reason, when it is not installed.

- Gymnasium: ``GymnasiumEnvironment.reset`` passes the seed of the session to ``env.reset(seed=...)``.
- LIBERO and DROID: the harness is the policy adapter; the evaluator owns the simulator and its seed (LIBERO's
  ``env.seed(seed)``), and the adapter adds no randomness of its own. A stochastic policy is the same again only
  when DROID's ``reset_policy`` restores its random state.
- Mario: ``RetroEnvironment.reset`` takes no seed (``reset(**_)`` drops one that a session gives). The emulator
  has no random input: the level state and the actions make the episode, so another seed gives the same episode.
"""
import hashlib
import os

import numpy as np
import pytest

from brainscore_core.streaming_helpers import run_environment
from tests.test_harnesses.test_mario import stand_in  # noqa: F401 -- the stand-in worker of the Mario tests

pytestmark = pytest.mark.unit
# DROID has no environment to install: an episode runs on the robot, with the DROID evaluator.
DROID_SKIP = 'a DROID episode needs the robot and the DROID evaluator; no DROID environment installs here'


def _digest(value) -> str:
    """One text for a value of a row, a request or an action: arrays by dtype, shape and bytes."""
    if isinstance(value, dict):
        return '{' + ','.join(f'{key}:{_digest(value[key])}' for key in sorted(value, key=str)) + '}'
    if isinstance(value, (list, tuple)):
        return '[' + ','.join(_digest(item) for item in value) + ']'
    if hasattr(value, 'payload'):
        return _digest(value.payload)
    if isinstance(value, np.ndarray) or type(value).__module__ == 'numpy':
        array = np.asarray(value)
        return f'{array.dtype}{array.shape}:{hashlib.sha1(np.ascontiguousarray(array).tobytes()).hexdigest()}'
    return repr(value)


class _Recorded:
    """An environment wrapper that logs each observation it gives and each action it gets."""

    def __init__(self, environment, log):
        self.environment, self.log = environment, log

    def __getattr__(self, name):
        return getattr(self.environment, name)

    def reset(self, **arguments):
        row = self.environment.reset(**arguments)
        self.log.append(('observation', _digest(row)))
        return row

    def step(self, outputs):
        self.log.append(('action', _digest(outputs)))
        row, reason = self.environment.step(outputs)
        self.log.append(('observation', _digest(row)))
        return row, reason


def _spy(policy, log):
    """The policy, logging each request (the row it gets)."""
    def spied(row):
        log.append(('request', _digest({key: value for key, value in row.items() if key != 'meta'})))
        return policy(row)
    return spied


# --- Gymnasium ---

def _stand_in_gym():
    import gymnasium as gym

    class Walk(gym.Env):
        """The start and each step's slip come from the environment's seeded generator."""
        metadata = {'render_modes': ['rgb_array']}
        action_space = gym.spaces.Discrete(3)
        observation_space = gym.spaces.Box(0, 255, (1,), np.int64)

        def reset(self, *, seed=None, options=None):
            super().reset(seed=seed)
            self.position = int(self.np_random.integers(0, 200))
            return np.array([self.position]), {}

        def step(self, action):
            self.position = (self.position + int(action) + int(self.np_random.integers(0, 2))) % 256
            return np.array([self.position]), 0.0, False, False, {}

        def render(self):
            return np.full((4, 4, 3), self.position, np.uint8)
    return Walk()


def _gym_episode(env, seed, steps=8):
    from brainscore import BrainScoreModel
    from brainscore.harnesses.gymnasium_harness import GymnasiumEnvironment, random_gym_policy
    log = []
    model = BrainScoreModel('seeded-walker', policy=_spy(random_gym_policy(0), log),
                            policy_in_channels=('observation', 'vision:image'))
    run_environment(model, _Recorded(GymnasiumEnvironment(env, max_steps=steps), log), seed=seed,
                    require_specs=True)
    return log


def test_gymnasium_same_seed_same_episode_and_another_seed_differs():
    pytest.importorskip('gymnasium', reason='gymnasium is not installed')
    first, again, other = (_gym_episode(_stand_in_gym(), seed) for seed in (3, 3, 4))
    assert first == again and len(first) > 8
    assert {kind for kind, _ in first} == {'observation', 'request', 'action'}
    assert first[0] != other[0]                      # the start comes from the seed


def test_gymnasium_real_environment_same_seed_same_episode():
    gym = pytest.importorskip('gymnasium', reason='gymnasium is not installed')
    pytest.importorskip('minigrid', reason='minigrid is not installed')
    first, again, other = (_gym_episode(gym.make('MiniGrid-DoorKey-6x6-v0', render_mode='rgb_array'), seed)
                           for seed in (5, 5, 6))
    assert first == again and first != other


# --- LIBERO ---

class _LiberoStandIn:
    """Images, state and a slip from a generator seeded as LIBERO's ``env.seed(seed)``."""

    def __init__(self, seed):
        self.random = np.random.default_rng(seed)
        self.state = self.random.normal(size=8)

    def observation(self):
        image = np.full((8, 8, 3), int(abs(self.state[0]) * 40) % 256, np.uint8)
        return {'observation/image': image, 'observation/wrist_image': image[::-1].copy(),
                'observation/state': self.state.copy()}

    def step(self, action):
        self.state = self.state + 0.1 * np.resize(action, 8) + 0.01 * self.random.normal(size=8)


class _ChunkPolicy:
    """A deterministic policy: the chunk is a function of the request."""

    def infer(self, request):
        return {'actions': np.tile(request['observation/state'][:7], (3, 1)) * 0.5}


def _libero_episode(seed, steps=6):
    from brainscore.harnesses.libero_policy import LiberoChunkPolicy
    simulator, adapter, log = _LiberoStandIn(seed), LiberoChunkPolicy(_ChunkPolicy()), []
    for _ in range(steps):
        row = {'observation': simulator.observation(), 'instruction': 'put the bowl on the plate'}
        log += [('observation', _digest(row)), ('request', _digest(row))]
        chunk = adapter(row)['motor'].payload
        log.append(('action', _digest(chunk)))
        simulator.step(chunk[0])
    return log


def test_libero_same_seed_same_episode_and_another_seed_differs():
    assert _libero_episode(7) == _libero_episode(7)
    assert _libero_episode(7)[0] != _libero_episode(8)[0]


def test_libero_real_environment_same_seed_same_episode():
    pytest.importorskip('libero', reason='LIBERO is not installed (it runs in the LIBERO evaluator image)')
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv
    suite = benchmark.get_benchmark_dict()['libero_spatial']()
    task = suite.get_task(0)
    bddl = os.path.join(get_libero_path('bddl_files'), task.problem_folder, task.bddl_file)

    def episode(seed):
        env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=64, camera_widths=64)
        try:
            env.seed(seed)
            env.reset()
            observation = env.set_init_state(suite.get_task_init_states(0)[0])
            log = [_digest(observation['agentview_image'])]
            for _ in range(5):
                observation, _, _, _ = env.step([0.0] * 6 + [-1.0])
                log.append(_digest(observation['agentview_image']))
            return log
        finally:
            env.close()
    assert episode(7) == episode(7)


# --- DROID ---

class _DroidStandIn:
    def __init__(self, seed):
        self.random = np.random.default_rng(seed)
        self.joints = self.random.uniform(-1, 1, 7)

    def observation(self):
        level = int((self.joints[0] + 1) * 100) % 256
        cameras = {name: np.full((4, 4, 3), (level + index) % 256, np.uint8)
                   for index, name in enumerate(('exterior_1', 'exterior_2', 'wrist'))}
        return {'vision:image': cameras, 'instruction': 'move the cup',
                'proprioception': {'joint_position': self.joints.copy(), 'gripper_position': np.zeros(1)}}

    def step(self, action):
        self.joints = np.clip(self.joints + 0.05 * action[:7] + 0.01 * self.random.normal(size=7), -1, 1)


class _NoisyPolicy:
    """A stochastic policy: its noise is the same again only after ``reset_policy`` re-seeds it."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.random = np.random.default_rng(0)

    def infer(self, request):
        base = np.concatenate([request['observation/joint_position'], [0.5]])
        return {'actions': np.clip(np.tile(base, (2, 1)) + 0.1 * self.random.normal(size=(2, 8)), -1, 1)
                * np.array([1.0] * 7 + [0.0]) + np.array([0.0] * 7 + [0.5])}


def _droid_episode(seed, policy, steps=6):
    from brainscore.harnesses.droid_policy import DroidPolicy
    from tests.test_harnesses.test_droid_policy import spec
    simulator, log = _DroidStandIn(seed), []
    adapter = DroidPolicy(policy, action_spec=spec(), reset_policy=policy.reset, action_horizon=2)
    adapter.reset()
    for _ in range(steps):
        row = simulator.observation()
        log += [('observation', _digest(row)), ('request', _digest(row))]
        action = adapter(row)['motor'].payload
        log.append(('action', _digest(action)))
        simulator.step(np.asarray(action))
    return log


def test_droid_same_seed_same_episode_and_another_seed_differs():
    policy = _NoisyPolicy()
    assert _droid_episode(3, policy) == _droid_episode(3, policy)    # reset_policy restores the policy's noise
    assert _droid_episode(3, policy)[0] != _droid_episode(4, policy)[0]


def test_droid_real_environment_same_seed_same_episode():
    pytest.skip(DROID_SKIP)


# --- Mario ---

def _mario_episode(rom, seed, actions=(1, 2, 1, 4, 0, 1)):
    from brainscore.harnesses import mario
    environment, log = mario.MarioEnvironment(rom, 'Level1-1', max_steps=len(actions)), []
    try:
        row = environment.reset(seed=seed)          # dropped: the emulator has no random input
        log.append(('observation', _digest(row)))
        for action in actions:
            log.append(('action', _digest(action)))
            row, reason = environment.step({'motor': action})
            log.append(('observation', _digest(row)))
            if reason:
                break
        return log + [('trace', _digest(environment.trace))]
    finally:
        environment.close()


def test_mario_same_level_and_actions_same_episode_whatever_the_seed(stand_in):
    assert _mario_episode(stand_in, 1) == _mario_episode(stand_in, 1) == _mario_episode(stand_in, 2)


def test_mario_real_environment_same_episode():
    pytest.importorskip('stable_retro', reason='stable-retro is not installed (the Mario environment folder)')
    rom = os.environ.get('BRAINSCORE_MARIO_ROM')
    if not rom:
        pytest.skip('set BRAINSCORE_MARIO_ROM to the Super Mario Bros. (NES) ROM file you own')
    assert _mario_episode(rom, 1) == _mario_episode(rom, 2)
