"""Turn-based Gymnasium evaluation with RGB observations and discrete actions."""
from typing import Any, Dict, Optional

import numpy as np

from brainscore_core.environment import DiscreteSpec, MappingSpec, TextSpec
from brainscore_core.streaming_helpers import run_environment

from brainscore.harnesses.grid_game import _as_int

__all__ = ['MINIGRID_ACTIONS', 'GymnasiumEnvironment', 'play_gym_episode', 'random_gym_policy']

# MiniGrid's discrete action set (Actions enum), described for a language policy.
MINIGRID_ACTIONS: Dict[int, str] = {
    0: 'turn left',
    1: 'turn right',
    2: 'move forward',
    3: 'pick up the object in front',
    4: 'drop the carried object',
    5: 'toggle / open (a door, with a key if locked)',
    6: 'done (declare the task complete)',
}


def _mission(env, obs) -> str:
    if isinstance(obs, dict) and obs.get('mission'):
        return str(obs['mission'])
    return str(getattr(getattr(env, 'unwrapped', env), 'mission', '') or '')


class GymnasiumEnvironment:
    """Expose a rendered Gymnasium environment as a UMI environment wrapper.

    A row holds the full RGB render on ``vision:image`` and the instruction and legal actions in
    ``observation``, not the environment's native observation_space. The caller supplies the environment;
    close() releases it. Success scoring remains outside this wrapper.
    """

    def __init__(self, env, *, max_steps=60, action_descriptions=None):
        import gymnasium as gym
        if not isinstance(env.action_space, gym.spaces.Discrete):
            raise TypeError('GymnasiumEnvironment requires discrete actions')
        if type(max_steps) is not int or max_steps < 1:
            raise ValueError('max_steps must be a positive integer')
        self.env = env
        self.max_steps = max_steps
        self._action_spec = DiscreteSpec(int(env.action_space.n), int(env.action_space.start))
        self.action_descriptions = dict(action_descriptions) if action_descriptions is not None else {
            i: f'action {i}' for i in range(
                self._action_spec.start, self._action_spec.start + self._action_spec.count
            )
        }
        expected = set(range(self._action_spec.start, self._action_spec.start + self._action_spec.count))
        if set(self.action_descriptions) != expected:
            raise ValueError('Action descriptions must cover the declared action space')
        self.steps = 0
        self.total_reward = 0.
        self.terminated = self.truncated = False
        self.last_reward = 0.
        self.mission = ''
        self.last_info = {}

    def observation_spec(self):
        return MappingSpec({
            'instruction': TextSpec(),
            'legal_actions': MappingSpec({key: TextSpec() for key in self.action_descriptions}),
        })

    def action_spec(self):
        from brainscore.harnesses.grid_game import _or_invalid_move
        return _or_invalid_move(self._action_spec)

    def _row(self, obs):
        self.mission = _mission(self.env, obs)
        return {'observation': {'instruction': self.mission, 'legal_actions': dict(self.action_descriptions)},
                'vision:image': np.asarray(self.env.render()), 'instruction': self.mission}

    def reset(self, *, seed=None, options=None):
        obs, self.last_info = self.env.reset(seed=seed, options=options)
        self._last_obs = obs
        self.steps = 0
        self.total_reward = self.last_reward = 0.
        self.terminated = self.truncated = False
        return self._row(obs)

    def step(self, outputs):
        action = self.action_spec().validate(outputs['motor'])
        if action is None:      # an invalid move: the agent stays for this step
            obs, reward, terminated, truncated = self._last_obs, 0., False, False
        else:
            obs, reward, terminated, truncated, self.last_info = self.env.step(action)
        self._last_obs = obs
        self.steps += 1
        self.last_reward = float(reward)
        self.total_reward += self.last_reward
        self.terminated = bool(terminated)
        self.truncated = bool(truncated or (self.steps >= self.max_steps and not terminated))
        row = {**self._row(obs), 'reward': self.last_reward}
        reason = 'terminal' if self.terminated else 'truncated' if self.truncated else None
        return row, reason

    def close(self):
        self.env.close()


def play_gym_episode(subject, env_id: str, max_steps: int = 60, seed: int = 0,
                     action_descriptions: Optional[Dict[int, str]] = None,
                     n_actions: Optional[int] = None) -> Dict[str, Any]:
    """Run a rendered, discrete Gymnasium episode through an EnvironmentSource.

    MiniGrid uses terminal positive reward as success. Other environments must
    provide info['is_success']; otherwise solved is None (unknown). The caller
    owns subject reset, or can use SessionProtocol with GymnasiumEnvironment.
    """
    import gymnasium as gym
    if 'MiniGrid' in env_id:
        import minigrid  # noqa: F401 -- registers MiniGrid environments.
    env = gym.make(env_id, render_mode='rgb_array')
    try:
        if n_actions is not None and n_actions != int(env.action_space.n):
            raise ValueError('n_actions must match the environment action space')
        descriptions = action_descriptions
        if descriptions is None and 'MiniGrid' in env_id:
            descriptions = MINIGRID_ACTIONS
        wrapper = GymnasiumEnvironment(
            env, max_steps=max_steps, action_descriptions=descriptions,
        )
    except BaseException:
        env.close()
        raise
    responses = run_environment(subject, wrapper, seed=seed, require_specs=True)
    solved = (bool(wrapper.terminated and wrapper.last_reward > 0) if 'MiniGrid' in env_id
              else wrapper.last_info.get('is_success'))
    return {
        'env_id': env_id, 'seed': seed, 'mission': wrapper.mission,
        'solved': None if solved is None else bool(solved),
        'steps': len(responses), 'total_reward': round(wrapper.total_reward, 4),
        'actions': [_as_int(action) for action in responses],
        'optimal_unknown': True,
    }


def random_gym_policy(seed: int = 0):
    """Uniform-random discrete policy (``row -> {'motor': action}``), the closed-loop null floor for a Gym env."""
    from brainscore.harnesses.grid_game import _seeded_random_policy
    return _seeded_random_policy(
        seed, lambda row: len(row['observation'].get('legal_actions', {})) or 7, lambda row: row['vision:image'])
