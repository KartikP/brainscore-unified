"""Tests for the closed-loop grid video game harness.

Validates (a) the environment mechanics, (b) that a model drives the loop end
to end through ``process(row)``, (c) that the greedy oracle solves
wall-free boards optimally, and (d) — the null requirement — that a random
action policy is clearly worse than the oracle. (d) is what proves the task is
non-trivial and the closed loop is actually doing something.
"""
import numpy as np
import pytest

from brainscore import BrainScoreModel
from brainscore.harnesses.grid_game import (
    GridGameEnv, ACTIONS, greedy_oracle_policy, random_action_policy,
    play_game,
)


def _embodied_model(policy):
    """A model that is *only* a policy — no extractors, no activations."""
    return BrainScoreModel(
        identifier='grid-player', model=None, region_layer_map={},
        policy=policy,
    )


def evaluate_policy(make_model, policy, n_episodes=20, size=6, n_walls=0, base_seed=100):
    solves, steps, effs = [], [], []
    for i in range(n_episodes):
        env = GridGameEnv(size=size, n_walls=n_walls, seed=base_seed + i)
        res = play_game(make_model(policy), env)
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


class TestEnvMechanics:
    def test_reset_places_agent_and_goal_distinct(self):
        env = GridGameEnv(size=5, seed=1)
        obs = env.reset()
        assert env.agent_pos != env.goal_pos
        assert obs['frame'].shape == (5 * 32, 5 * 32, 3)
        assert obs['frame'].dtype == np.uint8

    def test_step_moves_and_clamps_to_bounds(self):
        env = GridGameEnv(size=4, seed=0)
        env.agent_pos = (0, 0)
        # moving up from the top row is a no-op (clamped)
        _, _, _, info = env.step(0)
        assert env.agent_pos == (0, 0)
        assert info['moved'] is False

    def test_a_refused_action_spends_no_step(self):
        env = GridGameEnv(size=4, seed=0, max_steps=2)
        with pytest.raises(ValueError):
            env.step(4)                              # not a legal action
        _, _, done, info = env.step(None)            # an invalid move: the agent stays
        assert info['steps'] == 1 and not done

    def test_reaching_goal_gives_reward_and_done(self):
        env = GridGameEnv(size=4, seed=0)
        env.agent_pos = (1, 0)
        env.goal_pos = (0, 0)
        obs, reward, done, info = env.step(0)  # up -> onto goal
        assert reward == 1.0 and done and info['reached_goal']

    def test_walls_block_movement(self):
        env = GridGameEnv(size=4, seed=0, n_walls=0)
        env.agent_pos = (1, 1)
        env.walls = {(0, 1)}
        env.step(0)  # try to move up into a wall
        assert env.agent_pos == (1, 1)

    def test_ascii_board_has_player_and_goal(self):
        env = GridGameEnv(size=4, seed=0)
        observation = env.reset(seed=0)
        board = env.ascii_board()
        assert 'P' in board and 'G' in board
        assert board.count('P') == 1 and board.count('G') == 1
        assert len(board.splitlines()) == 4
        # the observation exposes it for thinking text policies
        assert observation['ascii'] == board


class TestClosedLoop:
    def test_oracle_solves_wall_free_optimally(self):
        env = GridGameEnv(size=6, seed=7, n_walls=0)
        model = _embodied_model(greedy_oracle_policy)
        res = play_game(model, env)
        assert res['solved']
        # wall-free: oracle takes exactly the Manhattan distance
        assert res['steps'] == res['optimal_steps']
        assert res['efficiency'] == 1.0

    def test_process_dispatches_to_policy(self):
        # The loop must go through model.process(row), not a side door.
        env = GridGameEnv(size=5, seed=3)
        calls = {'n': 0}

        def counting_policy(row):
            calls['n'] += 1
            return greedy_oracle_policy(row)

        model = _embodied_model(counting_policy)
        res = play_game(model, env)
        assert calls['n'] == res['steps']     # one policy call per tick
        assert res['solved']

    def test_actions_are_legal_indices(self):
        env = GridGameEnv(size=6, seed=2)
        model = _embodied_model(greedy_oracle_policy)
        res = play_game(model, env)
        assert all(a in ACTIONS for a in res['actions'])


class TestNullSeparation:
    def test_oracle_beats_random_null(self):
        def make(policy):
            return _embodied_model(policy)

        oracle = evaluate_policy(make, greedy_oracle_policy, n_episodes=25, size=6)
        rand = evaluate_policy(make, random_action_policy(seed=0),
                               n_episodes=25, size=6)
        # Oracle solves every wall-free board; random rarely does within the cap.
        assert oracle['success_rate'] == 1.0
        assert rand['success_rate'] < oracle['success_rate']
        # And when both solve, the oracle is far more efficient.
        assert oracle['mean_efficiency'] > rand['mean_efficiency']

    def test_random_null_is_above_zero_but_weak(self):
        # Sanity: a random walker occasionally stumbles onto the goal, so the
        # floor is small-positive, not exactly zero — exactly why we measure it.
        def make(policy):
            return _embodied_model(policy)
        rand = evaluate_policy(make, random_action_policy(seed=1),
                               n_episodes=40, size=5)
        assert 0.0 <= rand['success_rate'] < 0.8


class TestRunEnvironmentContract:
    """The GridGameEnvironment adapter lets the generic run_environment helper
    drive the game — the raw GridGameEnv cannot, by design."""

    def test_adapter_drives_via_run_environment(self):
        from brainscore_core.streaming_helpers import run_environment
        from brainscore.harnesses.grid_game import GridGameEnvironment

        env = GridGameEnv(size=6, seed=7, n_walls=0)
        model = _embodied_model(greedy_oracle_policy)
        motor = run_environment(model, GridGameEnvironment(env))

        assert isinstance(motor, list)                       # the documented return type
        assert len(motor) >= 1
        assert all(isinstance(a, int) for a in motor)
        # oracle on a wall-free board solves -> loop terminates before the step cap
        assert len(motor) < env.max_steps
        assert env.agent_pos == env.goal_pos                 # terminated on the goal

    def test_raw_gridgameenv_violates_the_contract(self):
        # The underlying env returns a bare observation dict, not a row of channels,
        # so the generic helper rejects it: the adapter is required (guards the contract).
        from brainscore_core.streaming_helpers import run_environment
        env = GridGameEnv(size=4, seed=0)
        model = _embodied_model(greedy_oracle_policy)
        with pytest.raises(ValueError, match="channel"):
            run_environment(model, env)
