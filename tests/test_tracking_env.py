import numpy as np
from pettingzoo.test import parallel_api_test

from predictive_comm import CooperativeTrackingEnv


def test_reset_is_seeded_and_observations_have_documented_shape() -> None:
    first = CooperativeTrackingEnv(max_cycles=2)
    second = CooperativeTrackingEnv(max_cycles=2)
    first_obs, first_info = first.reset(seed=7)
    second_obs, second_info = second.reset(seed=7)

    for agent in first.possible_agents:
        np.testing.assert_array_equal(first_obs[agent], second_obs[agent])
        np.testing.assert_array_equal(
            first_info[agent]["ground_truth_state"],
            second_info[agent]["ground_truth_state"],
        )
        assert first_obs[agent].shape == (7,)
        assert first.observation_space(agent).shape == (7,)
        assert first.action_space(agent).shape == (2,)


def test_episode_truncates_after_max_cycles() -> None:
    env = CooperativeTrackingEnv(max_cycles=2)
    env.reset(seed=0)
    actions = {agent: np.zeros(2, dtype=np.float32) for agent in env.agents}
    _, _, _, truncations, _ = env.step(actions)
    assert not any(truncations.values())
    _, _, _, truncations, _ = env.step(actions)
    assert all(truncations.values())
    assert env.agents == []


def test_parallel_api_contract() -> None:
    parallel_api_test(CooperativeTrackingEnv(max_cycles=3), num_cycles=3)
