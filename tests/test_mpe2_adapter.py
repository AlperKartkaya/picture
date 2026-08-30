import numpy as np
from pettingzoo.test import parallel_api_test

from predictive_comm import make_mpe2_reference_env


def test_mpe2_reference_adapter_steps_external_environment() -> None:
    env = make_mpe2_reference_env(max_cycles=2)
    observations, infos = env.reset(seed=0)
    assert set(observations) == set(env.possible_agents)
    assert set(infos) == set(env.possible_agents)

    for agent, observation in observations.items():
        assert observation.dtype == np.float32
        assert env.observation_space(agent).contains(observation)

    actions = {agent: env.action_space(agent).sample() for agent in env.agents}
    observations, rewards, terminations, truncations, infos = env.step(actions)
    assert set(observations) == set(env.agents)
    assert set(rewards) == set(env.possible_agents)
    assert set(terminations) == set(env.possible_agents)
    assert set(truncations) == set(env.possible_agents)
    assert set(infos) == set(env.agents)
    env.close()


def test_mpe2_reference_adapter_preserves_parallel_contract() -> None:
    parallel_api_test(make_mpe2_reference_env(max_cycles=3), num_cycles=3)
