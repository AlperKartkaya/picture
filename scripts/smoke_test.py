"""Run the simulator smoke test used by local development and CI."""

from predictive_comm import CooperativeTrackingEnv, make_mpe2_reference_env


def main() -> None:
    """Exercise both the project contract fixture and external MPE2 adapter."""
    env = CooperativeTrackingEnv(max_cycles=3)
    observations, infos = env.reset(seed=0)
    assert set(observations) == {"agent_0", "agent_1"}
    assert all(value.shape == (7,) for value in observations.values())
    assert all(info["ground_truth_state"].shape == (8,) for info in infos.values())
    for _ in range(3):
        actions = {agent: env.action_space(agent).sample() for agent in env.agents}
        observations, _, _, truncations, _ = env.step(actions)
    assert all(truncations.values())
    assert not env.agents
    env.close()

    external_env = make_mpe2_reference_env(max_cycles=2)
    observations, _ = external_env.reset(seed=0)
    assert set(observations) == set(external_env.possible_agents)
    for _ in range(2):
        actions = {
            agent: external_env.action_space(agent).sample()
            for agent in external_env.agents
        }
        external_env.step(actions)
    external_env.close()
    print("simulator smoke tests passed (contract fixture + MPE2 adapter)")


if __name__ == "__main__":
    main()
