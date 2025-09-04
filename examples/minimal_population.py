from core.population import Population

def build_population(seed=None) -> Population:
    num_agents = 10
    utterance_length = 20

    agent_params = {
        "adoption_params": {"method": "bernoulli", "p": 0.02},
        "lexicon_update_params": {
            "steps": [
                {"compression": {"method": "drastic", "thresh": 0.90}},
                {"induction": {"method": "tree", "prob": 1e-4}},
            ],
            "schedule": {"k": 0, "repeat": True, "stages": []},
        },
        # contact_policy_params default is broadcast; you can make it explicit:
        # "contact_policy_params": {"method": "broadcast"},
    }

    network_params = {"kind": "log_normal", "kind_params": {"mu": 1.0, "sigma": 0.5}, "seed": 42}

    language_params = {
        "stems": {"template": "CVC", "other_templates": [], "count": 50},
        "affixes": {"template": "VC", "count": 6},  # random list sized by the template
        "phonology": {"rules": []},     # empty -> default bundles internally
        "dialects": 1,
        "dialect_different_stems": 1,
        "dialect_different_affixes": 0,
        # "agent_is_dialect": False,  # optional
    }

    pop = Population(
        num_agents=num_agents,
        utterance_length=utterance_length,
        agent_params=agent_params,
        network_params=network_params,
        language_params=language_params,
        seed=seed,
    )
    return pop

def main():
    population = build_population()

    T = 20
    print("Tick\tDisagreements\tEntropy(pop)\tComplexity(pop)")
    for t in range(1, T + 1):
        for ag in population.agents:
            ag.step()  # communicate + finalize + extend
        reward = population.compute_system_rewards()
        print(
            f"{t}\t"
            f"{int(reward.get('clashing_forms', 0))}\t"
            f"{reward.get('stem_alternation_entropy_population', 0.0):.3f}\t"
            f"{reward.get('complexity_population', 0.0):.3f}"
        )

if __name__ == "__main__":
    main()