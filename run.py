import yaml, json, argparse
from core.simulation import Simulation
from core.lexicon.lexicon import Lexicon
from core.lexicon.templates import TEMPLATES
from core.phonology.phonrules import RULES
from core.config import SimulationConfig, PopulationConfig, GrammarConfig, AgentConfig, NetworkConfig, SchedulerConfig

def yaml_to_simulation_config(cfg_dict):
    """Convert YAML config dict to SimulationConfig object."""
    
    # Create lexicon objects
    stems = Lexicon(
        template=TEMPLATES[cfg_dict['lexicon']['stems']['template']],
        other_templates=[TEMPLATES[t] for t in cfg_dict['lexicon']['stems']['other_templates']]
    )
    affix_template = cfg_dict['lexicon']['affixes'].get('template', None)
    if affix_template:
        affixes = Lexicon(
            template=TEMPLATES[affix_template],
            other_templates=[TEMPLATES[t] for t in cfg_dict['lexicon']['affixes']['other_templates']]
    )
    elif cfg_dict['lexicon']['affixes']['explicit_list']:
        # Create affix list that replicates for each agent (like preliminary simulation.sh)
        base_affixes = cfg_dict['lexicon']['affixes']['explicit_list']
        if cfg_dict['lexicon']['affixes']['split_among_agents']:
            # Replicate base affixes for each agent (like simulation.sh line 64)
            num_agents = cfg_dict['population']['num_agents']
            replicated_affixes = base_affixes * num_agents
        affixes = None
    else:
        raise ValueError("No affix template or explicit list provided")
    
    # Create rule bundles
    rule_list = [RULES[rule_name] for rule_name in cfg_dict['phonology']['rules']]
    rule_bundles = [rule_list]  # Single bundle for now
    
    # Create affix list that replicates for each agent (like preliminary simulation.sh)
    base_affixes = cfg_dict['lexicon']['affixes']['explicit_list']
    if cfg_dict['lexicon']['affixes']['split_among_agents']:
        # Replicate base affixes for each agent (like simulation.sh line 64)
        num_agents = cfg_dict['population']['num_agents']
        replicated_affixes = base_affixes * num_agents
    else:
        replicated_affixes = base_affixes
    
    # Create grammar config
    grammar = GrammarConfig(
        stems=stems,
        affixes=affixes,
        rule_bundles=rule_bundles,
        num_stems=cfg_dict['lexicon']['stems']['count'],
        num_affixes=len(replicated_affixes),
        num_dialects=cfg_dict['phonology']['dialects'],
        affix_list=replicated_affixes,
        split_affix_list_among_agents=cfg_dict['lexicon']['affixes']['split_among_agents'],
        agent_is_dialect=True,
        dialect_different_stems=cfg_dict['lexicon']['dialect_different_stems'],
    )
    
    # Create agent config
    agent = AgentConfig(
        adoption_policy={"kind": "bernoulli", "p": cfg_dict['population']['probability_of_acceptance']},
        extension_policy={"kind": cfg_dict['extension']['method'], "prob": cfg_dict['extension']['prob'], "k": cfg_dict['extension']['k']},
        contact_policy={"kind": cfg_dict.get('communication', {}).get('contact_policy', 'random')},
        utterance_length=cfg_dict.get('communication', {}).get('utterance_length', 1)
    )
    
    # Create network config  
    network = NetworkConfig(
        kind=cfg_dict['population']['network']['type']
    )
    
    # Create population config
    population = PopulationConfig(
        num_agents=cfg_dict['population']['num_agents'],
        grammar=grammar,
        agent=agent,
        network=network
    )
    
    # Create scheduler config
    scheduler = SchedulerConfig(
        kind=cfg_dict.get('scheduler', {}).get('type', 'sequential'),
        seed=cfg_dict.get('scheduler', {}).get('seed'),
        comm_order=cfg_dict.get('scheduler', {}).get('comm_order', 'sequential'),
        ext_order=cfg_dict.get('scheduler', {}).get('ext_order', 'sequential')
    )
    
    # Create simulation config
    return SimulationConfig(
        population=population,
        ticks=cfg_dict['iterations'],
        scheduler=scheduler,
    )

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cfg", help="YAML/JSON file with SimulationConfig")
    args = ap.parse_args()

    cfg_dict = yaml.safe_load(open(args.cfg))
    sim_cfg = yaml_to_simulation_config(cfg_dict)    # convert YAML to objects
    sim = Simulation(sim_cfg)
    sim.run()
    
if __name__ == "__main__":
    main()