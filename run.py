import yaml, argparse
import random
import numpy as np
from core.simulation import Simulation
from core.lexicon.lexicon import Lexicon
from core.lexicon.templates import TEMPLATES
from core.phonology.phonrules import RULES
import core.phonology.rule_library as rl
from core.config import SimulationConfig, PopulationConfig, GrammarConfig, AgentConfig, NetworkConfig, SchedulerConfig, OutputConfig

def yaml_to_simulation_config(cfg_dict):
    """Convert YAML config dict to SimulationConfig object."""
    
    # Optional global seed for reproducibility
    global_seed = cfg_dict.get('seed')

    stems = Lexicon(
        template=TEMPLATES[cfg_dict['lexicon']['stems']['template']],
        other_templates=[TEMPLATES[t] for t in cfg_dict['lexicon']['stems']['other_templates']]
    )
    affixes = Lexicon(
        template=TEMPLATES[cfg_dict['lexicon']['affixes']['template']],
        length_balance=True,
    )

    base_alist = cfg_dict['lexicon']['affixes'].get('explicit_list', None)
    if base_alist:
        num_agents = cfg_dict['population']['num_agents']          # e.g. 10
        affix_list = base_alist * num_agents                  # list of str
    else:
        affix_list = None

    if cfg_dict['phonology']['rules']:
        rule_list = [RULES[rule_name] for rule_name in cfg_dict['phonology']['rules']]
        rule_bundles = [rule_list] 
    else:
        rule_bundles = [
            rl.CONSERVATIVE_1,
            rl.CONSERVATIVE_2,
            rl.RADICAL_1,
            rl.RADICAL_2,
            rl.FRONTING_APOCOPE_FORTITION,
        ]
    
    grammar = GrammarConfig(
        stems=stems,
        affixes=affixes,
        rule_bundles=rule_bundles,
        num_stems=cfg_dict['lexicon']['stems']['count'],
        num_affixes=cfg_dict['lexicon']['affixes'].get('count', None),
        num_dialects=cfg_dict['phonology']['dialects'],
        affix_list=affix_list,
        split_affix_list_among_agents=cfg_dict['lexicon']['affixes']['split_among_agents'],
        agent_is_dialect=True,
        dialect_different_stems=cfg_dict['lexicon']['dialect_different_stems'],
        seed=global_seed,
    )
    
    # Seed policies if not explicitly provided
    contact_cfg = dict(cfg_dict['communication'])
    if global_seed is not None and 'seed' not in contact_cfg:
        contact_cfg['seed'] = global_seed

    extension_cfg = dict(cfg_dict['extension'])
    if global_seed is not None and 'seed' not in extension_cfg:
        extension_cfg['seed'] = global_seed

    agent = AgentConfig(
        adoption_policy=cfg_dict['adoption_policy'],
        extension_policy=extension_cfg,
        contact_policy=contact_cfg,
        utterance_length=cfg_dict['population']['utterance_length'],
    )
    
    network = NetworkConfig(
        kind=cfg_dict['population']['network']['type'],
        seed=cfg_dict['population']['network'].get('seed', global_seed)
    )
    
    population = PopulationConfig(
        num_agents=cfg_dict['population']['num_agents'],
        grammar=grammar,
        agent=agent,
        network=network
    )
    
    scheduler = SchedulerConfig(
        kind=cfg_dict.get('scheduler', {}).get('type', 'sequential'),
        seed=cfg_dict.get('scheduler', {}).get('seed', global_seed),
        comm_order=cfg_dict.get('scheduler', {}).get('comm_order', 'sequential'),
        ext_order=cfg_dict.get('scheduler', {}).get('ext_order', 'sequential')
    )
    
    output = OutputConfig.from_dict(cfg_dict.get('output', {}) or {})

    return SimulationConfig(
        population=population,
        ticks=cfg_dict['iterations'],
        scheduler=scheduler,
        # Accept plain subdir name (e.g., "preliminary"). Core metrics will nest under data/.
        data_dir=cfg_dict.get('data_dir', 'default'),
        overwrite_output_dir=cfg_dict.get('overwrite_output_dir', False),
        output=output,
    )

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cfg", help="YAML/JSON file with SimulationConfig")
    args = ap.parse_args()

    cfg_dict = yaml.safe_load(open(args.cfg))
    
    # Set global seeds before constructing any random-dependent objects
    global_seed = cfg_dict.get('seed')
    if global_seed is not None:
        random.seed(global_seed)
        np.random.seed(global_seed)
    sim_cfg = yaml_to_simulation_config(cfg_dict)    # convert YAML to objects
    sim = Simulation(sim_cfg)
    sim.run()
    
if __name__ == "__main__":
    main()