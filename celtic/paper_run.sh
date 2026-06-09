#!/bin/bash
## 28/100 seeds had a 40/10 split
## Use seed 161
python3 celtic/run.py --adoption_prob=0.2 --mutation_prob=0.2 --num_agents=50 --balanced --run --nutts=400 --nits=1200 --yaml=run_templ_2.yml --novelty=0.6 --agent_selection=degree_high --seed=161
python3 celtic/run.py --adoption_prob=0.2 --mutation_prob=0.2 --num_agents=50 --nobalanced --run --nutts=400 --nits=1200 --yaml=run_templ_2.yml --novelty=0.6 --agent_selection=degree_high --seed=161
python3 celtic/run.py --adoption_prob=0.2 --mutation_prob=0.2 --num_agents=50 --balanced --run --nutts=400 --nits=1200 --yaml=run_templ_2.yml --novelty=0.6 --agent_selection=degree_low --seed=161
