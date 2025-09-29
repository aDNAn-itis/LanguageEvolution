#!/bin/bash
python3 launcher/make_launcher.py \
        --max_per_submit=30 \
        --data_dir=experiment02_output \
        --job_name=language_evolution_experiment02 \
        --adoption_policy=bernoulli \
        --form_is_target=true \
        --compression=false \
        --number_of_stems=1000 \
        --number_of_agents=100 \
        --noallow_all_initial_rules
