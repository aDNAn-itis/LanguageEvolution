#!/bin/bash
# Final runs and plots for the paper.
#
mkdir -p korean/plots
#
NUM_AGENTS=50
FIRST_TREE=400
SECOND_TREE=800
ADOPTION_PROB=0.1
CHANGE_PROB=0.1
NOVELTY=0.6
echo "ADOPTION_PROB=${ADOPTION_PROB}" >korean/.pars
echo "CHANGE_PROB=${CHANGE_PROB}" >>korean/.pars
echo "FIRST_TREE=${FIRST_TREE}" >>korean/.pars
echo "SECOND_TREE=${SECOND_TREE}" >>korean/.pars
echo "NOVELTY=${NOVELTY}" >>korean/.pars
python3 korean/run.py \
        --count=400 \
        --adoption_prob="${ADOPTION_PROB}" \
        --change_prob="${CHANGE_PROB}" \
        --nits=1201 \
        --nutts=400 \
        --nouse_sample_weights \
        --templ=run_templ_2.yml \
        --output_base=korean_2 \
        --num_agents="${NUM_AGENTS}" \
        --first_tree="${FIRST_TREE}" \
        --second_tree="${SECOND_TREE}" \
        --novelty="${NOVELTY}" \
        --run
python3 korean/ka_stats_3.py --noview_plot
cp korean/.pars korean/.pars_0
#
NOVELTY=0.2
echo "ADOPTION_PROB=${ADOPTION_PROB}" >korean/.pars
echo "CHANGE_PROB=${CHANGE_PROB}" >>korean/.pars
echo "FIRST_TREE=${FIRST_TREE}" >>korean/.pars
echo "SECOND_TREE=${SECOND_TREE}" >>korean/.pars
echo "NOVELTY=${NOVELTY}" >>korean/.pars
python3 korean/run.py \
        --count=400 \
        --adoption_prob="${ADOPTION_PROB}" \
        --change_prob="${CHANGE_PROB}" \
        --nits=1201 \
        --nutts=400 \
        --nouse_sample_weights \
        --templ=run_templ_2.yml \
        --output_base=korean_2 \
        --num_agents="${NUM_AGENTS}" \
        --first_tree="${FIRST_TREE}" \
        --second_tree="${SECOND_TREE}" \
        --novelty="${NOVELTY}" \
        --run
python3 korean/ka_stats_3.py --noview_plot
cp korean/.pars korean/.pars_1
