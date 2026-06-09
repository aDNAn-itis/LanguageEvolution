#!/bin/bash
#
# This is the best configuration reported in the paper.
python3 romance/run.py \
        --run \
        --num_agents=40 \
        --nits=500 \
        --nutts=100 \
        --stem_form_is_target \
        --noaffix_form_is_target \
        --slot_proportional_weighting \
        --sigmoid_scale=5.0 \
        --adoption_method=bernoulli \
        --adoption_prob=0.6 \
        --novelty=0.6 \
        --forms=verbs.txt \
        --mentorship_mode=random \
        --yaml=run_split_templ.yml \
        --split_point=150 \
        --main_seed=831 \
        --use_classes \
        --change_prob=0.08 \
        --isc_introduction=140 \
        --destress=50 \
        --ticks_per_generation=10
# After the above is finished, we extract the patterns of interest.
BASE=romance_run_split_templ_100_40_bernoulli_0.6_0.08_no-0.6_true_false_831_snap_to_shape_0.7_spw-true_random_5.0_isc_140_split_150_ds_50_tpg_10_cls_true
python3 romance/romance_patterns.py --base="${BASE}" >"data/${BASE}/stats.txt"
# Then plot
python3 romance/plot.py --output romance/plots/plot.png "data/${BASE}/stats.txt"
