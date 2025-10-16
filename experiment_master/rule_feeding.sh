#!/bin/sh
SEEDS=$(cat experiment_master/.seeds)
DIR=experiment_master/feeding_data
mkdir -p "${DIR}"
STEMS="S_CVCCVCj S_CVC S_CVCCV"
AFFIXES="S_VC S_CVC"
for STEM in ${STEMS}
do
    for AFFIX in ${AFFIXES}
    do
        for SEED in ${SEEDS}
        do
            OUTFILE="${DIR}/rules_${SEED}_${STEM}_${AFFIX}.tsv"
            echo "${OUTFILE}"
            python3 core/phonology/test_feeding.py \
                    --num_base_forms=100 \
                    --num_affixes=6 \
                    --depth=6 \
                    --seed="${SEED}" \
                    --template="${STEM}" \
                    --affix_template="${AFFIX}" \
                    --outfile="${OUTFILE}"
        done
    done
done
