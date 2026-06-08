#!/bin/bash
for lexicon in empirical_stem_allomorphy/data/segmented/estonian/rule_based/segmented_forms.csv \
                   empirical_stem_allomorphy/data/segmented/finnish/rule_based/segmented_forms.csv \
                   empirical_stem_allomorphy/data/segmented/french/llm/segmented_forms.csv \
                   empirical_stem_allomorphy/data/segmented/hungarian/llm/segmented_forms.csv \
                   empirical_stem_allomorphy/data/segmented/italian/llm/segmented_forms.csv \
                   empirical_stem_allomorphy/data/segmented/latin/llm/segmented_forms.csv
do
    base=$(echo ${lexicon} |\
               sed 's?empirical_stem_allomorphy/data/segmented/??' |\
               sed 's?/rule_based/segmented_forms.csv??' |\
               sed 's?/llm/segmented_forms.csv??')
    echo "${base}"
    python3 AIHistoricalLinguist/tools/lexicons_to_jsonl.py \
            --new_style \
            --real_lexicon="${lexicon}" \
            --jsonl="AIHistoricalLinguist/data/${base}"
    python3 AIHistoricalLinguist/tools/lexicons_to_jsonl.py \
            --new_style \
            --real_lexicon="${lexicon}" \
            --disguise \
            --jsonl="AIHistoricalLinguist/data/${base}_disguised"
done
