#!/bin/bash
for f in AIHistoricalLinguist/data/aihl_ranked/*/lexicons/centroid_00.jsonl
do
    langname=$(echo $f | awk -F'/' '{print $4}')
    cp $f AIHistoricalLinguist/data/synth_${langname}_00.jsonl
done
