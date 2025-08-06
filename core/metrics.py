"""Metric helpers for collecting time-series data from a simulation."""
from __future__ import annotations

from typing import Dict
import core.forms.synonyms as syn
from pathlib import Path

def artifacts(population, tick: int, *, data_dir: str = None) -> Dict[str, float]:
    """
    Dump TXT / PNG artefacts for generation *tick*.  No simulation knobs here.
    """
    base_dir = "data"
    if data_dir is None:
        data_dir = f"{base_dir}/default"
    else: 
        data_dir = f"{base_dir}/{data_dir}"

    img_outdir = Path(data_dir) / f"images_{tick:02d}"
    img_outdir.mkdir(parents=True, exist_ok=True)

    lexicon_outdir = Path(data_dir) / f"lexicons_{tick:02d}"
    lexicon_outdir.mkdir(parents=True, exist_ok=True)

    sigs_outdir = Path(data_dir) / f"signatures_{tick:02d}"
    sigs_outdir.mkdir(parents=True, exist_ok=True)

    heights = []
    with (Path(data_dir) / f"output_{tick:02d}.txt").open("w") as stm:
        stm.write(f"System reward: {population.compute_system_rewards()}\n")

        for ag in population.agents:
            stm.write("*" * 80 + "\n")
            stm.write(f"{ag}\n")

            patterns = ag.morphology.stem_alternate_pattern_stats()
            pp = ag.morphology.pattern_probability_mass
            for i, pat in enumerate(patterns):
                stm.write(f"Pattern {i}:\t{pat}\t{pp[pat]:0.4f}\t"
                          f"{len(patterns[pat])}\n")
                for inst in patterns[pat][:5]:
                    stm.write(f"{inst}\n")

            ag.morphology.write_lexicon(
                lexicon_outdir / f"agent_{ag.idx}_{tick:02d}_lexicon.txt"
            )

            ss = ag.morphology.create_synonym_system()
            stm.write(f"{ss.variation_cost=}\n")
            stm.write(f"{ss.weighted_variation_cost=:0.2f}\n")
            stm.write(f"{ss.individual_cost=}\n")
            stm.write(f"{ss.weighted_individual_cost=:0.2f}\n")
            stm.write(f"{ss.signature_cost=:0.2f}\n")
            for size in ss.variation:
                stm.write(
                    " ".join([str(size), f"{ss.variation_probs[size]:0.4f}:"] +
                              [syn.signature_to_string(s, add_one=False)
                               for s in ss.variation[size]])
                    + "\n"
                )

            img = ss.summary_image(prob_sort=True)
            img.save(img_outdir / f"agent_{ag.idx:02d}.png")
            heights.append(img.height)
            sigs = [
                ag.morphology.stem_alternation_signature(ag.morphology.stem_list[i])
                for i in range(len(ag.morphology.stem_list))
            ]
            trunc_sigs = [
                ag.morphology.stem_alternation_signature(ag.morphology.stem_list[i])
                for i in range(len(ag.morphology.stem_list))
            ]
            for sig, trunc_sig in zip(sigs, trunc_sigs):
                tag = 1 if sig == trunc_sig else 0
                with open(sigs_outdir / f"agent_{ag.idx}_{tick:02d}_sigs.tsv", "w") as s:
                    s.write(f"{tag}\t{sig}\t{trunc_sig}\n")

    syn.summary_image_table(
        [ag.morphology.create_synonym_system().summary_image(prob_sort=True)
         for ag in population.agents],
        height=max(heights),
    ).save(img_outdir / f"all_agents_{tick:02d}.png")

    return 