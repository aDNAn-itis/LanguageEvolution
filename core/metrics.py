"""Metric helpers for collecting time-series data from a simulation."""
from __future__ import annotations

from typing import Dict
import core.morphology.synonyms as syn
from pathlib import Path

def artifacts(population, tick: int, *, root: str = None) -> Dict[str, float]:
    """
    Dump TXT / PNG artefacts for generation *tick*.  No simulation knobs here.
    """

    if root is None:
        root = "data/default"
    
    outdir = Path(root) / f"images_{tick:02d}"
    outdir.mkdir(parents=True, exist_ok=True)

    heights = []
    with (Path(root) / f"output_{tick:02d}.txt").open("w") as stm:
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
                outdir / f"agent_{ag.idx}_{tick:02d}_lexicon.txt"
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
            img.save(outdir / f"agent_{ag.idx:02d}.png")
            heights.append(img.height)

    syn.summary_image_table(
        [ag.morphology.create_synonym_system().summary_image(prob_sort=True)
         for ag in population.agents],
        height=max(heights),
    ).save(outdir / f"all_agents_{tick:02d}.png")

    # optional scalars for the CSV
    return {"system_reward": population.compute_system_rewards()}