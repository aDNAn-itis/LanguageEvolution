"""Metric helpers for collecting time-series data from a simulation."""

from typing import Dict
import core.forms.synonyms as syn
from pathlib import Path

def artifacts(population, tick: int, *, data_dir: str = None) -> Dict[str, float]:
    """Dump TXT/PNG artifacts for generation ``tick``.

    Returns the population-level reward dict for convenience.
    """
    base_dir = "data"
    # Accept either a relative subdir name or an absolute path; if the caller
    # passed something like "preliminary", nest under data/; if it already
    # starts with base_dir, keep as-is.
    if not data_dir:
        resolved = Path(base_dir) / "default"
    else:
        p = Path(data_dir)
        resolved = p if p.is_absolute() or str(p).startswith(base_dir) else Path(base_dir) / p

    img_outdir = resolved / f"images_{tick:02d}"
    img_outdir.mkdir(parents=True, exist_ok=True)

    lexicon_outdir = resolved / f"lexicons_{tick:02d}"
    lexicon_outdir.mkdir(parents=True, exist_ok=True)

    sigs_outdir = resolved / f"signatures_{tick:02d}"
    sigs_outdir.mkdir(parents=True, exist_ok=True)

    heights = []
    reward = population.compute_system_rewards()
    with (resolved / f"output_{tick:02d}.txt").open("w") as stm:
        stm.write(f"System reward: {reward}\n")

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
            # Save per-stem signatures and their truncated variants
            with open(sigs_outdir / f"agent_{ag.idx}_{tick:02d}_sigs.tsv", "w") as s:
                for i in range(len(ag.morphology.stem_list)):
                    sig = ag.morphology.stem_alternation_signature(i)
                    trunc_sig = ag.morphology.prob_threshold_signature(i, prob=1e-6)
                    tag = 1 if sig == trunc_sig else 0
                    s.write(f"{tag}\t{sig}\t{trunc_sig}\n")

    syn.summary_image_table(
        [ag.morphology.create_synonym_system().summary_image(prob_sort=True)
         for ag in population.agents],
        height=max(heights),
    ).save(img_outdir / f"all_agents_{tick:02d}.png")

    return reward