"""Tests for statistical metrics over stem signatures."""

import pandas as pd

from src.stats import compute_statistics, signature_distribution


def test_signature_distribution_with_weights() -> None:
    signatures = [[0, 1], [0, 1], [1, 2]]
    weights = [1.0, 2.0, 1.0]
    dist = signature_distribution(signatures, weights)
    assert set(dist["signature"]) == {"0-1", "1-2"}
    mass_lookup = dict(zip(dist["signature"], dist["mass"]))
    assert mass_lookup["0-1"] == 3.0
    assert mass_lookup["1-2"] == 1.0
    assert abs(dist["probability"].sum() - 1.0) < 1e-9


def test_compute_statistics_summarises_distribution() -> None:
    df = pd.DataFrame(
        {
            "lexeme_id": ["a", "b", "c"],
            "lemma": ["a", "b", "c"],
            "signature": [[0, 0], [0, 1], [0, 1]],
            "lemma_freq": [10.0, 5.0, 1.0],
        }
    )

    summary, dist_df = compute_statistics(df, topk=2, weight_column="lemma_freq")
    assert summary["N_lemmas"] == 3
    assert summary["N_signatures"] == 2
    assert summary["topk"] == 2
    assert "dominant_signatures" in summary
    assert len(dist_df) == 2
