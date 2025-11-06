"""Tests for plotting helpers (logic only; rendering uses Agg backend)."""

from pathlib import Path

import pandas as pd

from src.plots import _plot_cumulative_topk, _plot_signature_frequency, _signature_distribution


def _sample_signature_table() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "signature": [[0, 0, 1], [0, 1, 1], [0, 1, 1]],
            "lemma": ["parlare", "finire", "sentire"],
            "lemma_freq": [5.0, 2.0, 3.0],
        }
    )


def test_signature_distribution_returns_representatives() -> None:
    df = _sample_signature_table()
    dist = _signature_distribution(df, weights="lemma_freq")
    assert set(dist["signature_label"]) == {"0-1-1", "0-0-1"}
    representative = dist.loc[dist["signature_label"] == "0-1-1", "representative"].iloc[0]
    assert representative == "finire"
    assert abs(dist["probability"].sum() - 1.0) < 1e-9


def test_plot_helpers_write_files(tmp_path: Path) -> None:
    df = _sample_signature_table()
    dist = _signature_distribution(df)
    _plot_signature_frequency(dist, tmp_path, top_n=2, fmt="png", dpi=72, label_style="text", representation="orth")
    _plot_cumulative_topk(dist, tmp_path, max_k=5, fmt="png", dpi=72, representation="orth")
    frequency_path = tmp_path / "signature_frequencies.png"
    cumulative_path = tmp_path / "cumulative_topk.png"
    assert frequency_path.exists()
    assert cumulative_path.exists()
