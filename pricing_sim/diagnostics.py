"""Audit the censoring convention.

Keeping the paper's convention (Δ = 1(D ≤ Y)) has a price that must be
stated out loud: when S = Y, the label Δ = 1 says "demand was exactly Y",
which a real firm cannot know — a tie and a stockout look identical.

This module makes that price measurable instead of implicit.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def audit(observed: pd.DataFrame) -> dict:
    """Summary of the convention as actually materialised in the data.

    A record with ``sales == inventory`` either sold out (D > Y) or met demand
    exactly (D == Y).  Under Δ = 1(D ≤ Y) the second group is labelled
    *observed*; the number of such labels is exactly how many records were
    resolved by peeking at D.
    """
    sales = observed.sales.to_numpy(int)
    inventory = observed.inventory.to_numpy(int)
    delta = observed.delta.to_numpy(int)
    sold_out = sales == inventory
    censored = delta == 0
    revealed = int(np.sum(sold_out & ~censored))      # 只有 D == Y 才可能
    return {
        "n": int(len(observed)),
        "n_sold_out": int(sold_out.sum()),
        "n_censored": int(censored.sum()),
        "censoring_rate": float(censored.mean()),
        "n_ties_revealed": revealed,
        "share_of_sold_out_revealed": float(revealed / max(sold_out.sum(), 1)),
        "n_zero_inventory": int((inventory == 0).sum()),
    }


def honest_delta(observed: pd.DataFrame) -> np.ndarray:
    """The censoring indicator an observer could actually compute: 1(S < Y)."""
    return (observed.sales.to_numpy(int) < observed.inventory.to_numpy(int)).astype(int)


def convention_gap(observed: pd.DataFrame) -> dict:
    """How far the two conventions are apart on this sample."""
    paper = observed.delta.to_numpy(int)
    honest = honest_delta(observed)
    flipped = int(np.sum(paper != honest))
    return {
        "paper_censoring_rate": float((paper == 0).mean()),
        "honest_censoring_rate": float((honest == 0).mean()),
        "n_flipped": flipped,
        "flipped_share": float(flipped / len(observed)),
    }
