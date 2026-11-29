"""Weighted reciprocal rank fusion of document IDs."""
from collections import defaultdict
from collections.abc import Sequence


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[str]], *, weights: Sequence[float] | None = None,
    k: int = 60,
) -> list[tuple[str, float]]:
    if k < 1:
        raise ValueError("RRF k must be positive")
    if weights is None:
        weights = [1.0] * len(rankings)
    if len(weights) != len(rankings) or any(w < 0 for w in weights):
        raise ValueError("Invalid RRF weights")
    scores: dict[str, float] = defaultdict(float)
    for ranking, weight in zip(rankings, weights, strict=True):
        if not weight:
            continue
        for rank, identity in enumerate(dict.fromkeys(ranking), start=1):
            scores[identity] += weight / (k + rank)
    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))
