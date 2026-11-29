"""In-memory BM25 with cached document term frequencies."""
from collections import Counter
from collections.abc import Mapping, Sequence
from math import log

from vkr_searcher.application.retrieval.normalization import PymorphyNormalizer


class BM25Search:
    def __init__(
        self, documents: Mapping[str, str], *, k1: float = 1.5, b: float = 0.75
    ) -> None:
        if k1 <= 0 or not 0 <= b <= 1:
            raise ValueError("Invalid BM25 parameters")
        self.normalizer = PymorphyNormalizer()
        self.k1, self.b = k1, b
        self.counts = {
            identity: Counter(self.normalizer.tokenize(text))
            for identity, text in documents.items()
        }
        self.lengths = {identity: sum(counts.values()) for identity, counts in self.counts.items()}

    def search(
        self, keywords: Sequence[str], *, ids: set[str] | None = None, top_k: int = 20
    ) -> list[tuple[str, float]]:
        if top_k < 1:
            raise ValueError("top_k must be positive")
        terms = set(self.normalizer.tokenize(" ".join(keywords)))
        candidates = sorted(self.counts if ids is None else self.counts.keys() & ids)
        if not terms or not candidates:
            return []

        n = len(candidates)
        avg_length = sum(self.lengths[i] for i in candidates) / n or 1.0
        df = Counter(term for i in candidates for term in self.counts[i] if term in terms)
        idf = {term: log(1 + (n - freq + 0.5) / (freq + 0.5)) for term, freq in df.items()}
        results = []
        for identity in candidates:
            counts = self.counts[identity]
            norm = self.k1 * (1 - self.b + self.b * self.lengths[identity] / avg_length)
            score = sum(
                idf[term] * counts[term] * (self.k1 + 1) / (counts[term] + norm)
                for term in sorted(terms) if counts[term]
            )
            if score > 0:
                results.append((identity, score))
        return sorted(results, key=lambda item: (-item[1], item[0]))[:top_k]
