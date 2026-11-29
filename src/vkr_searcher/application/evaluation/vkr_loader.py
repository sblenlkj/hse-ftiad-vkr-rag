"""In-memory original VKR corpus for inspecting gold evidence in evaluation."""
from pathlib import Path

from vkr_searcher.application.models.dataset import DatasetItem
from vkr_searcher.application.models.vkr import VKR
from vkr_searcher.application.preprocessing.parsing.searcher import load_records


class VKRLoader:
    def __init__(self, corpus_path: Path) -> None:
        path = Path(corpus_path)
        if not path.is_file():
            raise FileNotFoundError(path)
        self.records = load_records(path)
        if not self.records:
            raise ValueError(f"Empty VKR corpus: {path}")

    def get(self, identity: str) -> VKR:
        return self.records[identity]

    def get_many(self, ids: list[str]) -> list[VKR]:
        return [self.get(identity) for identity in ids]

    def get_relevant(self, item: DatasetItem) -> list[VKR]:
        """Resolve gold evidence in its declared order; fail on unknown IDs."""
        return self.get_many(item.relevant_vkr_ids)
