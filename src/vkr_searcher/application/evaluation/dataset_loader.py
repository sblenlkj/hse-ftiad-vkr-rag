"""Load validated benchmark datasets from a configured directory."""
from pathlib import Path

from vkr_searcher.application.models.dataset import Dataset


class DatasetLoader:
    def __init__(self, directory: Path) -> None:
        self.directory = Path(directory)

    def load(self, filename: str) -> Dataset:
        path = self.directory / filename
        return Dataset.model_validate_json(path.read_text(encoding="utf-8"))

    def load_all(self) -> list[Dataset]:
        paths = sorted(self.directory.glob("*.json"))
        if not paths:
            raise ValueError(f"No datasets in {self.directory}")
        datasets = [self.load(path.name) for path in paths]
        if len({dataset.id for dataset in datasets}) != len(datasets):
            raise ValueError("Duplicate dataset IDs")
        item_ids = [item.id for dataset in datasets for item in dataset.items]
        if len(set(item_ids)) != len(item_ids):
            raise ValueError("Duplicate item IDs across datasets")
        return datasets
