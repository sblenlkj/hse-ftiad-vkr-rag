"""Validate typed benchmark fixtures and original evidence resolution."""
from pathlib import Path

import pytest
from pydantic import ValidationError

from vkr_searcher.application.evaluation.dataset_loader import DatasetLoader
from vkr_searcher.application.evaluation.vkr_loader import VKRLoader
from vkr_searcher.application.models.dataset import DatasetItem
from vkr_searcher.application.models.vkr import VKR

ROOT = Path(__file__).resolve().parents[2]


def test_all_benchmark_datasets():
    datasets = DatasetLoader(ROOT / "data/datasets").load_all()
    corpus = VKRLoader(ROOT / "data/vkr.jsonl")
    assert {d.id for d in datasets} == {"D1", "D2", "D3", "D4", "D5"}
    assert all(len(d.items) == 8 for d in datasets)
    assert sum(len(d.items) for d in datasets) == 40
    assert len({i.id for d in datasets for i in d.items}) == 40
    for dataset in datasets:
        for item in dataset.items:
            evidence = corpus.get_relevant(item)
            assert [v.id for v in evidence] == item.relevant_vkr_ids
            assert all(isinstance(v, VKR) for v in evidence)
            if item.filters:
                for vkr in evidence:
                    filters = item.filters
                    if filters.supervisor is not None:
                        assert vkr.supervisor is not None
                        assert vkr.supervisor.split()[0] == filters.supervisor
                    if filters.year_from is not None:
                        assert vkr.year >= filters.year_from
                    if filters.year_to is not None:
                        assert vkr.year <= filters.year_to
    d5 = next(d for d in datasets if d.id == "D5")
    assert sum(not item.answerable for item in d5.items) == 5
    assert sum(not item.relevant_vkr_ids for item in d5.items) == 3
    assert all(item.answerable for d in datasets if d.id != "D5" for item in d.items)
    for item in (i for d in datasets for i in d.items):
        if item.id in {"D2-011", "D2-012"}:
            f = item.filters
            matches = {v.id for v in corpus.records.values()
                       if v.supervisor and v.supervisor.split()[0] == f.supervisor
                       and (f.year_from is None or v.year >= f.year_from)
                       and (f.year_to is None or v.year <= f.year_to)}
            assert matches == set(item.relevant_vkr_ids)


def test_unknown_source_is_not_silently_ignored():
    corpus = VKRLoader(ROOT / "data/vkr.jsonl")
    item = DatasetItem(id="test", question="Question?", expected_answer="Answer",
                       relevant_vkr_ids=["unknown"], answerable=True)
    with pytest.raises(KeyError):
        corpus.get_relevant(item)


def test_duplicate_gold_ids_rejected():
    with pytest.raises(ValidationError):
        DatasetItem(id="test", question="Question?", expected_answer="Answer",
                    relevant_vkr_ids=["42", "42"], answerable=True)


def test_missing_corpus(tmp_path):
    with pytest.raises(FileNotFoundError):
        VKRLoader(tmp_path / "missing.jsonl")
