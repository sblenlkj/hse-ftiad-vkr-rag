"""Collector tests use injected fake API clients, never the network."""
import json

import pytest

from vkr_searcher.application.models import VKR
from vkr_searcher.application.preprocessing.parsing.searcher import (
    API_URL,
    UNIT_ID,
    collect,
    load_records,
    save_records,
)

SOURCE_ID = "1163760902"
SUPERVISOR_URL = "https://www.hse.ru/org/persons/14279019"


def api_item():
    return {
        "id": int(SOURCE_ID),
        "title": "Исследование моделей",
        "year": 2026,
        "rating": 9,
        "student": "Иванов Иван",
        "orgUnit": {"title": "Факультет компьютерных наук"},
        "supervisors": [{"name": "Масютин Алексей Александрович", "url": SUPERVISOR_URL}],
    }


def api_list():
    return {"success": True, "data": [api_item()], "total": 1}


def api_detail():
    return {**api_item(), "abstract": "<p>Агент с retrieval.</p>"}


def sample_record(identity, year):
    return VKR(
        id=identity,
        id_number=0,
        url=f"https://www.hse.ru/edu/vkr/{identity}",
        title="Тема",
        abstract="Аннотация",
        year=year,
        program="Финансовые технологии и анализ данных",
    )


class FakeClient:
    """Explicit dependency injection; guard against accidental extra HTTP calls."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def get(self, url, *, params=None):
        self.calls.append((url, params))
        if not self.responses:
            raise AssertionError(f"Unexpected call to {url}")
        return self.responses.pop(0)


def test_jsonl_round_trip_and_contiguous_ids(tmp_path):
    output = tmp_path / "data" / "vkr.jsonl"
    records = {"100": sample_record("100", 2026), "200": sample_record("200", 2019)}
    save_records(output, records)

    rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
    assert [row["id_number"] for row in rows] == [1, 2]
    assert [row["id"] for row in rows] == ["200", "100"]
    assert set(load_records(output)) == {"100", "200"}

    records = load_records(output)
    records["200"] = sample_record("200", 2019)
    save_records(output, records)
    assert len(output.read_text(encoding="utf-8").splitlines()) == 2


def test_load_records_missing_file(tmp_path):
    assert load_records(tmp_path / "absent.jsonl") == {}


def test_load_records_invalid_jsonl(tmp_path):
    output = tmp_path / "broken.jsonl"
    output.write_text('{"bad":', encoding="utf-8")

    with pytest.raises(ValueError, match="Invalid JSONL line 1"):
        load_records(output)


def test_collect_new_record(tmp_path):
    output = tmp_path / "vkr.jsonl"
    client = FakeClient([api_list(), api_detail()])

    result = collect(output=output, max_pages=1, client=client)
    stored = load_records(output)[SOURCE_ID]

    assert result == {"total": 1, "new": 1}
    assert client.calls == [
        (API_URL, {"unit": UNIT_ID, "page": 1}),
        (API_URL.rstrip("/") + "/" + SOURCE_ID, None),
    ]
    assert stored.supervisor == "Масютин Алексей Александрович"
    assert stored.supervisor_url == SUPERVISOR_URL
    assert stored.abstract == "Агент с retrieval."
    assert (tmp_path / "vkr_api_sample.json").exists()


def test_collect_resume_skips_detail_request(tmp_path):
    output = tmp_path / "vkr.jsonl"
    save_records(output, {SOURCE_ID: sample_record(SOURCE_ID, 2026)})
    client = FakeClient([api_list()])

    result = collect(output=output, max_pages=1, client=client)

    assert result == {"total": 1, "new": 0}
    assert len(client.calls) == 1


def test_collect_backfills_missing_metadata(tmp_path):
    output = tmp_path / "vkr.jsonl"
    save_records(output, {SOURCE_ID: sample_record(SOURCE_ID, 2026)})
    client = FakeClient([api_list()])

    collect(output=output, max_pages=1, client=client)
    stored = load_records(output)[SOURCE_ID]

    assert stored.supervisor == "Масютин Алексей Александрович"
    assert stored.supervisor_url == SUPERVISOR_URL
    assert stored.faculty == "Факультет компьютерных наук"
    assert stored.grade == 9


def test_collect_empty_listing_creates_empty_jsonl(tmp_path):
    output = tmp_path / "vkr.jsonl"
    client = FakeClient([{"data": [], "total": 0}])

    result = collect(output=output, max_pages=1, client=client)

    assert result == {"total": 0, "new": 0}
    assert output.exists()
    assert output.read_text(encoding="utf-8") == ""


def test_collect_rejects_repeat_page(tmp_path):
    client = FakeClient([api_list(), api_detail(), api_list()])

    with pytest.raises(RuntimeError, match="same entries"):
        collect(output=tmp_path / "vkr.jsonl", max_pages=2, client=client)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"max_pages": 0}, "positive"),
        ({"max_items": 0}, "positive"),
        ({"start_year": 2026, "end_year": 2017}, "start_year"),
    ],
)
def test_collect_invalid_options(tmp_path, kwargs, message):
    client = FakeClient([])
    with pytest.raises(ValueError, match=message):
        collect(output=tmp_path / "vkr.jsonl", client=client, **kwargs)
    assert client.calls == []


def test_collect_rejects_invalid_listing_without_network_retry(tmp_path):
    client = FakeClient([{"wrong": "format"}])
    with pytest.raises(RuntimeError, match="Unrecognized VKR API response"):
        collect(output=tmp_path / "vkr.jsonl", max_pages=1, client=client)
    assert (tmp_path / "vkr_api_sample.json").exists()
