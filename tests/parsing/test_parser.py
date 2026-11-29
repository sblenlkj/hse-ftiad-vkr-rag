"""Pure parsing tests: no HTTP, no persistent storage."""
import pytest

from vkr_searcher.application.preprocessing.parsing.parser import (
    extract_items,
    parse_detail,
    parse_grade,
    parse_listing,
    parse_year,
    supervisors_info,
)


def api_item(**overrides):
    item = {
        "id": 1163760902,
        "title": "Исследование моделей",
        "year": 2026,
        "rating": 9,
        "student": "Иванов Иван",
        "orgUnit": {"title": "Факультет компьютерных наук"},
        "supervisors": [
            {"name": "Масютин Алексей Александрович", "url": "https://www.hse.ru/org/persons/14279019"}
        ],
    }
    item.update(overrides)
    return item


def test_parse_listing_from_real_api_shape():
    payload = {"lang": "ru", "success": True, "data": [api_item()], "total": 1}
    record = parse_listing(payload)[0]

    assert record["id"] == "1163760902"
    assert record["year"] == 2026
    assert record["grade"] == 9
    assert record["student"] == "Иванов Иван"
    assert record["supervisor"] == "Масютин Алексей Александрович"
    assert record["supervisor_url"] == "https://www.hse.ru/org/persons/14279019"
    assert record["faculty"] == "Факультет компьютерных наук"


def test_parse_detail_with_html_abstract_and_missing_rating():
    payload = {
        **api_item(rating=None),
        "file": None,
        "abstract": "<p>Первая часть.</p><p>Вторая часть.</p>",
    }
    record = parse_detail(payload)

    assert record["abstract"] == "Первая часть. Вторая часть."
    assert record["grade"] is None
    assert record["supervisor"] == "Масютин Алексей Александрович"


def test_parse_detail_with_multiple_supervisors():
    payload = api_item(supervisors=[
        {"name": "Первый", "url": "/org/persons/11"},
        {"name": "Второй", "url": "/org/persons/22"},
    ])
    result = parse_detail(payload)

    assert result["supervisor"] == "Первый, Второй"
    assert result["supervisor_url"] == "https://www.hse.ru/org/persons/11"


def test_parse_listing_with_empty_data():
    assert parse_listing({"data": [], "total": 0}) == []


def test_parse_listing_rejects_missing_source_id():
    with pytest.raises(ValueError, match="without source ID"):
        parse_listing({"data": [{"title": "No source identifier"}]})


@pytest.mark.parametrize("payload", [None, {}, {"unknown": []}, "not-json"])
def test_extract_items_rejects_unknown_schema(payload):
    with pytest.raises(ValueError, match="Unknown VKR API"):
        extract_items(payload)


@pytest.mark.parametrize(
    ("value", "expected"),
    [(2017, 2017), ("2026", 2026), ("2016", None), (None, None)],
)
def test_parse_year(value, expected):
    assert parse_year(value) == expected


@pytest.mark.parametrize(
    ("value", "expected"),
    [(10, 10), ("7", 7), (None, None), (0, None), (11, None)],
)
def test_parse_grade(value, expected):
    assert parse_grade(value) == expected


def test_supervisors_info_when_missing():
    assert supervisors_info({}) == (None, None)
