"""Parse the JSON responses used by the HSE VKR Vue application.

Discovered from downloaded /n/stat/vkr/app.js, November 23, 2026.
API response examples have not yet been captured locally: allow aliases, fail
visibly if required fields are absent, never fabricate thesis metadata.
"""
from __future__ import annotations

import re
from urllib.parse import urljoin

from bs4 import BeautifulSoup

PROGRAM = "Финансовые технологии и анализ данных"
ROOT = "https://www.hse.ru"
ID_RE = re.compile(r"(?:/edu/vkr/)?(\d+)$")
YEAR_RE = re.compile(r"\b(20(?:1[7-9]|2[0-6]))\b")


def plain_text(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, dict):
        value = value.get("text") or value.get("title") or value.get("name") or ""
    if isinstance(value, list):
        value = " ".join(plain_text(x) for x in value)
    text = BeautifulSoup(str(value), "html.parser").get_text(" ", strip=True)
    return re.sub(r"\s+", " ", text).strip()


def value_for(item: dict, *names: str) -> object:
    for name in names:
        val = item.get(name)
        if val is not None and val != "":
            return val
    return None


def nested_name(item: dict, *names: str) -> str | None:
    val = value_for(item, *names)
    if isinstance(val, dict):
        val = value_for(val, "title", "name", "full_name", "fio", "label")
    return plain_text(val) or None


def supervisors_info(item: dict) -> tuple[str | None, str | None]:
    """HSE sends `supervisors` as [{name, url}, ...], sometimes singular.

    Preserve multiple names in the existing string field and use the first
    supervisor's profile URL as `supervisor_url`.
    """
    raw = value_for(item, "supervisors", "supervisor", "scientific_adviser", "advisor", "head")
    entries = raw if isinstance(raw, list) else ([raw] if raw is not None else [])
    names = []
    urls = []
    for entry in entries:
        if isinstance(entry, dict):
            name = nested_name(entry, "name", "title", "full_name", "fio", "label")
            url = value_for(entry, "url", "link", "href")
        else:
            name, url = plain_text(entry) or None, None
        if name:
            names.append(name)
        if url:
            urls.append(urljoin(ROOT, str(url)))
    return (", ".join(names) or None, urls[0] if urls else None)


def parse_year(value: object) -> int | None:
    if value is None:
        return None
    match = YEAR_RE.search(plain_text(value))
    return int(match.group(1)) if match else None


def parse_grade(value: object) -> int | None:
    if isinstance(value, dict):
        value = value_for(value, "value", "rating", "grade")
    if value is None:
        return None
    match = re.search(r"^(10|[1-9])(?:[\.,]0)?$", plain_text(value))
    return int(match.group(1)) if match else None


def source_id(item: dict) -> str | None:
    value = value_for(item, "id", "vkr_id", "diploma_id", "pk", "url", "link")
    if isinstance(value, dict):
        value = value.get("id")
    match = ID_RE.search(str(value).rstrip("/")) if value is not None else None
    return match.group(1) if match else None


def extract_items(payload: object) -> list[dict]:
    """Find document array without misinterpreting filter option lists."""
    if isinstance(payload, list):
        return [item for item in payload if isinstance(item, dict)]
    if isinstance(payload, dict):
        for name in ("items", "results", "diplomas", "list", "rows", "data", "entries", "files"):
            child = payload.get(name)
            if isinstance(child, (list, dict)):
                return extract_items(child)
    raise ValueError("Unknown VKR API list response shape: " +
                     (", ".join(payload.keys()) if isinstance(payload, dict) else type(payload).__name__))


def parse_listing(payload: object) -> list[dict]:
    output = []
    for raw in extract_items(payload):
        identity = source_id(raw)
        if not identity:
            raise ValueError("VKR item without source ID; available keys: " + ", ".join(raw.keys()))
        title = nested_name(raw, "title", "name", "work_title", "topic")
        # The listing may omit year; the individual record can provide it.
        year = parse_year(value_for(raw, "year", "defense_year", "defence_year", "graduation_year"))
        supervisor, supervisor_url = supervisors_info(raw)
        output.append({
            "id": identity,
            "url": f"{ROOT}/edu/vkr/{identity}",
            "title": title or "",
            "year": year,
            "grade": parse_grade(value_for(raw, "rating", "grade", "mark", "score")),
            "student": nested_name(raw, "author", "student", "fio", "student_name"),
            "supervisor": supervisor,
            "supervisor_url": supervisor_url,
            "faculty": nested_name(raw, "orgUnit", "faculty", "campus"),
            "program": PROGRAM,
        })
    return output


def parse_detail(payload: object) -> dict:
    if not isinstance(payload, dict):
        raise ValueError("Unexpected VKR detail type: " + type(payload).__name__)
    item = payload.get("single", payload.get("data", payload))
    if not isinstance(item, dict):
        raise ValueError("Unexpected VKR detail structure")
    # Some API implementations nest thesis fields under 'file'.
    body = item.get("file", item)
    if not isinstance(body, dict):
        body = item
    data = dict(item)
    data.update(body)
    supervisor, sup_url = supervisors_info(data)
    return {
        "title": nested_name(data, "title", "name", "work_title", "topic"),
        "abstract": plain_text(value_for(data, "abstract", "annotation", "description", "summary", "abstract_ru")),
        "year": parse_year(value_for(data, "year", "defense_year", "defence_year", "graduation_year")),
        "grade": parse_grade(value_for(data, "rating", "grade", "mark", "score")),
        "student": nested_name(data, "author", "student", "fio", "student_name"),
        "supervisor": supervisor,
        "supervisor_url": sup_url,
        "faculty": nested_name(data, "orgUnit", "faculty", "campus"),
    }
