"""HSE VKR JSON API collector -> one resumable JSONL file."""
from __future__ import annotations

import json
import os
import random
import time
from pathlib import Path
from urllib.parse import urlparse

import requests

from vkr_searcher.core.logger import get_logger
from vkr_searcher.application.models import VKR
from vkr_searcher.application.preprocessing.parsing.parser import PROGRAM, parse_detail, parse_listing

LOG = get_logger(__name__)
API_URL = "https://www.hse.ru/n/vkr/api/"
UNIT_ID = "206022084"  # value of data-unit in the program archive HTML
DEFAULT_OUTPUT = Path("data/vkr.jsonl")


def load_records(path: Path) -> dict[str, VKR]:
    if not path.exists():
        return {}
    records = {}
    with path.open(encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                item = VKR(**json.loads(line))
            except (ValueError, TypeError) as exc:
                raise ValueError(f"Invalid JSONL line {line_no} in {path}") from exc
            records[item.id] = item
    return records


def save_records(path: Path, records: dict[str, VKR]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ordered = sorted(records.values(), key=lambda item: (item.year, int(item.id)))
    tmp = path.with_name(path.name + ".tmp")
    try:
        with tmp.open("w", encoding="utf-8") as stream:
            for i, item in enumerate(ordered, 1):
                item.id_number = i
                stream.write(json.dumps(item.to_dict(), ensure_ascii=False) + "\n")
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


class HSEClient:
    """Sequential HTTP client, no rate-limit circumvention."""

    def __init__(self, delay: float = 2.0, session: requests.Session | None = None):
        if delay < 1.0:
            raise ValueError("delay must be >= 1 second")
        self.delay = delay
        self.last_fetch: float | None = None
        self.session = session if session is not None else requests.Session()
        self.session.headers.update({
            "User-Agent": "HSE-VKR-coursework/0.1 (academic research)",
            "Accept-Language": "ru,en;q=0.8",
            "Accept": "application/json",
            "x-portal-language": "ru",
        })

    def get(self, url: str, *, params: dict | None = None) -> object:
        if urlparse(url).hostname not in {"hse.ru", "www.hse.ru"}:
            raise ValueError("URL outside allowed HSE host")
        if self.last_fetch is not None:
            wait = self.delay + random.uniform(0, 0.5) - (time.monotonic() - self.last_fetch)
            if wait > 0:
                time.sleep(wait)
        self.last_fetch = time.monotonic()
        response = self.session.get(url, params=params, timeout=35, allow_redirects=True)
        if response.status_code in {403, 429}:
            raise RuntimeError(f"HSE denied request HTTP {response.status_code}: {url}. Stop and verify access.")
        response.raise_for_status()
        if urlparse(response.url).hostname not in {"hse.ru", "www.hse.ru"}:
            raise ValueError("Unexpected redirect outside HSE")
        try:
            return response.json()
        except ValueError as exc:
            raise RuntimeError(f"API returned non-JSON for {response.url}. Content type: "
                               f"{response.headers.get('Content-Type')}") from exc


def save_debug(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def collect(
    *,
    output: Path = DEFAULT_OUTPUT,
    max_pages: int = 34,
    max_items: int | None = None,
    delay: float = 2.0,
    start_year: int = 2017,
    end_year: int = 2026,
    refresh: bool = False,
    client: HSEClient | None = None,
) -> dict[str, int]:
    """Collect from API. Persist every new record, keep id_number contiguous.

    On unknown API JSON, save first response for accurate schema adaptation.
    Note: the precise API pagination parameter and response fields still
    require verification against a captured response.
    """
    if max_pages < 1 or (max_items is not None and max_items < 1):
        raise ValueError("max_pages and max_items must be positive")
    if start_year > end_year:
        raise ValueError("start_year must be <= end_year")
    records = load_records(output)
    client = client or HSEClient(delay)
    collected = 0
    first_ids: tuple[str, ...] | None = None

    for page in range(1, max_pages + 1):
        params = {"unit": UNIT_ID, "page": page}
        LOG.info("API listing %d/%d unit=%s", page, max_pages, UNIT_ID)
        payload = client.get(API_URL, params=params)
        if page == 1:
            save_debug(output.parent / "vkr_api_sample.json", payload)
        try:
            cards = parse_listing(payload)
        except ValueError as exc:
            debug = output.parent / "vkr_api_sample.json"
            save_debug(debug, payload)
            raise RuntimeError(f"Unrecognized VKR API response; saved {debug}: {exc}") from exc

        ids = tuple(card["id"] for card in cards)
        if page > 1 and ids and ids == first_ids:
            raise RuntimeError(
                "API returned the same entries for page 1 and page 2; "
                "pagination parameter likely differs. Stopping to avoid an incomplete corpus."
            )
        if page == 1:
            first_ids = ids
        if not cards:
            LOG.info("No records at page %d: stopping.", page)
            break
        LOG.info("API listed %d records on page %d", len(cards), page)
        for card in cards:
            if card["year"] is not None and not start_year <= card["year"] <= end_year:
                continue
            if card["id"] in records and not refresh:
                # Repair metadata missing in previously collected JSONL rows
                # directly from the listing, without re-fetching abstracts.
                existing = records[card["id"]]
                updated = False
                for field in ("supervisor", "supervisor_url", "faculty", "grade"):
                    val = card.get(field)
                    if getattr(existing, field) is None and val is not None:
                        setattr(existing, field, val)
                        updated = True
                if updated:
                    save_records(output, records)
                    LOG.info("Backfilled metadata for existing VKR %s", card["id"])
                continue
            if max_items is not None and collected >= max_items:
                LOG.info("Reached pilot cap %d", max_items)
                return {"total": len(records), "new": collected}
            detail_payload = client.get(API_URL.rstrip("/") + "/" + card["id"])
            try:
                detail = parse_detail(detail_payload)
            except ValueError as exc:
                save_debug(output.parent / f"vkr_detail_debug_{card['id']}.json", detail_payload)
                raise RuntimeError(f"Unexpected detail schema for {card['id']}") from exc
            if page == 1 and collected == 0:
                save_debug(output.parent / "vkr_detail_sample.json", detail_payload)
            merged = dict(card)
            merged.update({key: value for key, value in detail.items() if value is not None})
            if merged["year"] is None:
                raise RuntimeError(f"Missing year for HSE source {card['id']}; not saving partial record")
            if not start_year <= merged["year"] <= end_year:
                continue
            if not merged["title"]:
                raise RuntimeError(f"Missing title for HSE source {card['id']}")
            if not merged["abstract"]:
                LOG.warning("Empty abstract for %s (verify API field)", card["id"])
            record = VKR(id_number=0, **merged)
            records[record.id] = record
            save_records(output, records)
            collected += 1
            LOG.info("Saved %s year=%s total=%d", record.id, record.year, len(records))
    if not output.exists():
        save_records(output, records)
    LOG.info("Completed total=%d new=%d", len(records), collected)
    return {"total": len(records), "new": collected}
