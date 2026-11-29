# VKR scraper — реализация через uv

Основная инструкция: ../../README.md.

Состав: модель `VKR` в `src/vkr_searcher/models/vkr.py`; парсер HTML и сборщик в `parsing/parser.py` и `parsing/searcher.py`; CLI в `entrypoints/parser_run.py`. Запуск через `uv run vkr-searcher`.

После пилотного запуска проверить реальный HTML, корректность аннотации, наличие оценок, перечисление страниц, год, программу и количество карточек. Первый известный риск — фактическая разметка страницы может отличаться от тестовой. Пока нет подтверждения полного обхода 2017–2026.

Logging: `core/logger.py` (единственная публичная граница настройки и получения logger). Тестирование: `pytest` в `tests/core`, `tests/models`, `tests/parsing`; запуск `uv sync && uv run pytest -q`. Старые unittest-тесты перемещены в `docs/legacy_unittest_scraper.py`.

Инкрементальный `id_number`: последовательный 1..N в выходном файле; HSE `id` — постоянный источник истины. Повторный запуск не создаёт дубликатов.
