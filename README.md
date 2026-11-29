# HSE VKR RAG

Учебный QA-ассистент по архиву выпускных квалификационных работ НИУ ВШЭ (Homework 3). Помогает найти исследования, выбрать тему диплома и научного руководителя.

**332 ВКР · 996 синтетических вопросов HyPE · 5 RAG + 2 baseline · 40 вопросов benchmark.**

Стек: Python 3.12+, uv, LangChain / LangGraph, GigaChat, Chroma, BM25, Tavily.

## Быстрый старт

Все команды выполнять из корня репозитория.

```bash
uv sync
# Только при первой настройке, если файлов ещё нет:
cp .env.example .env
cp .env.langsmith.example .env.langsmith
```

В `.env` заполнить `GIGACHAT_CREDENTIALS` и `TAVILY_API_KEY`; настройки моделей, embeddings и поиска уже предусмотрены в примере. В `.env.langsmith` при необходимости указать LangSmith API key и project. Облачный tracing опционален.

Если локальные индексы отсутствуют или требуют синхронизации:

```bash
uv run vkr-index
uv run vkr-index-questions
```

Корпус и синтетические вопросы уже подготовлены; повторный сбор не нужен.

## Запуск ассистентов

```bash
uv run langgraph dev
```

Открыть ссылку LangGraph Studio из вывода сервера. Локальный API: http://127.0.0.1:2024.

| ID | Graph ID |
|---|---|
| A1 Only LLM | `only_llm` |
| A2 Web | `web` |
| A3 Sparse | `sparse_rag` |
| A4 Semantic | `semantic_rag` |
| A5 Semantic HyPE | `semantic_hype_rag` |
| A6 Hybrid | `hybrid_semantic_rag` |
| A7 Hybrid HyPE | `hybrid_hype_rag` |

## Тесты и benchmark

```bash
uv run pytest -q
uv run python smoke_tests/hybrid_ping.py
uv run python smoke_tests/hybrid_ping.py --hype
```

Открыть [notebooks/benchmark.ipynb](notebooks/benchmark.ipynb) в VS Code с Python kernel проекта (.venv) либо:

```bash
uv run --with ipykernel --with notebook jupyter notebook notebooks/benchmark.ipynb
```

Сервер для benchmark не требуется. Результаты сохраняются в `notebooks/results/<run_id>/`. Для короткой проверки установить `LIMIT_PER_DATASET=1` в первой code-ячейке.

## Структура

```text
data/                    # корпус, синтетические вопросы, Chroma, датасеты
src/vkr_searcher/        # application, adapters, agents, entrypoints
notebooks/               # benchmark и аналитические отчёты
smoke_tests/             # проверки интеграций
tests/                   # unit-тесты
docs/                    # обзор, архитектура, история и презентация
langgraph.json           # графы LangGraph Studio
```

## Документация и результаты

- [Презентация — 5 слайдов](docs/presentation/slides.md) — короткий рассказ о проекте, подходах и результатах.
- [Подробный конспект презентации](docs/presentation/speaker_notes.md) — объяснение каждого слайда, формулы метрик, примеры расчётов, grounding, filter compliance и интерпретация выводов.
- [Итоговый отчёт benchmark v2](notebooks/benchmark_report_v2.md) — подробный анализ пяти датасетов и семи ассистентов, таблицы и примеры ответов.
- [Обзор проекта](docs/project_overview.md) — архитектура, организация кода, данные, retrieval-алгоритмы и настройка приложения.
- [Первый отчёт benchmark v1](notebooks/benchmark_report_v1.md) — исторический эксперимент.
- [Задание HW3](hw3_task.md) — требования приёмки.

В итоговом прогоне Hybrid HyPE достигает 87,73% Recall@5 при прямом поиске, но в полном агентном режиме качество зависит от корректности tool calling. Ограничения оценки и соответствия требованиям HW3 описаны в обзоре.
