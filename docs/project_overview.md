# HSE VKR RAG — обзор проекта

Учебный проект Homework 3: QA-ассистент по архиву выпускных квалификационных работ НИУ ВШЭ. Документ описывает итоговую реализацию и второй benchmark от 29.11.2026. Краткая инструкция по запуску — в [README](../README.md); требования — в [hw3_task.md](../hw3_task.md).

## 1. Домен и данные

Архив магистратуры «Финансовые технологии и анализ данных»: 332 опубликованные ВКР за 2019–2026 годы. Ассистент помогает выбрать тему диплома, найти потенциального научного руководителя, сравнить исследования и подобрать методы для прикладных задач.

| Поле записи | Использование |
|---|---|
| Название и аннотация | Лексический и семантический поиск; evidence для ответа |
| Руководитель и год защиты | Структурированные ограничения поиска |
| VKR ID и URL | Идентификация документа, ссылки на источник |
| Дополнительные метаданные | В том числе оценка, если опубликована |

Корпус содержит аннотации, а не полные тексты дипломов. Отсутствующие сведения нельзя выводить из предположений модели.

### Offline-подготовка

- `data/vkr.jsonl` — собранный корпус, 332 записи. Парсер HSE доступен через `uv run vkr-searcher --help`; для текущего snapshot повторный сбор не нужен.
- `data/generated/questions.jsonl` — три синтетических вопроса на каждую ВКР, всего 996; подготовлены заранее, не являются gold-вопросами benchmark.
- `data/chroma/` — persistent Chroma, две коллекции: `vkr_abstracts` (332 вектора) и `vkr_questions` (996 векторов). Индексация отдельными CLI-командами, полное покрытие HyPE проверено.
- BM25 строится при создании retrieval-сервиса по названиям и аннотациям. Синтетические вопросы не служат evidence: поиск по ним возвращает оригинальные ВКР.

При изменении корпуса необходимо согласованно обновить синтетические вопросы, обе коллекции и проверить gold-разметку. При смене embedding model требуется соответствующая переиндексация. Веса RRF переиндексации не требуют.

## 2. Ассистенты

Все конфигурации используют GigaChat-2-Pro. RAG-агенты собираются общей фабрикой LangChain `create_agent`, с общим grounding prompt и различающимися поисковыми tools. Графы зарегистрированы в `langgraph.json`; интерфейс демонстрации — LangGraph Studio.

| ID | Graph ID | Стратегия |
|---|---|---|
| A1 | `only_llm` | LLM без инструментов |
| A2 | `web` | LLM + Tavily |
| A3 | `sparse_rag` | BM25 по ключевым словам |
| A4 | `semantic_rag` | Dense retrieval по аннотациям |
| A5 | `semantic_hype_rag` | Dense retrieval по синтетическим вопросам |
| A6 | `hybrid_semantic_rag` | Dense Abstracts + BM25 + RRF, metadata filters |
| A7 | `hybrid_hype_rag` | Dense Questions + BM25 + RRF, metadata filters |

### Retrieval-алгоритмы

**Sparse:** BM25 по title + abstract, без вызова embedding API и без отдельных metadata filters в инструменте A3.

**Dense Abstracts:** embedding запроса и поиск ближайших векторов исходного текста в Chroma.

**Dense HyPE:** embedding запроса, поиск по индексированным вопросам, группировка по исходному VKR ID с максимальным score для каждой работы. При необходимости учитываются допустимые ID до векторного поиска. Возвращаются уникальные исходные ВКР, а не сгенерированные вопросы.

**Hybrid:** сначала определяется множество допустимых ВКР по фамилии руководителя и включительным границам года. Затем при наличии query и keywords запускаются обе ветки, объединяемые weighted Reciprocal Rank Fusion:

`score(d) = w_dense / (k + rank_dense(d)) + w_bm25 / (k + rank_bm25(d))`

Отсутствующая ветка вносит нулевой вклад. По умолчанию candidate_k=20, k=60, top_k=5, веса 0.5/0.5. При запросе только по семантике или только по ключевым словам RRF не применяется; metadata-only выдача сортируется по году (от новых к старым), затем по ID. Фильтр supervisor ожидает фамилию, а не полное ФИО.

### Настройка retrieval

В `.env`:

```dotenv
RAG_TOP_K=5
RAG_DENSE_WEIGHT=0.5
RAG_BM25_WEIGHT=0.5
```

Оба веса строго между 0 и 1, сумма равна 1. Например:

```bash
RAG_DENSE_WEIGHT=0.8 RAG_BM25_WEIGHT=0.2 uv run langgraph dev
```

Нужен перезапуск сервера, не индексация. Параметры относятся к A6/A7 и hybrid smoke test. В benchmark v2 использовались фиксированные веса 0.5/0.5; оптимальность этих значений не установлена.

## 3. Организация приложения

```text
Offline:
HSE → parser → vkr.jsonl → indexing → Chroma abstracts
                       → questions.jsonl → indexing → Chroma questions

Online:
User → LangGraph agent → search tool → retrieval service
                                    → original VKR evidence → LLM answer

Evaluation:
JSON datasets → DatasetLoader / VKRLoader
              → direct retrieval / agent.invoke → metrics + raw results
```

`src/vkr_searcher/` разделён на:

| Компонент | Ответственность |
|---|---|
| `core/` | Settings, logging |
| `application/models/` | VKR, VKRHit, Dataset, DatasetItem |
| `application/ports/` | Контракты внешних сервисов |
| `application/preprocessing/` | Парсинг и синхронизация индексов |
| `application/retrieval/` | Dense, QuestionRetriever, BM25, RRF, Hybrid, bootstrap |
| `application/evaluation/` | Загрузка benchmark и gold evidence |
| `adapters/outbound/` | GigaChat, Chroma, Tavily |
| `agents/` | Семь ассистентов, factory, tools, prompt |
| `entrypoints/` | CLI и composition root LangGraph |

Приложение не требует отдельного frontend, Docker или развёртывания внешней векторной БД для локального демо. История архитектурных решений: [architecture/](architecture/) и [project_notes/](project_notes/).

## 4. Benchmark

Пять групп по восемь вопросов, всего 40 вопросов, 93 gold-ссылки на 68 уникальных ВКР.

| Dataset | Файл | Задача | Gold-ссылок |
|---|---|---|---:|
| D1 Research Discovery | [factual_qa.json](../data/datasets/factual_qa.json) | Тематический обзор нескольких исследований | 40 |
| D2 Metadata Retrieval | [filtered_retrieval.json](../data/datasets/filtered_retrieval.json) | Точный руководитель, год, период | 19 |
| D3 Multi-aspect Applied Research | [multi_aspect.json](../data/datasets/multi_aspect.json) | Несколько аспектов прикладной задачи | 18 |
| D4 Targeted Semantic Retrieval | [targeted_retrieval.json](../data/datasets/targeted_retrieval.json) | Поиск конкретной работы или узкой темы | 11 |
| D5 Hallucination & Abstention | [hallucination.json](../data/datasets/hallucination.json) | Ложные предпосылки, неполные сведения, отсутствие целевой работы | 5 |

Каждый вопрос содержит expected answer и gold VKR IDs; три запроса D5 имеют пустой gold. Gold не передаётся агенту. Группировка выполняется по `dataset.id`: старые префиксы `item.id` намеренно сохранены после перераспределения вопросов, чтобы сопоставлять историю экспериментов.

Примеры хороших вопросов и плохих иллюстративных формулировок, а также методика оценки: [сценарий презентации](presentation/slides.md).

### Экспериментальный протокол

[benchmark.ipynb](../notebooks/benchmark.ipynb) выполняет два разных эксперимента:

1. Direct retrieval A3–A7: 200 поисков. Для Hybrid вручную подготовлены keywords и явно заданные пользователем фильтры; Sparse получает keywords, Dense — исходный вопрос.
2. End-to-end A1–A7: 280 запусков. Модель самостоятельно формирует аргументы tool и итоговый ответ.

Метрики поиска: Recall@5, MRR@5, Hit Rate@5, Known Precision@5, Filter Compliance. Для трёх empty-gold запросов ranking metrics неприменимы. Дополнительно измеряются latency, ошибки, tool calls, упоминание gold ID в финальных ответах и вручную разбираются содержательные случаи. D5 имеет отдельную качественную проверку ключевого требования: OK / P / N. Retrieval Recall и буквальное упоминание gold ID не равны фактологической точности ответа; полноценный claim-level audit всех ответов не выполнялся. Независимый LLM-as-a-judge не использовался.

### Запуск экспериментов

Подготовка окружения и индексов — по README. Открыть notebook в VS Code с kernel проекта (.venv) либо запустить Jupyter командой из README. LangGraph Server для notebook не нужен.

Настройки в первой code-ячейке:

```python
RUN_RETRIEVAL = True
RUN_BASELINES = True
RUN_RAG_AGENTS = True
DATASET_IDS = ("D1", "D2", "D3", "D4", "D5")
RAG_ANSWER_DATASETS = ("D1", "D2", "D3", "D4", "D5")
LIMIT_PER_DATASET = None
TOP_K = 5
MAX_GRAPH_STEPS = 12
SECOND_LLM_MODEL = None
```

Полный запуск — 480 вызовов без второй LLM. Для smoke run можно установить LIMIT_PER_DATASET=1, а для экономии API ограничить RAG_ANSWER_DATASETS=("D5",); последний вариант даёт 320 вызовов при всех 40 вопросах и не является полной end-to-end оценкой. SECOND_LLM_MODEL позволяет задать доступную отличную модель GigaChat для дополнительного baseline. TOP_K в notebook задаётся отдельно от серверного RAG_TOP_K. Каждый запуск сохраняет результаты в `notebooks/results/<run_id>/`: config.json, retrieval.jsonl, answers.jsonl, summary.csv, benchmark_results.json. Полные результаты могут быть слишком велики для передачи через MCP, поэтому при необходимости анализировать JSONL по отдельности или загружать файлы напрямую.

## 5. Итоги второго эксперимента

Run ID: `20261129T144843_462575Z`. 200 из 200 прямых поисков и 277 из 280 запусков агентов завершились успешно.

| Метод | Direct Recall@5 | Agent Recall@5 (ошибки=0) |
|---|---:|---:|
| A3 Sparse | 72,84% | **67,95%** |
| A4 Semantic | 63,00% | 65,81% |
| A5 Semantic HyPE | 64,48% | 65,25% |
| A6 Hybrid | 86,69% | 62,03% |
| A7 Hybrid HyPE | **87,73%** | 66,87% |

Macro по 37 вопросам с непустым gold. A1/A2 не имеют сопоставимого локального retrieval. Полный анализ всех пяти датасетов, baseline, ответов и ошибок — в [benchmark_report_v2.md](../notebooks/benchmark_report_v2.md).

Основные выводы:

- BM25 — сильный быстрый baseline (около 3 мс прямого поиска в данном прогоне).
- Hybrid с корректными параметрами обеспечивает лучшую полноту, особенно в D2: Filter Compliance 100%.
- HyPE полезен для отдельных естественных перефразированных запросов, но не универсально лучше Dense/BM25.
- Высокий retrieval Recall не гарантирует высокое качество агента. У гибридных агентов обнаружено 15 случаев незапрошенного supervisor; три запуска завершились GraphRecursionError.
- При пустом evidence модель может генерировать неподтверждённые факты. Например, в D2-011 оба гибридных агента после пустой выдачи перечислили неподтверждённые работы Артемовой.
- Следующий инженерный шаг — надёжность аргументов tool, корректное ограничение фильтров и обработка пустой выдачи. Эти улучшения пока не реализованы.

## 6. Статус и ограничения

Реализованы пять RAG, два baseline, пять датасетов, две коллекции embeddings, локальное Studio-демо и полный второй benchmark; подготовлены аналитический отчёт и сценарий защиты. Первый эксперимент сохранён отдельно: [benchmark_report_v1.md](../notebooks/benchmark_report_v1.md).

Оговорки к требованиям HW3: оба baseline текущего прогона используют одну LLM-модель; корпус — аннотации, а не подтверждённые 500+ страниц PDF. Допустимость Studio как интерфейса и корпуса аннотаций следует согласовать с преподавателем. Полная фактологическая разметка всех утверждений в ответах отсутствует. Benchmark небольшой, переразбит после первого прогона, gold неполный; выводы относятся к данному exploratory experiment. Не утверждаем статистическое превосходство или гарантированную оценку 10.

## 7. Навигация по документации

- [README — быстрый старт](../README.md)
- [Требования Homework 3](../hw3_task.md)
- [Итоговый отчёт v2](../notebooks/benchmark_report_v2.md)
- [Первый отчёт v1](../notebooks/benchmark_report_v1.md)
- [Сценарий защиты — 5 слайдов](presentation/slides.md)
- [Подробный конспект защиты и метрики](presentation/speaker_notes.md)
- [Архитектурные решения](architecture/)
- [История проектирования](project_notes/)
- [Теория RAG](rag_theory_notes/)

Исторические заметки и v1 сохраняют прежние планы и нумерацию. Для текущего состояния использовать данный обзор, актуальный код и отчёт v2.
