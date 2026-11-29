# Application layer — проектирование индексации и retrieval

**Дата:** 28.11.2026  
**Статус:** базовая индексация и dense retrieval реализованы в коде, локальные тесты и API-запуск ещё не проверены; advanced-варианты остаются проектом. Выбранные ассистенты и их реальные файлы — в [06_selected_agents.md](./06_selected_agents.md). Теоретические варианты и benchmark остаются в [00_project_plan.md](./00_project_plan.md).

## Цель

Отделить **use cases и стратегию поиска** от конкретных клиентов. Агент выбирает нужный сервис, вызывает его и формирует ответ. Application не знает, используется ли Chroma, GigaChat или другой storage. Точки запуска создают конкретные реализации.

```text
preprocessing/parsing/ -> data/vkr.jsonl
                              |
entrypoints/index_run.py -> application.indexing -> EmbeddingPort + VectorIndexPort
                                                        |               |
                                                GigaChat adapter    Chroma adapter

agent a3/a4/a5/a6 -> application.retrieval strategies -> retrieval/storage ports
                         -> original VKR records -> evidence -> agent answer
```

## 1. Модели application

Предлагаемый минимальный набор:

| Модель | Поля / смысл |
|---|---|
| `VKR` | Уже существует: исходная работа и metadata, стабильный `id` |
| `IndexRecord` | `record_id`, `source_vkr_id`, `text`, `metadata`, `representation` (abstract / generated_question / cluster_summary) |
| `SearchHit` | `source_vkr_id`, `score`, `rank`, `method`, `title`, `abstract`, `url`, прочая metadata |
| `SearchFilters` | Опциональные `year_from`, `year_to`, `supervisor`, `grade_min` |
| `IndexStats` | `total`, `updated`, `deleted` |

Не обязательно создавать все dataclasses сразу: первая реализация требует прежде всего `VKR`, `SearchHit` и связанного с ним `source_vkr_id`. Для HyPE несколько `IndexRecord` могут соответствовать одному `VKR`.

## 2. Порты: какие действительно нужны

| Порт | Основные методы | Кто использует | Реализация |
|---|---|---|---|
| **EmbeddingPort** | `embed_documents(texts)`, `embed_query(text)` | Индексация, vector retrieval | GigaChat |
| **VectorIndexPort** | `upsert(records, embeddings)`, `search_by_vector(vector, filters, limit)`, `delete(ids)` | IndexingService, Dense/HyPE/RAPTOR | Chroma |
| **VKRRepositoryPort** | `list_all()`, `get_many(ids)`, `filter(filters)` | Индексация, metadata search, восстановление оригиналов | JSONL repository (сначала read-only) |
| **WebSearchPort** | `search(query, limit)` | Только Web Agent | Tavily |
| **LLMPort** | `invoke(messages)` или модель LangChain | Агент, offline HyPE question generation, RAPTOR summaries | GigaChat |

**Дополнительно, не на первом этапе:** `KeywordSearchPort` для BM25. Можно сначала реализовать BM25 как чистый application-компонент по 332 текстам, без отдельного внешнего порта; выделить порт только если будет второй backend или понадобится отдельное хранилище. Не создавать `RRFPort`: RRF — обычная чистая функция application.

**Существующий `VectorStorePort` требует пересмотра:** сейчас он одновременно принимает `corpus: Path`, читает исходные данные и делает embedding-query косвенно через адаптер. Это смешивает хранилище и use case. Новый порт для Chroma принимает **готовые векторы и metadata**, не знает путь к корпусу и не вызывает embedding API.

## 3. Сервисы и ответственность

### IndexingService (общий, первый к реализации)

1. Через `VKRRepositoryPort` читает опубликованные записи из JSONL.
2. Превращает каждую работу в один индексируемый текст **`title + "\\n\\n" + abstract`**.
3. Сопоставляет `source_vkr_id`, fingerprint текста, embedding model и representation.
4. Определяет новые, изменённые, удалённые записи (не повторяет GigaChat вызовы для неизменённых).
5. Вызывает `EmbeddingPort.embed_documents` пакетами, затем `VectorIndexPort.upsert`/ `delete`.
6. Возвращает `IndexStats`.

*Детали внутренней реализации:* метаданные и fingerprints хранятся в индексе; миграция/смена embedding model требует явной пересборки. Не создаём векторную БД отдельно для каждой небольшой стратегии, если namespace/collection достаточно. При HyPE и RAPTOR будут другие representation/index namespaces, не изменения исходной ВКР.

### DenseRetrievalService (R0)

`question -> embed_query -> vector search -> source_vkr_ids -> original VKRs -> SearchHit[]`.

Возвращает **оригинальные** работы; выдача содержит score/rank, но score не трактуется как вероятность ответа.

### HybridRetrievalService

`dense candidates + BM25 candidates -> hard metadata filtering -> RRF -> unique VKRs`.

Для структурных ограничений (`year`, `supervisor`, `grade`) фильтры применяются **до ранжирования или на этапе запроса к индексу**, где backend позволяет, а не только после top-5. BM25 можно начать с чистой функции поверх всех 332 документов.

### HyPERetrievalService

Offline `QuestionIndexingService`: LLM генерирует 3–5 вопросов **по содержимому каждой аннотации**, индексирует каждый с `source_vkr_id`. Online: embedding вопроса -> top synthetic questions -> **dedup по исходной ВКР** -> исходные аннотации. Вопросы/ответы, созданные LLM, не становятся источниками истины.

### RaptorRetrievalService (lite)

Offline: embeddings аннотаций -> clustering -> summaries кластеров -> индекс summary с `member_vkr_ids`. Online: поиск по summaries -> раскрытие релевантных кластеров -> выбор исходных работ -> evidence. Итоговая статистика по корпусу считается из исходных записей, не из summaries. **Один верхний уровень**; не строим рекурсивное дерево ради 332 аннотаций.

## 4. Структура application — небольшими шагами

```text
application/
  models/
    vkr.py                   # есть
    search.py                # есть, WebSearchResult
    retrieval.py             # предложено: SearchHit, SearchFilters
  ports/
    embeddings.py            # есть
    llm.py                   # есть
    web_search.py            # есть
    vector_store.py          # пересмотреть -> VectorIndexPort
    vkr_repository.py        # предложено
  indexing/
    service.py               # предложено, только общий abstract index сначала
  retrieval/
    dense.py                 # предложено
    hybrid.py                # позднее
    hype.py                  # позднее
    raptor.py                # позднее
```

Не нужно создавать все файлы сейчас. Начать с `VKRRepositoryPort`, уточнённого `VectorIndexPort`, `IndexingService` и `DenseRetrievalService`. `entrypoints/index_run.py` станет тонким вызовом `IndexingService`; текущая логика индексации внутри `adapters/outbound/chroma.py` будет перенесена без изменения поведения.

## 5. Правила сборки агентов и prompt

- **Агенты — отдельные файлы в `agents/`**, не в `application/`; application-сервисы ничего не знают об агентах.
- `a1_simple_llm.py`: plain `create_agent(model, tools=[])`. Для HW потребуются две **реальные** LLM-конфигурации/модели, а не два клона одного агента.
- `a2_web.py`: `create_agent` c **обязательным** `WebSearchPort`/Tavily tool, без `None` и silently degraded mode. Отсутствие Tavily — конфигурационная ошибка либо явное исключение из регистрации.
- `a3_semantic_rag.py` и будущие RAG получают `RetrievalService` и LLM; не содержат SDK, SQL/Chroma API, генерацию embeddings или чтение JSONL.
- `agents/prompt.py`: общие правила ответа вынести в одну константу; RAG-правила groundedness/citations должны быть одинаковыми между RAG-вариантами; веб-специфика не должна притворяться локальными источниками. Сейчас файл пуст, перенос промптов пока **не сделан**.
- `entrypoints/langgraph_agent.py` — единственное место wiring и регистрации готовых графов/агентов.

## 6. Порядок ближайшего рефакторинга

1. Исправить несоответствия путей после ручного переноса: entrypoint импортирует `agents.agent_web`, но реальный файл — `agents.a2_web`; также сверить LangGraph graph IDs и тесты.
2. Сделать WebSearch обязательным для `a2_web`; вынести тексты промптов в `agents/prompt.py`.
3. Зафиксировать модели `SearchHit` и `SearchFilters`, привести порты к минимальному набору.
4. Реализовать `VKRRepositoryPort` + JSONL adapter, вынести индексацию из Chroma adapter в `IndexingService`.
5. Реализовать DenseRetrievalService через порты, оставив один простой search path; после этого протестировать R0 и переходить к Hybrid.

**Вне текущего рефакторинга:** UI, Docker, реальные GigaChat/Tavily-вызовы, новые advanced ассистенты. Эти изменения не проверены на локальном Mac и не должны считаться реализованными по одному лишь описанию.


## 7. Реализация первого этапа (28.11.2026)

Утверждённое расположение offline-процессов: `application/preprocessing/parsing/` и `application/preprocessing/indexing/service.py`. Реализованы `IndexingService` в `service.py` (общая синхронизация записей и embeddings через порты) и `VKRIndexingService` в `vkr_service.py` (чтение JSONL и подготовка title + abstract). Внутрипроектные Python-импорты абсолютные, от корневого пакета `vkr_searcher`. ChromaVectorStore принимает готовые записи и векторы; DenseRetriever в `application/retrieval/dense.py` использует ту же коллекцию. JSONL пока читается существующей функцией load_records, отдельный repository port отложен до появления необходимости.

Конфигурация централизована в Settings: corpus_path, chroma_path, abstracts_collection, questions_collection, clusters_collection, questions_path, clusters_path. Конкретные значения передаются из entrypoints в конструкторы. Коллекции: vkr_abstracts, vkr_questions, vkr_clusters. Будущие файлы: data/generated/questions.jsonl и data/generated/clusters.json. Исходный корпус и производные JSON предназначены для Git; решение о коммите полного бинарного снимка Chroma оставлено пользователю. Векторная база — целый каталог, не только SQLite-файл.

Пока индексируется только vkr.jsonl. Вопросы и кластеры не созданы, их индексеры не реализованы. Новый VectorStorePort содержит list_metadata, upsert, delete, search_by_vector; фильтры добавим в Hybrid. Тесты используют fake ports. При отсутствии/пустом корпусе синхронизация не удаляет существующий индекс; смена embedding model требует явной пересборки. Изменение metadata также инициирует upsert с повторным embedding. Команда запуска: uv run vkr-index. Реальный индекс ещё не построен через файловый коннектор.

### Метаданные для будущей фильтрации

VKRIndexingService сохраняет source_vkr_id, title, abstract, year, grade, supervisor (исходное ФИО) и url. Если grade или supervisor равны None, поле не записывается в Chroma. Дополнительные флаги, нормализация, инициалы и program не нужны. Общий IndexingService добавляет технические fingerprint и model для инкрементальной индексации и проверки совместимости embeddings. Исходный embedding text остаётся title + abstract. Фильтрация будет реализована в Hybrid retrieval; сейчас подготовлены только метаданные. При повторной индексации изменение metadata в существующей реализации вызывает повторное вычисление embedding; оптимизация metadata-only update отложена. Если база уже построена со старой схемой, для гарантированного удаления старых ключей нужно пересоздать коллекцию, а не полагаться на merge при upsert.

### Ограничение длины embedding-текста (29.11.2026)

Первый реальный запуск GigaChat Embeddings получил HTTP 413: один текст содержал 541 токен при максимуме 514. В `vkr_service.py` добавлен `MAX_EMBEDDING_CHARS = 2000`: индексируется префикс объединённого title + abstract, полная аннотация сохраняется в metadata. Один embedding на ВКР, batch size не изменён. Ограничение в символах — эвристика, не гарантия соблюдения токенного лимита; повторный реальный запуск ещё не проверен. Добавлен unit-тест на обрезку и сохранение исходной аннотации. `smoke_tests/tavily_ping.py` проверяет реальный поиск через TavilySearchAdapter и TavilySettings отдельно от GigaChat.

### Проверка Dense Retrieval и настройка длины (29.11.2026)

Пользователь успешно построил индекс `vkr_abstracts` из 332 ВКР с лимитом 1500 символов. Реальный `smoke_tests/dense_ping.py` вернул пять результатов за 11.68 с, cosine similarity 0.8697–0.8755. Запрос о мошеннических транзакциях вернул тематически близкие финансовые ML-работы, но точная релевантность требует gold-разметки. Лимит теперь задаётся через `Settings.max_embedding_chars` (`MAX_EMBEDDING_CHARS=1500` в env), передаётся из index_run в VKRIndexingService; полная аннотация остаётся в metadata. При смене лимита повторный vkr-index обновляет записи с изменившимся индексируемым текстом по fingerprint. Новые unit-тесты пока не запускались.

### Hybrid Retrieval — реализация (29.11.2026)

Реализованы `application/retrieval/normalization.py` (pymorphy3: русские леммы, английские термины casefold), `bm25.py` (BM25 без синонимов, term frequencies в памяти, k1=1.5, b=0.75), `rrf.py` (weighted RRF, k=60) и `hybrid.py` (HybridRetriever). Общий VKRHit вынесен в `application/models/retrieval.py`, содержит supervisor и grade. BM25 использует полные title+abstract из metadata уже существующей коллекции vkr_abstracts; snapshot загружается при создании retriever, после переиндексации нужно пересоздать retriever. Фильтры supervisor (фамилия, casefold, ё/е) и year_from/year_to (включительно) формируют общий набор допустимых IDs до ранжирования обеих веток. Chroma query(ids=...) проверен по установленному SDK. По 20 кандидатов на ветку, либо больше при top_k>20; RRF weights 0.5/0.5, финальный top_k=5 из конфигурации. Только metadata — сортировка по году; только keywords — BM25; только query — dense. При отсутствии совпадений по metadata запрос embeddings не выполняется. Дополнительных коллекций и переиндексации нет. Добавлены tests/retrieval/test_hybrid.py и smoke_tests/hybrid_ping.py. Веса и глубина кандидатов пока параметры конструктора, не оптимизированы на benchmark. LangGraph A4 и LLM-извлечение структурированного запроса — следующий шаг после проверки retriever. uv.lock и локальные тесты ещё не обновлены/запущены.

### HyPE — замена dense-стратегии (29.11.2026)

Введён SemanticRetrieverPort (search(query, top_k, ids) -> list[VKRHit], IDs оригинальных ВКР). HybridRetriever зависит от него, а не от DenseRetriever. QuestionRetriever ищет по vkr_questions, переводит фильтр VKR IDs в question IDs, запрашивает до top_k * максимальное число вопросов на источник (ограничено количеством кандидатов), агрегирует max cosine similarity по source_vkr_id, возвращает уникальные оригинальные VKRHit из vkr_abstracts. RRF/BM25/metadata filtering не изменены. QuestionsIndexingService использует общий IndexingService и отдельную CLI vkr-index-questions; JSONL строго по три разных непустых вопроса на известный VKR ID, полное покрытие по умолчанию. --allow-partial разрешает smoke test с текущими 12 ВКР / 36 вопросами, но запрещает удаление ранее индексированных записей из неполного снимка. Метаданные вопроса: source_vkr_id, fingerprint, model; ID вида VKR_ID_q1. smoke_tests/hybrid_ping.py --hype использует новый retriever. Тесты добавлены, локальный запуск ещё не проверен. Для benchmark дождаться всех 332 ВКР / 996 вопросов и не смешивать synthetic questions с evaluation questions. Агенты ещё не изменены.

### Единая фабрика агентов (29.11.2026)

Пользователь подтвердил успешные тесты и HyPE smoke test на частичном индексе. application/retrieval/bootstrap.py: create_retrievers(embedder, abstracts_store, questions_store) собирает Semantic, Hybrid и HyPE без импортов SDK; entrypoints/langgraph_agent.py создаёт GigaChat/Chroma/Tavily и передаёт готовые retrievers агентам. agents/factory.py использует стандартный create_agent с одной tool, SingleSearchMiddleware принудительно выбирает именованную tool (GigaChat не поддерживает any), после ToolMessage убирает tools; ToolCallLimitMiddleware ограничивает один вызов за run, повторный вызов — ошибка. agents/tools.py сериализует оригинальные VKRHit в JSON; A4 и A6 используют одну и ту же schema search_vkr. Общий prompt.py для RAG, отдельные ограничения baseline/web. Tavily обязателен для сборки пяти графов. langgraph.json регистрирует agent_simple, agent_web, agent_simple_rag, agent_hybrid_rag, agent_hype_rag. Старый R0 StateGraph заменён; evidence теперь в ToolMessage, тесты адаптированы. Реальные tool calling, новые unit-тесты и Studio ещё не проверены. Для финального benchmark необходимо полное покрытие вопросами и отдельная вторая LLM.

### Упрощение agent factory и подготовка evaluation (29.11.2026)

По согласованию удалены SingleSearchMiddleware и ToolCallLimitMiddleware; стандартный create_agent, одна доступная tool, SEARCH_PROMPT разрешает повторный поиск. Пользователь подтвердил запуск Studio до этого изменения. Три JSON dataset по 10 вопросов, модели и loaders реализованы; см. [09_evaluation_design.md](./09_evaluation_design.md). Новые тесты ещё не запускались, ноутбуки не созданы.
