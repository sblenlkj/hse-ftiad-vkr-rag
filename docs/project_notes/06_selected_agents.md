# Зафиксированные ассистенты HW3 — реализационный контракт

**Дата решения:** 28.11.2026  
**Статус:** утверждённый shortlist для разработки; реализованы пока только простые варианты. **Этот файл — источник решений о составе ассистентов**, а не замена теоретическим конспектам `00_project_plan.md`, `01_lance_martin_video.md` и `02_rag_techniques_repo.md`.

## 1. Что именно реализуем

| Файл в `agents/` | Тип | Основной механизм | Данные/инструменты | Статус |
|---|---|---|---|---|
| `a1_simple_llm.py` | LLM baseline | Обычный `create_agent`, без инструментов и без локального корпуса | Одна из выбранных chat-моделей | Базовая реализация |
| `a2_web.py` | Web baseline | `create_agent` + один инструмент Tavily | Публичный веб | Базовая реализация; Tavily обязателен, без него не запускать |
| `a3_semantic_rag.py` | R0, dense RAG | GigaChat Embeddings → Chroma top-k → grounded answer | `title + abstract` | Базовая реализация |
| `a4_hybrid_rag.py` | Advanced RAG №1 | Dense + BM25 + metadata filters; RRF объединяет два ranked list | Аннотации, год/руководитель | Retrieval проверен; tool и агент реализованы, запуск ожидает проверки |
| `a6_hype_rag.py` | Advanced RAG №2 | Offline синтетические вопросы → question dense retrieval + BM25 аннотаций + фильтры + RRF | Отдельная коллекция вопросов, исходные ВКР | Реализован; частичный retrieval проверен, полный индекс и агент ожидают проверки |

**Итого:** **2 baseline-агента + 3 RAG-ассистента** = 5 конфигураций. RAPTOR исключён из реализации ради времени на evaluation; бонус за дополнительные RAG не является целью. Чтобы выполнить формулировку задания про **две LLM-baselines**, отдельно зафиксируем **две generative chat-модели** и сравним их на обычном `agent_simple` (и, если нужно, на `agent_web`). Вторая модель пока **не выбрана**; не считаем «два режима одного и того же GigaChat» автоматически двумя моделями. В UI не требуется отдельный агент под каждую модель.

**Ограничение задания:** корпус из 332 аннотаций пока не удовлетворяет требованию 500+ страниц PDF; это отдельный открытый вопрос, не решаемый добавлением агентов.

## 2. Принципы честного сравнения

- **Один корпус** `data/vkr.jsonl`, фиксированный snapshot, индексы привязаны к стабильному `vkr.id`.
- Для обычного dense / hybrid **одна ВКР — один документ**: `title + "\\n\\n" + abstract`. HyPE специально добавляет **альтернативный индекс синтетических вопросов**, но финальные факты берутся из реальных аннотаций.
- По возможности одинаковые генеративная модель, системный prompt для RAG-ответов, итоговое число **уникальных ВКР** в контексте, генеративные параметры и benchmark. Отличается retrieval.
- HyPE: вопросы генерируются **offline**, индексируются с `vkr.id`; dedup по источнику, синтетические вопросы **не являются evidence**.
- Hybrid: год и другие точные metadata restrictions — hard filters; BM25 и dense дают разные ranked lists; RRF не заменяет AND/фильтрацию.
- Метрики: Recall@5, MRR@10, nDCG@k, factual accuracy, hallucination/abstention, latency, стоимость. Поиск без локального корпуса не получает фиктивный Recall@k.
- Не выдавать неупомянутые в аннотациях детали за факты; ответ включает исходные URL и IDs.

## 3. Текущая организация кода и архитектурные границы

Структура проверена по локальному проекту **28.11.2026**, после ручного переноса:

```text
src/vkr_searcher/
  application/
    preprocessing/parsing/      # парсер и выгрузка JSONL
    preprocessing/indexing/     # offline indexing services
    retrieval/                  # online dense retrieval
    models/                     # VKR, WebSearchResult
    ports/                      # контракты внешних зависимостей
    # здесь добавим use cases индексации и retrieval
  adapters/outbound/
    gigachat.py                 # GigaChat chat / embeddings SDK
    chroma.py                   # Chroma storage/search
    tavily.py                   # web search API
  agents/
    prompt.py                   # общий prompt: пока пустой
    a1_simple_llm.py            # обычный LLM
    a2_web.py                   # LLM + обязательный Tavily
    a3_semantic_rag.py          # текущий R0 workflow
    a4_hybrid_rag.py            # пока пустой
    a6_hype_rag.py              # пока пустой
  entrypoints/
    parser_run.py
    index_run.py
    langgraph_agent.py          # composition root
```

**Правило зависимостей:** `agents` получают готовые application-сервисы и LLM через конструкторы/фабрики; не реализуют индексы, поиск, нормализацию выдачи и хранение. `application` использует свои модели и порты, **не импортирует Chroma, Tavily и GigaChat**. `adapters` реализуют порты; `entrypoints` создают конкретные адаптеры и связывают их с use cases и агентами.

**Индексация:** `index_run.py` остаётся тонкой CLI-точкой запуска. Индексация перенесена в `application/preprocessing/indexing/service.py`; ChromaVectorStore работает только с готовыми записями и векторами. DenseRetriever находится в `application/retrieval/dense.py`.

**Промпты:** один общий `agents/prompt.py` для базовых правил ответа, одинаковый RAG-specific блок grounding/citations для всех RAG, отдельное правило о веб-источниках для `a2_web`. Текущий `prompt.py` пустой; код пока использует inline промпты. Перенос промптов — отдельное небольшое изменение.

**Web Agent:** Tavily — обязательная зависимость `a2_web.py`. Если Tavily не настроен, Web Agent не регистрируем или явно останавливаем его сборку с ошибкой; **не** создаём агента без поискового инструмента. `a1_simple_llm.py` уже покрывает безинструментальный baseline.

**Текущее расхождение:** Импорт `agents.a2_web` исправлен; в `a2_web.py` web search пока optional, это осталось для отдельного рефакторинга. 29.11.2026 пользователь подтвердил успешный pytest; индексация и Dense/Hybrid smoke tests подтверждены; запуск LangGraph пока не проверен.

**Проектирование слоя application:** [`07_application_design.md`](./07_application_design.md).

## 4. Порядок реализации

1. Спроектировать application-порты и сервисы; затем исправить импорты после ручного переноса и проверить три существующих ассистента локально. Подтвердить настоящую индексацию GigaChat/Chroma.
2. Подготовить gold вопросы D1–D3 из плана; зафиксировать две сравниваемые LLM модели.
3. **Hybrid**: BM25 + dense + structured metadata filters + RRF.
4. **HyPE**: генерация проверяемых вопросов, новый индекс, source dedup, сравнение с dense.
5. Оценка **всех** вариантов на одном benchmark; D4/D5 — при доступном времени. Демо — локальный LangGraph Server + LangSmith Studio.

**Отложено:** HyDE, decomposition+RRF, step-back, ColBERT, полноценный GraphRAG, router и дополнительный reranker — только как последующие абляции, не отдельные обязательные агенты.

## 5. Что означает «готово»

В таблице выше `запланировано` не означает, что код существует. Мы не заявляем об успешном запуске моделей, индексировании, `pytest` или Docker, пока они действительно не проверены на Mac. Документ корректируем, если сознательно меняем выбранный набор; теоретические заметки для этого не переписываем.


## 6. Решение о демонстрации (29.11.2026)

Текущий HW3: локальный `uv run langgraph dev` + LangSmith Studio. Собственный frontend, Docker/Compose и облачный deployment исключены. Исторические наработки сохранены в [08_deployment_reference.md](./08_deployment_reference.md). Приоритет — три работающих RAG, две LLM-модели, три проверенных набора оценки и матрица результатов. RAPTOR-lite исключён из текущего scope; сохраняем номера A1, A2, A3, A4, A6. Studio как замена отдельному приложению требует согласования с преподавателем.


## 7. Финальное решение: три RAG и универсальный агент (29.11.2026)

A3, A4 и A6 используют общую фабрику create_agent с одним поисковым инструментом на экземпляр и единым grounding prompt. A4 и A6 имеют одинаковый интерфейс query, keywords, supervisor, year_from, year_to, top_k. HyPE заменяет только dense-ветку: поиск по embeddings синтетических вопросов (отдельная коллекция vkr_questions), дедупликация по source_vkr_id с лучшим рангом, затем RRF с BM25 исходных аннотаций; фильтры действуют до ранжирования. Генерируем вопросы отдельно offline, сохраняем questions.jsonl. Только оригинальные аннотации являются evidence. RAPTOR (кластеризация и summaries) остаётся теоретической альтернативой, не реализуется. Общая фабрика и HyPE пока план, не работающий код. Приоритет — три датасета, две реальные LLM модели для baseline и результаты всех ассистентов.


## 8. Реализация универсальных агентов (29.11.2026)

Все пять графов зарегистрированы в langgraph.json. Реализованы agents/factory.py, tools.py, prompt.py и application/retrieval/bootstrap.py. A3/A4/A6 — standard create_agent с одной поисковой tool, единым RAG_PROMPT; A4/A6 имеют идентичную схему tool. Middleware принудительно выбирает именованную tool, после результата отключает tools, ограничивает число вызовов за run. Web использует ту же фабрику с обязательным Tavily и отдельным prompt; A1 без tools. Evidence доступен в ToolMessage, а не в прежнем поле state evidence. Индексация и retrieval подтверждены пользователем, новые тесты агентов и реальный GigaChat tool calling ещё не проверены. HyPE пока частично покрывает корпус (12 ВКР). Вторая LLM-baseline и evaluation остаются задачами.

## 9. Дополнение к составу ассистентов (29.11.2026)

Добавлен A4 `a4_semantic_hype_rag.py` (`semantic_hype_rag` в Studio): чистый Dense HyPE через `QuestionRetriever` и `create_dense_tool`, только `query`, без BM25, RRF и metadata filters, как A3. A5 (`a5_hybrid_rag.py`, `hybrid_semantic_rag`) и A6 (`a6_hype_rag.py`, `hybrid_hype_rag`) — гибридные агенты; их логика не изменена. A3 остаётся Dense Abstracts. Оба HyPE-агента используют один экземпляр `QuestionRetriever`. Итого: 2 baseline + 4 RAG = 6 графов. Актуальный порядок A1–A6: LLM, Web, Dense Abstracts, Dense HyPE, Hybrid Abstracts, Hybrid HyPE. Это решение заменяет прежний shortlist и нумерацию в исторических разделах выше. Полный индекс: 996 вопросов, 332 ВКР; smoke tests Dense HyPE и Hybrid HyPE выполнены пользователем. На запросе о мошеннических транзакциях Dense HyPE нашёл кредитный антифрод на первом месте, Hybrid HyPE — вне Top-5; обобщение требует benchmark. Новый граф и обновлённые unit-тесты ещё требуют запуска на Mac.
