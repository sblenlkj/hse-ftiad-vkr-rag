# Architecture mastering: composable RAG and tool-based agents

**Дата:** 29.11.2026  
**Контекст:** HSE HW3, `vkr-searcher` — сравнительное исследование retrieval-стратегий на 332 опубликованных аннотациях ВКР.  
**Статус:** архитектура реализована; retrieval проверен пользователем, agent runtime и итоговая оценка ещё не подтверждены. Это материал для будущего личного engineering guide, а не обязательный production-стандарт.

## 1. Основной урок: выделять реальные оси изменения

В проекте требовалось сравнить три RAG-подхода, не создавая три независимых приложения. Из этого следуют две независимые оси композиции:

1. **Retrieval strategy:** чем представлены документы и как ранжируются кандидаты.
2. **Agent orchestration:** как модель вызывает инструмент и формирует grounded answer.

Когда меняется только retrieval, нет необходимости менять граф оркестрации, prompts, модель ответа, хранение оригиналов или структуру результата. Это одновременно уменьшает код и делает эксперимент более контролируемым.

RAPTOR был рассмотрен, но сознательно исключён: три RAG уже покрывают основной критерий задания, а полноценная evaluation важнее ещё одной сложной стратегии. Умение отказаться от ненужного компонента — тоже архитектурное решение.

## 2. Организация пакетов по ответственности и жизненному циклу

Фактическая структура (сокращённая):

```text
src/vkr_searcher/
  core/
    config.py
    logger.py
  application/
    models/
    ports/
    preprocessing/
      parsing/
      indexing/
        service.py
        vkr_service.py
        questions_service.py
    retrieval/
      dense.py
      questions.py
      hybrid.py
      bm25.py
      normalization.py
      rrf.py
      bootstrap.py
  adapters/
    outbound/
      gigachat.py
      chroma.py
      tavily.py
  agents/
    prompt.py
    tools.py
    factory.py
    a1_simple_llm.py
    a2_web.py
    a3_semantic_rag.py
    a4_hybrid_rag.py
    a6_hype_rag.py
  entrypoints/
    parser_run.py
    index_run.py
    questions_index_run.py
    langgraph_agent.py
```

### Offline preprocessing vs online retrieval

`application/preprocessing/` содержит подготовку данных, а не логику агента. Parsing собирает корпус, indexing синхронизирует производные представления. Эти процессы принадлежат application, но имеют отдельный жизненный цикл и отдельные точки запуска.

```text
offline: source -> parsing -> corpus -> indexing -> persistent index
online:  user query -> retrieval -> original evidence -> agent answer
```

Преимущество: запуск агента не приводит к повторному scraping, генерации вопросов или вычислению всех embeddings. Артефакты offline можно проверить, версионировать и построить заново независимо от online-кода.

Не обязательно переносить preprocessing в отдельный микросервис или пакет верхнего уровня. На небольшом корпусе достаточно явных модулей и CLI.

### Dependency direction

```text
entrypoints -> concrete adapters + application bootstrap + agents
agents      -> application services / ports / models
application -> own ports / models / pure algorithms
adapters    -> application port contracts + external SDKs
```

Application не импортирует Chroma, Tavily или GigaChat SDK. При этом использование локальных библиотек вычислений (например, pymorphy3) допустимо: не каждая библиотека требует собственного порта. Absolute imports от корневого пакета делают направление зависимостей заметным.

Важная оговорка: текущая структура не является строгой реализацией всех слоёв Clean Architecture. Отдельного domain layer и универсального repository framework нет, и для учебного масштаба они не нужны.

## 3. Ports and adapters: контракты вокруг реальной вариативности

Порты описывают то, что требуется use case, а не копируют API конкретного SDK:

- EmbeddingPort — embed_documents, embed_query, model_name.
- VectorStorePort — upsert, delete, list_metadata, search_by_vector.
- WebSearchPort — поиск и типизированные результаты.
- SemanticRetrieverPort — семантический поиск с ограничением по оригинальным source IDs.

ChromaVectorStore получает готовые векторы и записи. Он не решает, как парсить корпус, как генерировать embedding-текст или когда переиндексировать документ. Это политика application.

**Практическое правило:** вводить протокол там, где есть внешняя зависимость или реально взаимозаменяемые реализации. Для RRF как чистой функции не нужен RRFPort. Для JSONL пока достаточно функции load_records; отдельный репозиторий оправдан при реальной необходимости, а не ради симметрии слоёв.

## 4. Offline indexing: generic mechanism + representation-specific policy

`IndexingService` принимает последовательность `IndexRecord(id, text, metadata)`. Он не знает, является запись аннотацией, вопросом или другим поисковым представлением.

```text
VKRIndexingService       -> IndexRecord[] --+
                                            +-> IndexingService -> EmbeddingPort
QuestionsIndexingService -> IndexRecord[] --+                   -> VectorStorePort
```

Representation-specific services определяют ID, текст, metadata и валидацию input. Общий сервис решает, что изменилось, вызывает embeddings пакетами, выполняет upsert и удаляет устаревшие записи.

Инварианты:
- стабильный source ID отделён от ID производного представления;
- fingerprint текста позволяет не вычислять embeddings повторно без необходимости;
- модель embeddings фиксируется в metadata; несовместимый индекс не используется молча;
- пустой или неполный snapshot не должен случайно удалить существующие данные;
- исходный текст evidence сохраняется отдельно от сокращённого текста для embeddings.

Практический случай: GigaChat вернул ошибку превышения токенного лимита. Уменьшение длины текста до 1500 символов позволило построить индекс. Лимит вынесен в Settings и передаётся явно. Символьное ограничение — эвристика, не строгая токенная гарантия.

Ограничения текущего решения: metadata-only update приводит к повторному embedding; синхронизация не является атомарной транзакцией на весь corpus; изменение модели требует отдельного rebuild; нельзя считать один SQLite-файл полноценной копией persistent Chroma.

## 5. Retrieval как композиция: Strategy Pattern без наследования

Фактическая точка расширения — `application/ports/retriever.py`:

```python
class SemanticRetrieverPort(Protocol):
    def search(
        self, query: str, *,
        top_k: int = 5,
        ids: set[str] | None = None,
    ) -> list[VKRHit]: ...
```

Критически важна семантика контракта: ids относятся к **оригинальным ВКР**, а не внутренним ID векторного индекса. Возвращаемые VKRHit также относятся к оригиналам.

```text
                          HybridRetriever
                        filters + BM25 + RRF
                                  |
                         SemanticRetrieverPort
                         /                    \
                 DenseRetriever         QuestionRetriever
                 abstract vectors       question vectors
                         \                    /
                            original VKRHit[]
```

HybridRetriever получает семантическую стратегию через constructor injection. DenseRetriever ищет по аннотациям, QuestionRetriever — по синтетическим вопросам, но оба возвращают один тип результата.

Это важнее простого совпадения сигнатур: обе реализации сохраняют смысл source IDs, фильтрации, top_k и evidence. Если контракт возвращал бы сырые hits Chroma, детали вопросного индекса проникли бы в HybridRetriever и RRF.

### Ранжирование

1. Hard filters по metadata формируют допустимый набор source IDs **до** отбора кандидатов.
2. Dense и BM25 ранжируют допустимые документы независимо.
3. RRF объединяет позиции, а не несопоставимые численные scores.
4. Финальный top-k ограничивает объём оригинального evidence.

В вопросном индексе несколько synthetic questions принадлежат одному источнику. Поэтому QuestionRetriever сначала ограничивает допустимые question IDs, затем агрегирует max similarity по source ID и дедуплицирует перед RRF.

Нельзя сначала взять top-k вопросов и только потом ожидать k разных ВКР. При трёх вопросах на документ используется увеличенная глубина поиска, до 3*k при достаточном числе кандидатов. Общая реализация использует максимальное число вопросов на источник.

### Retrieval vs evidence

Синтетический вопрос, cluster summary или иное производное представление — механизм поиска, а не доказательство факта. Agent получает исходные title, abstract, URL и metadata. Этот принцип переносится на multi-vector retrieval, parent document retrieval и иные методы.

### Малый корпус и простые алгоритмы

BM25 хранится в памяти поверх полных аннотаций; русские слова лемматизируются PyMorphy3, английские термины приводятся к нижнему регистру. Navec и отдельная поисковая БД не понадобились. RRF — чистая функция.

Небольшой корпус позволяет выбрать простоту. При росте коллекции нужно измерить latency, стоимость загрузки metadata, память и согласованность snapshots прежде, чем переходить к внешнему lexical index.

Текущий bootstrap создаёт два экземпляра HybridRetriever, каждый из которых строит свой BM25 snapshot. Это не проблема для 332 ВКР, но при большом корпусе имеет смысл разделить общую immutable BM25 структуру или явно определить lifecycle кэша. Не оптимизировать заранее.

## 6. Bootstrap и composition root: два уровня сборки

Паттерн из `application/retrieval/bootstrap.py` (сокращённый пример):

```python
def create_retrievers(embedder, abstracts_store, questions_store):
    semantic = DenseRetriever(embedder, abstracts_store)
    hybrid = HybridRetriever(semantic, abstracts_store)
    hype = HybridRetriever(
        QuestionRetriever(embedder, questions_store, abstracts_store),
        abstracts_store,
    )
    return Retrievers(semantic=semantic, hybrid=hybrid, hype=hype)
```

Feature-specific bootstrap собирает **application-компоненты** из переданных зависимостей. Он не читает .env и не создаёт SDK-клиентов. Это не service locator и не DI container.

Внешний composition root (`entrypoints/langgraph_agent.py`) читает Settings, создаёт конкретные адаптеры, вызывает bootstrap и передаёт готовые сервисы фабрикам агентов.

```text
Settings -> provider clients -> retrieval bootstrap -> tools -> agents
```

Преимущество: агент ничего не знает о том, какие collections и embedding models существуют. Application bootstrap можно тестировать с fake stores. В новом проекте тот же способ композиции может работать с другим хранилищем.

Компромисс: при двух-трёх простых зависимостях иногда достаточно одного composition root. Feature bootstrap оправдан, когда сборка самостоятельной подсистемы действительно становится заметной. Не добавлять bootstrap-файл в каждый пакет автоматически.

## 7. Standard agent + thin tools + shared factory

До рефакторинга A3 использовал явный StateGraph с retrieve/answer nodes. После — обычный LangChain create_agent с одной tool. A4 и A6 получают одну и ту же tool schema, но разные retrievers.

```text
a3_semantic_rag.py -> create_dense_tool(retriever)
a4_hybrid_rag.py   -> create_hybrid_tool(retriever)
a6_hype_rag.py     -> create_hybrid_tool(retriever)
                                  |
                          build_search_agent(...)
                                  |
                          LangChain create_agent
```

Предпочтительный базовый шаблон (упрощённое предложение, **не точная копия текущего кода**):

```python
def build_search_agent(*, llm, search_tool, system_prompt):
    return create_agent(
        model=llm,
        tools=[search_tool],
        system_prompt=system_prompt,
    )
```

Агентские модули выражают конкретную конфигурацию: какую tool получает агент. `agents/tools.py` переводит аргументы LLM в вызов application service и сериализует VKRHit в JSON. В tool нет дублирующегося BM25, SDK-вызовов Chroma или промпта финального ответа.

Tool calling уже служит механизмом structured query extraction. В этом случае отдельный parse_query node и отдельный structured-output запрос дублировали бы часть стандартного поведения. Но если нужен строго детерминированный pipeline, сложная валидация или branching, явный StateGraph остаётся подходящей альтернативой.

### Общий prompt

`agents/prompt.py` отделяет:
- BASE_PROMPT — общая задача и правила достоверности;
- SIMPLE_PROMPT — отсутствие источников;
- SEARCH_PROMPT — поиск, релевантность, ссылки, недостаточность данных;
- RAG_PROMPT — специфика локального evidence;
- WEB_PROMPT — специфика публичных источников.

A3/A4/A6 используют одинаковый RAG prompt. Это уменьшает prompt drift при сравнении retrieval. Общий prompt не должен превращаться в универсальную инструкцию для всех будущих доменов: общие правила выделяются только там, где они действительно совпадают.

## 8. Спорное решение: SingleSearchMiddleware и overengineering

Фактический код сейчас содержит SingleSearchMiddleware: перед первым поиском принудительно выбирается конкретная tool; после ToolMessage инструменты отключаются. Дополнительно установлен ToolCallLimitMiddleware(run_limit=1, exit_behavior="error"). Prompt требует один вызов.

Мотивация: сопоставимый бюджет поиска, отсутствие непредсказуемых повторов, желание гарантировать retrieval перед ответом. В установленном SDK проверено, что GigaChat поддерживает именованный tool choice, но не универсальный 'any'.

**Позиция пользователя после реализации:** жёстко ограничивать один вызов нет необходимости; два или три вызова допустимы. Custom middleware выглядит избыточным. Пока код оставлен как экспериментальный вариант, не как образец будущего production skill.

Разные требования требуют разных решений:

| Сценарий | Предпочтительная политика |
|---|---|
| Обычный исследовательский ассистент | Стандартный create_agent, одна доступная tool, повторный поиск при необходимости |
| Ограниченный бюджет или latency | Понятный configurable limit и корректное завершение, не произвольное аварийное завершение |
| Строгий single-retrieval benchmark | Один retrieval непосредственно в evaluation harness либо явно фиксированный workflow |
| Сложный multi-stage agent | Middleware или StateGraph только при конкретной необходимости в управлении |

Одна tool в tools=[...] не означает один вызов. Prompt сам по себе не гарантирует обязательный поиск. Контроль должен соответствовать задаче, а не усложнять универсальную фабрику по умолчанию.

Дополнительный риск текущего strict middleware: ошибочная tool call или повторный запрос могут завершить run ошибкой; необходимо проверять реальный provider, sync/async execution и multi-turn state. Для будущего рефакторинга можно убрать middleware и согласованно изменить SEARCH_PROMPT, либо оставить простую опциональную политику бюджета. Не менять runtime в рамках этой заметки.

## 9. Testing and evaluation: проверять границы, а не только end-to-end

В проекте использовалась последовательность:
1. Fake ports для unit-тестов индексации, фильтров, RRF и дедупликации.
2. Отдельный smoke test реальных GigaChat embeddings, Chroma и Tavily.
3. Проверка retrieval без генеративного ответа.
4. Agent-level test через fake chat model и ToolMessage.
5. Реальный agent runtime / Studio.
6. Отдельный benchmark для поиска и качества ответа.

Пользователь подтвердил Dense/Hybrid smoke tests и HyPE smoke test на частичной коллекции. Полное покрытие HyPE и финальная оценка качества не подтверждены. Новая фабрика, принудительный tool calling и Studio на момент записи требуют проверки.

Пример важного debugging lesson: тест конфигурации Tavily ожидал отсутствие ключа, но вложенный BaseSettings читал локальный .env. Изоляция через временную рабочую директорию позволила не менять production-код ради теста.

Для retrieval benchmark фиксировать корпус, evidence budget, параметры ранжирования и генеративную модель. При разных агентских политиках отдельно измерять число tool calls, latency и качество. Не сравнивать сырые cosine/RRF scores как вероятности и не выдавать smoke test за доказательство улучшения качества.

Вопросы для HyPE создаются offline, не используются как gold evaluation queries. Иначе оценка может измерять совпадение с собственным индексом, а не обобщение.

## 10. Кандидаты в будущие skills

Эти правила пока являются материалом для дальнейшего отбора:

- Разделять offline preparation и online serving по lifecycle, не обязательно по процессам или микросервисам.
- Проектировать контракты вокруг invariant semantics, а не вокруг внешнего SDK.
- Отделять generic indexing mechanism от представления данных.
- Вводить strategy interface только при реально существующей вариативности.
- Сохранять связь производных поисковых представлений с оригинальным evidence.
- Применять hard filters до candidate truncation; fusion не заменяет фильтрацию.
- Собирать application services из портов, внешние адаптеры создавать в composition root.
- Начинать с standard agent и thin tools; использовать сложную orchestration по доказанной необходимости.
- Централизовать общие prompting policies, не смешивая их с tool logic.
- Различать reuse ради уменьшения дублирования и premature generalization.
- Документировать отвергнутые альтернативы, ограничения и неподтверждённые гипотезы.
- Делать benchmark независимым от случайных деталей orchestration.

## 11. Открытые вопросы для будущего изучения

- Когда выносить preprocessing из application в отдельный пакет или worker?
- Когда достаточно constructor injection, а когда feature bootstrap или DI container действительно полезны?
- Как разделять shared immutable retrieval indexes и runtime state между агентами?
- Как обеспечивать consistency offline snapshots при конкурентном обновлении?
- Как балансировать агентскую свободу, стоимость вызовов и воспроизводимость benchmark?
- Какие минимальные policies для ошибок, timeout, retries, tool budgets и observability оправданы в production?
- Как организовать проверку tool schemas у разных LLM providers без создания лишнего универсального abstraction layer?

Эти вопросы не являются задачами текущего HW3.

## 12. Источники в репозитории

- `../06_selected_agents.md` — решения о составе ассистентов.
- `../07_application_design.md` — история проектирования и реализации.
- `../08_deployment_reference.md` — отдельно сохранённый deployment experience.
- `../../src/vkr_searcher/application/preprocessing/indexing/` — индексирование.
- `../../src/vkr_searcher/application/retrieval/` — стратегии и bootstrap.
- `../../src/vkr_searcher/application/ports/` — контракты.
- `../../src/vkr_searcher/agents/` — фабрика, tools, prompts и конфигурации агентов.
- `../../src/vkr_searcher/entrypoints/langgraph_agent.py` — внешняя сборка.
- `../../tests/`, `../../smoke_tests/` — границы валидации.

Основание заметки: текущие файлы и совместные решения в сессии 29.11.2026; не независимый production audit.
