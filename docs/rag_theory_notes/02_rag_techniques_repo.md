# NirDiamant / RAG_Techniques — дополнение к Lance Martin

**Репозиторий:** https://github.com/NirDiamant/RAG_Techniques  
**Основа:** текущий README репозитория (проверен 24.11.2026) и существующая заметка проекта. Репозиторий описывает **42+ runnable notebooks**, хотя нумерация в основной таблице README сейчас не совпадает с общим заявленным количеством; здесь не пытаемся перечислить абсолютно всё.  
**Назначение документа:** **не повторять** [полный конспект Lance Martin](./01_lance_martin_video.md). Сначала кратко перечислить пересечения, затем подробно разобрать **дополнительные практические техники** и идеи для нашего RAG по 332 ВКР. Принятые решения и дорожная карта остаются в [00_project_plan.md](../project_notes/00_project_plan.md).

Это **каталог независимых рецептов / ноутбуков**, а не единая архитектура, которую нужно целиком воспроизводить. Приведённые ниже механизмы опираются на описания в README; **запуск каждого ноутбука и оценку его результатов на нашем корпусе мы пока не проводили**.

---

## 1. Коротко: что уже обсуждали у Lance Martin

| В RAG_Techniques | У Lance Martin / отличие акцента |
|---|---|
| [Basic RAG](https://github.com/NirDiamant/RAG_Techniques/blob/main/all_rag_techniques/simple_rag.ipynb) | Уже разобраны ingestion, embeddings, vector index, retrieval, generation |
| [Query Transformations](https://github.com/NirDiamant/RAG_Techniques/blob/main/all_rag_techniques/query_transformations.ipynb) | Multi-query/rewrite, **step-back**, **decomposition** — те же классы изменений запроса |
| [HyDE](https://github.com/NirDiamant/RAG_Techniques/blob/main/all_rag_techniques/HyDe_Hypothetical_Document_Embedding.ipynb) | Гипотетический текст для построения retrieval embedding; **не evidence** |
| [Fusion Retrieval](https://github.com/NirDiamant/RAG_Techniques/blob/main/all_rag_techniques/fusion_retrieval.ipynb) | RRF уже описан. **Здесь другой акцент:** fusion **keyword/sparse + dense**, а у Lance — прежде всего слияние результатов нескольких rewritten queries |
| [Hierarchical Indices](https://github.com/NirDiamant/RAG_Techniques/blob/main/all_rag_techniques/hierarchical_indices.ipynb), [RAPTOR](https://github.com/NirDiamant/RAG_Techniques/blob/main/all_rag_techniques/raptor.ipynb) | Иерархическое индексирование и сводки кластеров; у нас запланирован один уровень **RAPTOR-lite** |
| [Self-RAG](https://github.com/NirDiamant/RAG_Techniques/blob/main/all_rag_techniques/self_rag.ipynb), [CRAG](https://github.com/NirDiamant/RAG_Techniques/blob/main/all_rag_techniques/crag.ipynb), [Adaptive Retrieval](https://github.com/NirDiamant/RAG_Techniques/blob/main/all_rag_techniques/adaptive_retrieval.ipynb) | Проверки релевантности/обоснованности, маршрутизация и ограниченные повторные попытки |
| [Reliable RAG](https://github.com/NirDiamant/RAG_Techniques/blob/main/all_rag_techniques/reliable_rag.ipynb) | Перекликается с relevance + grounding checks; акцент repo — проверка источников и выделение подтверждающих фрагментов |
| [Context Window Enhancement](https://github.com/NirDiamant/RAG_Techniques/blob/main/all_rag_techniques/context_enrichment_window_around_chunk.ipynb) | Близко к обсуждению chunking / возвращения исходного контекста вокруг найденного места |

**Вывод:** эти техники не переписываем вторым конспектом. На этапе реализации можно обращаться к отдельному ноутбуку как к альтернативному коду/демо, а **объяснение механизма** читать в `01_lance_martin_video.md`. Сравнительный план R0–R7 — в `00_project_plan.md`.

---

## 2. Что новое или заметно более подробно раскрыто в RAG_Techniques

### 2.1 HyPE — Hypothetical Prompt Embeddings (высокий интерес)

**Ноутбук:** [HyPE_Hypothetical_Prompt_Embeddings.ipynb](https://github.com/NirDiamant/RAG_Techniques/blob/main/all_rag_techniques/HyPE_Hypothetical_Prompt_Embeddings.ipynb).

Это **не HyDE**, хотя названия легко перепутать.

- **HyDE (Lance):** при поступлении *вопроса* LLM создаёт гипотетический *ответ/документ*, эмбеддит его и ищет в **обычном индексе документов**. Дополнительный LLM-вызов — **во время запроса**.
- **HyPE (repo):** заранее, на этапе индексации, LLM генерирует *возможные пользовательские вопросы* к каждому документу. Эмбеддинги этих вопросов составляют индекс; пользовательский вопрос ищет **похожий вопрос**, затем по `vkr.id` возвращается реальная ВКР. Генерация — **офлайн**, во время запросов не требуется.

```text
Index-time:
  VKR title + abstract ──LLM──> 3–5 likely questions
                                  └─> embed -> vectors, each with vkr.id

Query-time:
  user question -> embed -> search hypothetical questions
                           -> distinct vkr.id -> original abstracts
                           -> grounded answer
```

**Пример на нашей коллекции.** Для ВКР о сравнении OCR-движков с восстановлением форматирования можно заранее сгенерировать вопросы вроде «Как выбирать результат OCR без эталонной разметки?» и «Как восстановить оформление DOCX из фотографии?». Запрос пользователя сравниваем с ними, но **не используем сгенерированный текст как факт**.

**Почему интересно:** корпус маленький, offline augmentation можно сделать один раз; это особенно полезный контрольный эксперимент **против HyDE**: online hypothetical *answer* vs offline hypothetical *questions*. Пользователь ранее предполагал генерацию вопросов к документу в разговоре о ColBERT — **вот это как раз HyPE/document augmentation, а не ColBERT**.

**Риски:** сгенерированные вопросы могут не соответствовать тексту; несколько похожих вопросов к одной ВКР искусственно усиливают её в ранжировании; важны dedup по исходному `vkr.id` и одинаковый конечный top-k. В README приводятся преимущества на конкретных экспериментах; **их нельзя переносить на русскоязычные ВКР без проверки**.

**Статус:** предложить как **дополнительную абляцию к HyDE**, не заменяя заранее выбранный R2.

### 2.2 Reranking (высокий интерес)

**Ноутбук:** [reranking.ipynb](https://github.com/NirDiamant/RAG_Techniques/blob/main/all_rag_techniques/reranking.ipynb).

В отличие от retrieval, который быстро отбирает кандидатов, **reranker** повторно оценивает релевантность пары `(query, candidate_document)` и меняет порядок.

```text
Dense / BM25 / hybrid -> top-20 or top-30 candidates
                          -> reranker(query, title+abstract)
                          -> reorder candidates
                          -> top-5 to answer generator
```

**Различие между моделями:** обычный dense retriever использует предварительно рассчитанные независимые embeddings запроса и документа (bi-encoder). Часто reranker — cross-encoder, который обрабатывает текст вопроса и кандидата совместно, потенциально лучше замечая точные условия. Но это **конкретный вариант**, а не обязательная реализация каждого reranker.

**Пример:** «Найди исследования **LLM-агентов** для анализа модельных метрик». Dense может поднять и исследования **multi-agent RL** из-за общего слова «агент». Reranker с совместным чтением вопроса и аннотации должен лучше отличать постановки — это **гипотеза**.

**Что мерить:** не только Recall@20 на стадии retrieval, но **MRR@5/nDCG@5 после rerank**, долю правильных результатов в top-5 и дополнительную latency. Если нужной ВКР нет среди top-20, reranker её **не создаст**.

**Статус:** сильный кандидат на одну дополнительную версию RAG для задания, если R0 и R1 уже работают; достаточно небольшого пилота.

### 2.3 Multi-faceted filtering (высокий интерес, близко к query construction)

**Ноутбук:** [multi_faceted_filtering.ipynb](https://github.com/NirDiamant/RAG_Techniques/blob/main/all_rag_techniques/multi_faceted_filtering.ipynb).

README выделяет четыре грани отбора:

1. **Metadata:** год, автор, тип, источник. Наши поля `year`, `supervisor`, `grade`.
2. **Similarity threshold:** отбросить явно слабые результаты.
3. **Content requirements:** обязательные слова или содержательные условия.
4. **Diversity:** уменьшить дубли и близкие варианты одной темы.

Это практическое **дополнение к Lance**, где подробно обсуждались LLM query construction и структурные фильтры, но не так явно — пороги, фильтрация содержания и разнообразие.

**Пример:** «Найди ВКР по графовым методам в 2024–2026 годах, но покажи разные прикладные задачи»:
`year` — hard filter; «графовые методы» — semantic query; diversity — не возвращать пять почти идентичных аннотаций, если есть и платёжные сети, и рекомендации, и обнаружение аномалий.

**Риски:**
- Threshold косинусной близости нельзя переносить между embedding-моделями без калибровки.
- «Diversity» может ухудшить Recall@k для запроса **на все работы**.
- Постфильтрация top-k может выбросить всё нужное: где возможно, hard filters лучше учитывать **до** или **внутри** поиска.

**Наше применение:** расширение будущего `search_vkr(query, filters, top_k)`, но измерять эффект каждой грани **по отдельности**.

### 2.4 Proposition chunking — индексация отдельных утверждений (средний интерес)

**Ноутбук:** [proposition_chunking.ipynb](https://github.com/NirDiamant/RAG_Techniques/blob/main/all_rag_techniques/proposition_chunking.ipynb).

Идея: один абзац содержит несколько фактов, а его embedding отражает **смесь** тем. LLM преобразует фрагмент в несколько **самодостаточных, атомарных утверждений** (*propositions*). В описании README есть и этап оценки качества: точность относительно источника, ясность, полнота, краткость.

Пример исходной аннотации (условно):
> «Работа анализирует аномалии модельных метрик и сравнивает одиночный LLM с агентными архитектурами».

Потенциальные propositions:
- «Исследуемая задача — выявление аномалий в метриках моделей машинного обучения».
- «В исследовании сравниваются одиночный LLM и агентные конфигурации».

Такие единицы могут точнее индексироваться для **fact-focused** запросов. Но propositions — **сгенерированные производные**, их нужно сверять с аннотацией. В нашем RAG они должны сохранять `vkr.id` и возвращать **оригинал для проверки**.

**Приоритет:** ниже HyPE и reranking. У нас короткие аннотации, выигрыш от дробления не очевиден. Если будем экспериментировать, сравнивать `one VKR = one vector` против `several propositions per VKR` при одинаковом top-k **уникальных работ**. Это **не означает**, что мы вернули в план multi-representation summaries: сейчас это лишь возможная научная абляция.

### 2.5 Document Augmentation through Question Generation (средний интерес)

**Ноутбук:** [document_augmentation.ipynb](https://github.com/NirDiamant/RAG_Techniques/blob/main/all_rag_techniques/document_augmentation.ipynb).

По каждому документу LLM создаёт набор возможных вопросов и дополняет ими его поисковое представление. Это **близко к HyPE**, но в README оба подхода представлены отдельно:

- **HyPE:** индексировать сами синтетические вопросы для **question-to-question** matching.
- **Document Augmentation:** добавить связанные вопросы к индексируемому тексту/представлению документа, чтобы облегчить его обнаружение.

**Что проверить:** действительно ли разные вопросы помогают находить работу, если пользователь не употребляет термин из заголовка. **Что контролировать:** LLM не должна придумывать такие вопросы, ответы на которые не содержатся в аннотации, а увеличение длины индексного текста само по себе меняет embedding.

**Приоритет:** выбрать **один** из HyPE/document augmentation сначала, иначе получим два очень похожих эксперимента.

### 2.6 Context enrichment, extraction, compression — разные операции (низкий/условный интерес)

В репозитории это **не одна техника**, а несколько разных:

| Метод | Механизм | Для наших аннотаций |
|---|---|---|
| [Contextual Chunk Headers](https://github.com/NirDiamant/RAG_Techniques/blob/main/all_rag_techniques/contextual_chunk_headers.ipynb) | добавить к chunk заголовок/родительский контекст | пока одна работа = один документ, достаточно уже имеющегося `title` |
| [Relevant Segment Extraction](https://github.com/NirDiamant/RAG_Techniques/blob/main/all_rag_techniques/relevant_segment_extraction.ipynb) | из нескольких соседних найденных chunks собрать содержательный релевантный сегмент | полезно после появления PDF с длинными главами |
| [Semantic Chunking](https://github.com/NirDiamant/RAG_Techniques/blob/main/all_rag_techniques/semantic_chunking.ipynb) | делить по смысловым границам, не только по фиксированной длине | для коротких аннотаций не первоочередно |
| [Contextual Compression](https://github.com/NirDiamant/RAG_Techniques/blob/main/all_rag_techniques/contextual_compression.ipynb) | сжать найденные фрагменты под конкретный вопрос перед передачей в LLM | может удалить детали, когда исходная аннотация и так короткая |
| [Optimizing Chunk Sizes](https://github.com/NirDiamant/RAG_Techniques/blob/main/all_rag_techniques/choose_chunk_size.ipynb) | подобрать размер фрагмента экспериментально | применить, только если baseline на целых аннотациях показал проблему |

**Ключевое отличие:** extraction выбирает/собирает **содержимое источника**, compression его **сокращает**, headers **добавляют контекст при индексировании**. Нельзя рассматривать их как взаимозаменяемые способы увеличить качество.

### 2.7 Dartboard Retrieval — баланс релевантности и разнообразия (интересно для обзорных запросов)

**Ноутбук:** [dartboard.ipynb](https://github.com/NirDiamant/RAG_Techniques/blob/main/all_rag_techniques/dartboard.ipynb).

В README Dartboard Retrieval описан как оптимизация **relevant information gain**: учитывать **и релевантность результата, и разнообразие набора**. Это не просто RRF с другим названием: задача — выбирать не только наиболее близкие документы, но и набор, который покрывает разные аспекты запроса.

**Пример:** «Какие основные применения графовых нейросетей исследовались в нашей программе?» Простая выдача top-10 может оказаться перегружена одной темой (например, рекомендации). Diversified retrieval способен включить и другие применения, если они действительно есть в корпусе.

**Эксперимент:** обычный dense top-k vs diversifying retrieval, метрика **aspect coverage** по вручную размеченным направлениям и Recall@k. Риск — при **точечном** вопросе разнообразие не нужно и может снизить ранговое качество.

**Статус:** хороший дополнительный опыт для D5 (corpus-wide / topic coverage), но **не приоритетнее RAPTOR-lite**.

### 2.8 Evaluation: готовые идеи для нашего HW3 (очень высокий интерес)

В репозитории есть отдельная группа **Evaluation**, и она дополняет Lance Martin сильнее, чем ещё один retrieval-метод:

- [DeepEval](https://github.com/NirDiamant/RAG_Techniques/blob/main/evaluation/evaluation_deep_eval.ipynb) — тест-кейсы и критерии correctness / faithfulness / contextual relevancy.
- [GroUSE](https://github.com/NirDiamant/RAG_Techniques/blob/main/evaluation/evaluation_grouse.ipynb) — оценка grounded-генераций и проверка качества **самого LLM-judge** на тестах GroUSE.
- [End-to-End RAG Evaluation](https://github.com/NirDiamant/RAG_Techniques/blob/main/evaluation/end-2-end_rag_evaluation.ipynb) — выбор критериев, custom metrics, LLM-as-judge и RAGAS.
- [Open-RAG-Eval](https://github.com/NirDiamant/RAG_Techniques/blob/main/evaluation/open-rag-eval-example.ipynb) — дополнительный пример оценки RAG.

**Важно:** эти notebooks — способы **оценивать**, а не готовые gold labels для наших ВКР. У нас остаются D1–D5 из `00_project_plan.md`.

Для HW3 предлагаю разделить evaluation на три уровня:

```text
Gold questions + source IDs + expected facts
          │
          ├─ retrieval metrics: Recall@k, MRR@k, nDCG@k
          ├─ deterministic answer checks: years, counts, exact metadata
          └─ LLM-judge: supported claims, completeness, hallucinations
                    └─ manually audit a sample of judge decisions
```

**Полезнейшая идея GroUSE:** тестировать **не только ассистента, но и judge**. Например, предъявлять ему ответы, в которых намеренно подменены год защиты, руководитель, название модели или отсутствующий в источнике вывод, и проверять, замечает ли grader подмену.

**Потенциальные ошибки:** высокий score faithfulness не означает, что retrieval нашёл **все нужные ВКР**; высокая answer relevance не доказывает корректность фактов. Не сводить всё к одному нерасшифрованному «RAGAS score».

### 2.9 Explainable Retrieval и source attribution (высокий интерес для демо)

- [Explainable Retrieval](https://github.com/NirDiamant/RAG_Techniques/blob/main/all_rag_techniques/explainable_retrieval.ipynb) — объяснять, **почему документ поднялся** в поисковой выдаче.
- [Local Graph RAG with Verifiable Attribution](https://github.com/NirDiamant/RAG_Techniques/blob/main/all_rag_techniques/graph_rag_local_attribution.ipynb) — графовый поиск с происхождением утверждений до source/sentence/path, в README использованы NetworkX и локальная модель.

Мы можем взять **идею объяснимой выдачи, не строя knowledge graph**:

```text
Question
  -> retrieved_vkr_ids + ranks + method + matched text
  -> answer with original URLs + quote/evidence span (if present)
```

В Agent Chat UI это может быть раскрываемый блок «Найденные работы», где видны `title`, `year`, `vkr.id`, алгоритм, ranking и конкретный фрагмент аннотации. **Нельзя** выдавать cosine score за вероятность правильного ответа; score объясняет работу поиска, а не истину утверждения.

**Ограничение:** точный sentence-level attribution требует проверенного сопоставления каждого утверждения и исходного текста. Просто попросить LLM «поставь цитаты» — недостаточно.

### 2.10 GraphRAG / LightRAG / MemoRAG — дополнительные направления, не обязательные для HW

**Graph approaches:** [Graph RAG with LangChain](https://github.com/NirDiamant/RAG_Techniques/blob/main/all_rag_techniques/graph_rag.ipynb), [Microsoft GraphRAG](https://github.com/NirDiamant/RAG_Techniques/blob/main/all_rag_techniques/Microsoft_GraphRag.ipynb), [LightRAG](https://github.com/NirDiamant/RAG_Techniques/blob/main/all_rag_techniques/light_rag.ipynb). В отличие от нашего **LangGraph** (граф **вычислительного workflow**), GraphRAG подразумевает **граф знаний из сущностей и отношений**.

Потенциальные связи в ВКР: `student → wrote → VKR`, `supervisor → supervised → VKR`, `VKR → uses_method → method`, `VKR → studies_topic → topic`. Первые две обычно берём из метаданных; последние требуют извлечения и проверки из аннотаций. При корпусе из 332 ВКР эта модель может быть исследовательски интересной, но построение полноценного knowledge graph **не нужно только ради демонстрации RAG**. Graph traversal имеет смысл, если есть вопросы, которые не сводятся к фильтру и top-k.

**MemoRAG:** [memorag.ipynb](https://github.com/NirDiamant/RAG_Techniques/blob/main/all_rag_techniques/memorag.ipynb). В README описан memory-augmented retrieval с key-value извлечением, генерацией surrogate queries и multi-query retrieval, плюс сравнением с baseline. Не путать это с произвольной «долговременной памятью чат-агента»: здесь **память — поисковое представление корпуса**, а не обязательно персональные факты пользователя.

**Agentic RAG with Contextual AI:** [Agentic_RAG.ipynb](https://github.com/NirDiamant/RAG_Techniques/blob/main/all_rag_techniques/Agentic_RAG.ipynb) — managed document parsing/retrieval/reranking для сложной финансовой документации. Интересно как архитектурный пример, но привязка к провайдеру и дополнительные интеграции не оправданы для текущей учебной задачи.

---

## 3. Дополнительные эксперименты для нашего корпуса — краткий shortlist

| Приоритет | Дополнение из repo | На что ответит эксперимент | С чем сравниваем |
|---|---|---|---|
| **P1** | **Reranking** | Сможем ли лучше различить близкие темы при фиксированном candidate pool? | Dense/hybrid top-k |
| **P1** | **HyPE** | Помогает ли индексация синтетических вопросов по ВКР больше, чем online HyDE? | Dense vs HyDE vs HyPE |
| **P1** | **DeepEval / GroUSE идеи** | Насколько надёжен наш judge на очевидных подменах фактов? | Human gold / seeded errors |
| **P2** | Multi-faceted filtering | Дают ли дополнительные фильтры и threshold измеримый выигрыш? | Dense + metadata |
| **P2** | Explainable Retrieval | Можно ли сделать ответы проверяемыми через evidence spans? | Citation accuracy / audit |
| **P2** | Dartboard Retrieval | Улучшается ли разнообразие тематических обзорных ответов? | Dense vs RAPTOR-lite |
| **P3** | Proposition chunking | Повышает ли разбиение на атомарные утверждения factual retrieval? | One abstract / one vector |
| **P3** | GraphRAG / MemoRAG | Нужен ли новый тип индекса для отношений и общих тем? | До решения о реализации собрать failure cases |

**Текущая граница:** это **идеи**. Не добавляем их автоматически как новые RAG-версии в проектный план, пока не видим проблем базовых R0–R5 и не определили готовый benchmark. Уже принятый порядок разработки и дедлайны сохраняются.

---

## 4. Что сознательно пока не берём

**Мультимодальный RAG** ([captioning](https://github.com/NirDiamant/RAG_Techniques/blob/main/all_rag_techniques/multi_model_rag_with_captioning.ipynb)), **Mistral OCR document parsing** ([notebook](https://github.com/NirDiamant/RAG_Techniques/blob/main/all_rag_techniques/document_parsing_with_mistral_ocr.ipynb)) и методы для больших PDF: пока у нас текстовые аннотации и уже извлечённые метаданные. Если позже добавим полные PDF с таблицами, диаграммами, формулами и иллюстрациями, эти техники вновь станут уместны.

**Итог:** этот репозиторий полезнее всего как **практическое дополнение** к Lance Martin: он предлагает **HyPE, reranking, фильтрацию, compression/propositions, диверсификацию** и, особенно, **инструменты оценки и объяснимости**. Подробное объяснение общих RAG-механизмов остаётся только в `01_lance_martin_video.md`; варианты реализации выбираем по результатам тестов из `00_project_plan.md`.
