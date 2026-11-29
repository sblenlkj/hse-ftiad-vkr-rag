# Docker / Agent Chat UI — сохранённые наработки для следующего проекта

**29.11.2026.** Снимок локальной инфраструктуры HW3 перед удалением из активного проекта. Это **dev/demo prototype, не проверенное production-решение**. Сборка и запуск контейнеров не подтверждены. Для HW3 выбран локальный LangGraph Server + LangSmith Studio, без собственного frontend и облака.

## Архитектура и идея

- Backend: Python 3.12 + uv, LangGraph API, графы из composition root, отдельная конфигурация для контейнера. Внутри контейнера порт 8001, на хосте localhost:8123.
- Frontend: официальный [Agent Chat UI](https://github.com/langchain-ai/agent-chat-ui), Next.js, Node 22, pnpm, закреплённый коммит; браузер обращается к API по localhost:8123. UI на localhost:3000.
- Compose соединяет два сервиса, передаёт backend secrets через .env, монтирует data, ждёт healthcheck /info перед запуском UI. Не передавать LLM credentials в NEXT_PUBLIC_*.
- Индексация отдельно от inference; persist **всего** каталога Chroma, не только SQLite.
- LangSmith Studio — инструмент разработки и трассировки графов; Agent Chat UI — пользовательский интерфейс, независимый от Studio.
- Архитектурный ориентир: [oil-gas-analyst](https://github.com/sblenlkj/oil-gas-analyst). CLI: [LangGraph](https://github.com/langchain-ai/langgraph/tree/main/libs/cli).

## Как повторить локальный прототип

Скопировать/адаптировать файлы ниже, заменить package и graph IDs, заполнить .env локально, проверить зависимости и lockfile, построить индекс. Затем `docker compose up --build`. API: http://localhost:8123; UI: http://localhost:3000. Проверить /info, реальные ответы и persistence после перезапуска. Команды приведены как инструкция, не как подтверждённый результат.

## Что нужно изменить для production

1. Заменить `langgraph dev` на поддерживаемый production Agent Server/runtime (проверить актуальные условия лицензии, зависимости и документацию для выбранного варианта).
2. Зафиксировать совместимые версии uv/Python/Node и lockfiles; старый образ uv:0.8.15 может не соответствовать текущему build backend. Сборка с `uv sync --locked --no-dev` после проверки lockfile, а не непредсказуемое разрешение зависимостей.
3. Использовать реальный HTTPS API URL, настроить authentication/authorization, CORS, rate limits, лимиты LLM и secrets management; не публиковать открытый dev API. NEXT_PUBLIC_* попадает в браузерный bundle.
4. Настроить долговременное хранение индексов/состояния, резервные копии, миграции, разграничение concurrent writes. Индексацию выполнять отдельной задачей, не при каждом старте API.
5. Health/readiness, логирование, трассировка, мониторинг, ресурсные лимиты, non-root containers и проверка зависимостей. Для публичной платформы адаптировать порты/процессы и volumes; Compose сам по себе не является облачным deployment. Heroku, если выбран, требует web process с динамическим PORT и отдельного решения persistence; см. [Heroku Container Runtime](https://devcenter.heroku.com/articles/container-registry-and-runtime).

## Исходные файлы прототипа (полные копии)

Ниже сохранены фактические файлы до удаления. Имена graph IDs и пути относятся к HW3; для нового проекта заменить. Исторические настройки не гарантируют совместимости с будущими версиями.

### `Dockerfile`

```dockerfile
# Local LangGraph API development image (not a public production server).
FROM ghcr.io/astral-sh/uv:0.8.15 AS uv
FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 UV_LINK_MODE=copy
COPY --from=uv /uv /uvx /bin/
WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
COPY langgraph.compose.json ./
RUN uv sync --no-dev
ENV PATH="/app/.venv/bin:$PATH"
EXPOSE 8001
CMD ["langgraph", "dev", "--config", "langgraph.compose.json", "--host", "0.0.0.0", "--port", "8001", "--no-browser", "--no-reload", "--allow-blocking"]
```

### `docker-compose.yml`

```yaml
# Local development only: LangGraph's dev server is not a production deployment.
services:
  langgraph:
    build: .
    restart: unless-stopped
    env_file: .env
    command:
      - langgraph
      - dev
      - --config
      - langgraph.compose.json
      - --host
      - 0.0.0.0
      - --port
      - "8001"
      - --no-browser
      - --no-reload
      - --allow-blocking
    volumes:
      - ./data:/app/data
    ports:
      - "127.0.0.1:8123:8001"
    healthcheck:
      test: ["CMD", "python", "-c", "import urllib.request; urllib.request.urlopen('http://localhost:8001/info',timeout=5)"]
      interval: 10s
      timeout: 7s
      retries: 15
      start_period: 20s

  agent-chat-ui:
    build:
      context: ./frontend
      args:
        NEXT_PUBLIC_API_URL: http://localhost:8123
        NEXT_PUBLIC_ASSISTANT_ID: agent_simple_rag
    depends_on:
      langgraph:
        condition: service_healthy
    ports:
      - "127.0.0.1:3000:3000"
```

### `frontend/Dockerfile`

```dockerfile
# Local demo UI: pin the official MIT-licensed LangChain Agent Chat UI.
# This mirrors the frontend used by sblenlkj/oil-gas-analyst.
FROM node:22-alpine AS build
RUN apk add --no-cache git
RUN corepack enable
WORKDIR /app
RUN git clone https://github.com/langchain-ai/agent-chat-ui.git . \
    && git checkout 45b8592ac92290ecb86fd7512c3bedbefc2c73c5
RUN pnpm install --frozen-lockfile
ARG NEXT_PUBLIC_API_URL=http://localhost:8123
ARG NEXT_PUBLIC_ASSISTANT_ID=agent_simple_rag
ARG NEXT_PUBLIC_AUTH_SCHEME=
ENV NEXT_PUBLIC_API_URL=$NEXT_PUBLIC_API_URL \
    NEXT_PUBLIC_ASSISTANT_ID=$NEXT_PUBLIC_ASSISTANT_ID \
    NEXT_PUBLIC_AUTH_SCHEME=$NEXT_PUBLIC_AUTH_SCHEME
RUN pnpm build
FROM node:22-alpine
WORKDIR /app
ENV NODE_ENV=production
COPY --from=build /app/LICENSE ./LICENSE
COPY --from=build /app/package.json ./package.json
COPY --from=build /app/node_modules ./node_modules
COPY --from=build /app/.next ./.next
EXPOSE 3000
CMD ["node", "node_modules/next/dist/bin/next", "start"]
```

### `frontend/.dockerignore`

```text
node_modules
.next
.env
```

### `.dockerignore`

```text
.git
.venv
.pytest_cache
__pycache__
data
tests
.env
.pending_delete
frontend
*.pyc
```

### `langgraph.compose.json`

```json
{
  "dependencies": ["."],
  "graphs": {
    "agent_simple_rag": "./src/vkr_searcher/entrypoints/langgraph_agent.py:agent_simple_rag",
    "agent_simple": "./src/vkr_searcher/entrypoints/langgraph_agent.py:agent_simple",
    "agent_web": "./src/vkr_searcher/entrypoints/langgraph_agent.py:agent_web"
  }
}
```
