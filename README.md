# Учебный RAG на QASPER

Учебный кейс Retrieval-Augmented Generation на датасете QASPER для подготовки к собеседованию. Цель — пройти полный путь: ingest, cleaning, chunking, embeddings, загрузка в базу, retrieval, rerank, ответ LLM с цитатами и eval.

Сейчас готов этап подготовки корпуса на сплите `dev`: ingest, cleaning и token chunking.

## Данные

Сырые сплиты QASPER v0.3 лежат в `data/raw/`:

- `qasper-train-v0.3.json`
- `qasper-dev-v0.3.json`
- `qasper-test-v0.3.json`

В каждом файле ключ — идентификатор статьи, значение — `title`, `abstract`, `full_text`, `qas` и `figures_and_tables`. Вопросы в `qas` снабжены gold-ответами аннотаторов и evidence: абзацы, таблицы или рисунки, на которые опирается ответ. У ответа также есть поля `unanswerable`, `extractive_spans`, `yes_no`, `free_form_answer` и `highlighted_evidence`.

Рядом с данными лежат описания датасета (`train/README.md`, `test/README-test.md`) и официальный evaluator `test/qasper_evaluator.py` (Answer F1 и Evidence F1). К пайплайну проекта он пока не подключён.

## Пайплайн

Задуманные этапы:

1. **Ingest** — чтение JSON-сплита и сбор документов и вопросов. Документ — abstract или непустой абзац `full_text`.
2. **Cleaning** — очистка текста перед чанкингом: `strip` у аннотации, абзаца и имени секции, схлопывание пробелов и внутренних переводов строк, замена маркеров `BIBREF` / `TABREF` / `FIGREF` на `[citation]` / `[table]` / `[figure]`, отбрасывание документов короче 20 токенов `BAAI/bge-base-en-v1.5`. Подписи рисунков и таблиц сохраняются, если текст подписи встречается в evidence вопросов той же статьи. Подпись короче 20 токенов не отбрасывается.
3. **Chunking** — paragraph-стратегия оставляет документ одним чанком; fixed-стратегия режет токенами `BAAI/bge-base-en-v1.5`, по умолчанию 256 токенов с overlap 32. Чанки короче 20 токенов отбрасываются, кроме подписей.
4. **Embeddings** — векторы чанков моделью `BAAI/bge-base-en-v1.5`. Ещё не сделано.
5. **Загрузка в базу** — запись векторов и метаданных в pgvector, поднятый в Docker. Ещё не сделано.
6. **Retrieval** — поиск релевантных чанков по вопросу. Ещё не сделано.
7. **Rerank** — переранжирование кандидатов моделью `BAAI/bge-reranker-base`. Ещё не сделано.
8. **Ответ LLM** — генерация ответа по найденному контексту с цитатами. Ещё не сделано.

## Результат очистки на dev

Числа сняты с файлов `data/processed/dev_documents.json`, `data/processed/dev_documents_cleaned.json`, `data/processed/dev_questions.json`, `data/chunks/dev_paragraph_0_0.json` и `data/chunks/dev_fixed_tokens_256_32.json`. Токены посчитаны токенизатором `BAAI/bge-base-en-v1.5` без special tokens. Сводка лежит в `artifacts/cleaning_dev.json`.

| Что измерено | До очистки | После очистки |
|---|---:|---:|
| Документы | 13547 | 12617 |
| Символы | 6583747 | 6587191 |
| BGE-токены | 1455780 | 1436541 |

После ingest было 13547 документов. Очистка отбросила 1103 документа: все они после `clean_text` оказались короче 20 токенов. Других причин отбрасывания ingest-документов на этом прогоне нет. Из исходных документов осталось 12444. К ним добавлены 173 подписи, которые встречаются в evidence; 1756 подписей пропущены. Итого после очистки 12617 документов. Вопросов: 1005.

Подготовка уменьшила объём контекста по токенам модели: 1455780 → 1436541. Сумма символов при этом чуть выросла, потому что замена маркеров `BIBREF` / `TABREF` / `FIGREF` удлиняет строку и в корпус добавлены подписи. Эту разницу фиксирует `artifacts/cleaning_dev.json`.

Чанки на очищенных документах:

- paragraph: 12617 чанков в `data/chunks/dev_paragraph_0_0.json`
- fixed, 256 токенов, overlap 32: 13232 чанка в `data/chunks/dev_fixed_tokens_256_32.json`

## Оценка

Запланированные метрики, ещё не посчитанные:

- Recall@K
- Precision@K
- MRR
- answer correctness
- faithfulness / groundedness
- citation accuracy

Официальный QASPER evaluator лежит в проекте и пока не подключён. Таблиц retrieval- и generation-метрик и сохранённых предсказаний нет. `experiments/` пустая. В `artifacts/` сейчас только сводка очистки `cleaning_dev.json`.

## Стек

Выбранный стек:

- Python
- Docker
- pgvector
- embeddings: `BAAI/bge-base-en-v1.5`
- reranker: `BAAI/bge-reranker-base`
- LLM: модель генерации берётся из настройки OpenAI, той же, что уже используется в других проектах на этой машине. Идентификатор модели в этом репозитории не зафиксирован.

В `requirements.txt` перечислены `sentence-transformers`, `openai`, `python-dotenv`, `psycopg[binary]`, `pgvector` и `numpy`. `Dockerfile` пустой. Embeddings, pgvector и eval по этим зависимостям ещё не запускаются.

## Как запускать

Из корня проекта, в существующем `.venv`:

```bash
python main.py
```

Если в текущем shell нет активированного `.venv`, тот же вход запускается так:

```bash
.venv/bin/python main.py
```

`main.py` обрабатывает сплит `dev`: ingest, cleaning, затем chunking. Он печатает число документов до и после очистки, сколько подписей сохранено и пропущено, число вопросов и число чанков по стратегиям.

Выходы:

- `data/processed/dev_documents.json` — документы после ingest
- `data/processed/dev_documents_cleaned.json` — документы после cleaning
- `data/processed/dev_questions.json` — вопросы
- `data/chunks/dev_paragraph_0_0.json` — paragraph-чанки
- `data/chunks/dev_fixed_tokens_256_32.json` — token-чанки 256/32
- `artifacts/cleaning_dev.json` — сводка эффекта очистки: документы, символы и BGE-токены до и после, отброшенные короткие документы, подписи и число чанков

Рабочей последовательности команд для embeddings, базы данных и eval в проекте нет: соответствующие модули пустые, Docker-образ и схема pgvector не описаны. Эти шаги здесь не расписаны.

## Статус

Сейчас через `main.py` на сплите `dev` реально запускаются:

- ingest — `src/ingestion.py` собирает abstract и непустые абзацы `full_text`, сохраняет вопросы вместе с сырыми объектами ответов;
- cleaning — `src/cleaning.py` чистит текст и добавляет подписи, которые встречаются в evidence;
- chunking — `src/chunking.py` пишет paragraph-чанки и token-чанки 256/32.

Пустые файлы: `src/embeddings.py`, `src/vector_store.py`, `src/retrieval.py`, `src/hybrid_search.py`, `src/reranking.py`, `src/query_processing.py`, `src/generation.py`, `src/init.py`, `api.py`, `dashboard.py`, а также все файлы в `evaluation/`.

Embeddings, векторное хранилище, retrieval, генерация и evaluation ещё не запускаются. Метрики retrieval и генерации не считались.
