# GTA 6 RAG Assistant

Ask questions about **Grand Theft Auto VI** and get answers grounded in wiki sources, with citations.
Retrieval-augmented generation (RAG) on **AWS Bedrock**: Titan embeddings + Claude via the Converse API,
a ChromaDB vector store, and a FastAPI service with a small chat UI.

GTA VI launched on November 19, 2026, and its wikis change daily. That makes it a good RAG test case:
the model has no built-in knowledge of the game, so every answer has to come from fresh, retrieved data.

```
$ python -m app.cli ask "What is Leonida based on?"
Leonida is a fictional state based on Florida [1], and it contains Vice City, a take on Miami [2].

  [1] Grand Theft Auto VI (Wikipedia) > Overview   (https://en.wikipedia.org/wiki/Grand_Theft_Auto_VI)
  [2] Vice City (HD Universe) (GTA Wiki) > Overview (https://gta.wiki/w/Vice_City_(HD_Universe))
```
*(Example output; your answer depends on what the wikis say on the day you fetch.)*

## Architecture

```mermaid
flowchart LR
    subgraph Ingest ["Ingest (batch)"]
        W[gta.wiki + Wikipedia<br/>MediaWiki API] -->|fetch| R[data/raw/*.md<br/>+ meta.json]
        R -->|section-aware<br/>chunking| C[Chunks]
        C -->|Titan Embeddings V2| E[(Chroma<br/>cosine index)]
    end
    subgraph Query ["Query (online)"]
        U[User / UI] -->|POST /ask| A[FastAPI]
        A -->|embed question| T[Titan]
        A -->|top-k search| E
        A -->|context + question| L[Claude on Bedrock<br/>Converse API]
        L -->|answer + citations| A
    end
```

| Step | What happens | Why |
| --- | --- | --- |
| Fetch | Pull pages through the MediaWiki `action=parse` API; strip infoboxes, navboxes, references | Clean text gives better embeddings; the API is more stable than scraping HTML |
| Chunk | Split on headings, then ~1,200-char windows with 200 overlap; prefix each chunk with `Title > Section` | Chunks stay on one topic, and the prefix tells the embedding what the chunk is about |
| Embed | Titan Text Embeddings V2 (or Nova Multimodal Embeddings), 1,024 dims | AWS-native and cheap; the model is chosen in config, with one index per model |
| Store | Chroma persistent collection with metadata (source URL, section, fetch date, content hash) | Runs locally with zero ops; this is the only file to swap for OpenSearch or pgvector |
| Retrieve | Top-k nearest chunks, dropping anything under a similarity floor | If nothing is relevant, the app says "I don't know" and makes **no** LLM call |
| Generate | Claude Haiku 4.5 with a strict system prompt: answer only from context, cite `[n]`, treat context as data | Grounding plus citations reduce hallucination; the context rule defends against prompt injection hidden in wiki text |

**Incremental ingest:** each page's content hash is stored. Re-running `ingest` re-embeds only pages that
changed, so the daily refresh after launch is cheap.

## Quick start

Prerequisites: Python 3.11+, an AWS account with **Bedrock model access** for *Anthropic Claude Haiku 4.5*
and an embedding model, and local AWS credentials (`aws configure` or `aws sso login`).

Embedding model: the default is *Amazon Titan Text Embeddings V2*. If your account or region doesn't offer it,
set `BEDROCK_EMBED_MODEL_ID=amazon.nova-2-multimodal-embeddings-v1:0` in `.env` to use *Amazon Nova Multimodal
Embeddings* instead. Nova embeds documents and questions with different purposes (`GENERIC_INDEX` and
`GENERIC_RETRIEVAL`), which suits retrieval. Each embedding model gets its own index, so switching only needs a
re-`ingest`.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
cp .env.example .env                  # adjust region/model if needed

python -m app.cli fetch               # download the pages listed in data/sources.yaml
python -m app.cli ingest              # chunk + embed + index
python -m app.cli ask "Who are the protagonists?"
python -m app.cli eval                # retrieval hit-rate@5 and MRR on eval/golden.jsonl

uvicorn app.main:app --reload         # UI at http://localhost:8000, API docs at /docs
```

With Docker:

```bash
docker compose run --rm api python -m app.cli fetch
docker compose run --rm api python -m app.cli ingest
docker compose up
```

**Minimum IAM permissions:** `bedrock:InvokeModel` on your embedding model and the Claude inference profile, and nothing else.

**Cost:** a full ingest of the default ~20 pages is a few hundred Titan calls (fractions of a cent). Each question is
one embedding call plus one Haiku call with roughly 2–3K input tokens.

## Adding data

Edit `data/sources.yaml`. Any MediaWiki site works: give its `api.php` URL and page titles. A bad title is skipped
with a warning. If the gta.wiki API path changes, open `https://gta.wiki/w/Special:Version` and copy the
`api.php` entry point.

Scraped pages and the index are git-ignored. The repo ships code and config, not third-party content.

## Evaluation

`eval/golden.jsonl` holds questions and the keywords a supporting chunk must contain. `app.cli eval` reports:

- **hit_rate@k**: share of questions where supporting evidence appears in the top-k chunks
- **MRR**: how high that evidence ranks

The eval checks retrieval only, so it costs nothing per run. Rerun it after changing chunk size, `top_k`, the
embedding model, or sources, and record the numbers in a PR.

## Tests and CI

```bash
pytest          # 21 offline tests; Bedrock is stubbed, so no AWS account is needed
ruff check .
```

GitHub Actions runs lint and tests on every push and PR, then builds the Docker image.

## Mapping to production on AWS

| This demo | Production on AWS |
| --- | --- |
| Chroma on local disk | Amazon OpenSearch Serverless (vector), Aurora PostgreSQL + pgvector, or **Bedrock Knowledge Bases** (managed chunking, embedding and sync from S3) |
| `data/raw` folder | S3 bucket, versioned, with lifecycle rules |
| `app.cli fetch` + `ingest` | EventBridge Scheduler → Lambda or Step Functions (daily refresh) |
| `uvicorn` | ECS Fargate behind an ALB, or API Gateway + Lambda |
| `.env` + local creds | IAM task role (least privilege); Secrets Manager for anything secret |
| Python logs | CloudWatch Logs + metrics (latency, tokens, no-answer rate); X-Ray traces |
| Prompt rules | Plus **Bedrock Guardrails** (`BEDROCK_GUARDRAIL_ID` is already wired in) |

Well-Architected notes:

- **Security:** least-privilege IAM, no keys in code, and untrusted wiki text treated as data in the prompt.
- **Reliability:** boto3 adaptive retries with backoff; one bad page doesn't fail the fetch run.
- **Cost:** incremental re-embedding, Haiku by default, and no LLM call when retrieval finds nothing.
- **Operational excellence:** CI on every push, plus a repeatable eval as a quality gate.

## Project layout

```
app/
  config.py      settings from env / .env
  fetch.py       MediaWiki → markdown
  documents.py   loading + section-aware chunking
  bedrock.py     Titan embeddings + Claude (Converse API)
  store.py       Chroma vector store
  rag.py         ingest + retrieve + answer
  main.py        FastAPI (/ask, /sources, /health, UI)
  cli.py         fetch | ingest | ask | eval
data/sources.yaml
eval/            golden set + retrieval metrics
tests/           offline unit + API tests
```

## Attribution

Content is fetched at runtime from [GTA Wiki](https://gta.wiki) and [Wikipedia](https://en.wikipedia.org)
(CC BY-SA 4.0). Every answer links back to the source page. Grand Theft Auto and related names are
trademarks of Take-Two Interactive / Rockstar Games. This is an unofficial fan and learning project.
