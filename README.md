# Portfolio Agent: an agentic AI job-search platform

A production-deployed AI agent that manages my job search, plus the portfolio site it lives in.
Built and operated end to end by **Tamrat Damtew**, an integration engineer turned AI engineer.

**Live:** https://ai.yetamrat.com · **Try the agent:** https://ai.yetamrat.com/demo ·
**Interactive guide (beginner to advanced):** https://tamrat2020.github.io/portfolio-agent-showcase/
· **Presentation (click-through, animated):** https://tamrat2020.github.io/portfolio-agent-showcase/presentation.html

> This is a **showcase**: a guided overview, the API contract, and six representative source files.
> The complete source (about 100 files and 290+ tests) is in a private repository and is
> **available on request**: tamratn001@gmail.com.

## What it does

- **An agent with a supervisor.** A LangGraph agent (Claude) manages my job tracker through an
  **MCP** tool server. When a recruiter email arrives (read-only Gmail), it proposes updates, and
  **nothing changes until I tap Approve on Telegram** (LangGraph `interrupt`, resumable for hours).
- **Ask about me.** A public RAG assistant that answers only from my documents and cites them.
  Hybrid retrieval (vectors + BM25 + rank fusion) is measured on an evaluation set: 80% top-1,
  97% top-4 on 35 questions.
- **A live demo.** Visitors run the same agent on private, fictional sample data. Every change
  pauses for *their* approval.

## Architecture

```mermaid
flowchart LR
  V[Visitor] -->|HTTPS| C[Caddy<br/>TLS + headers]
  T[Me: /admin, Telegram] -->|HTTPS| C
  C --> A[FastAPI app<br/>LangGraph agent, RAG, demo]
  A -->|MCP over stdio| M[MCP tool server<br/>separate process, no API key]
  A --> DB[(SQLite<br/>tracker, checkpoints, ledgers)]
  M --> DB
  A --> CH[(Chroma<br/>local embeddings)]
  A -->|Claude API| AN[Anthropic]
  A <-->|approve / reject| TG[Telegram bot]
  A -->|gmail.readonly| GM[Gmail API]
  A -.->|OTLP traces| J[Jaeger<br/>private]
  M -.->|OTLP traces| J
```

## Engineering practices, as built

| Practice | In this project |
|---|---|
| API contract | OpenAPI 3.1 generated from the code, committed ([docs/openapi.json](docs/openapi.json)), a test fails on drift |
| Versioning | `/api/v1` paths, semantic versions (1.0.0), a changelog |
| Errors | RFC 9457 problem details, with a **correlation ID** that finds the request's logs, trace and alert |
| Observability | Structured JSON logs; **OpenTelemetry** traces that continue across the MCP process boundary; Jaeger |
| Alerts | Every error-level log line reaches Telegram and email, with the trace link; throttled, no user data |
| Security | Least-privilege tools (no delete), read-only Gmail, fail-closed auth, strict CSP, prompt-injection evals, hardened server and containers |
| Reliability | Timeouts, retries, model fallbacks, budgets, atomic updates, at-most-once email handling, verified backups |
| User experience | Streaming progress (every tool step visible), rate limits shown with a countdown |
| Delivery | Docker (25-second deploys), Caddy with automatic HTTPS, CI on every push |

## The six files here

| File | Shows |
|---|---|
| [code/app/agent/graph.py](code/app/agent/graph.py) | The hand-built LangGraph loop and the human-approval `interrupt` |
| [code/app/approvals/service.py](code/app/approvals/service.py) | Telegram approvals: owner-only, decided by one atomic SQL update, expiring |
| [code/app/telemetry.py](code/app/telemetry.py) | OpenTelemetry setup, secret redaction at export, trace context across MCP |
| [code/app/alerts.py](code/app/alerts.py) | Alerts from the logging pipeline: safe content, throttling, no feedback loops |
| [code/app/ask/limits.py](code/app/ask/limits.py) | Sliding-window rate limits with quota headers people can see |
| [code/deploy/backup.py](code/deploy/backup.py) | Consistent backups of live SQLite databases, integrity-checked |

They're excerpts: they import modules that aren't published here, so they don't run on their own.

## Lessons learned

Tests caught real problems before they mattered:
- a trace leak of secret link keys, fixed by redacting at export instead of at span start
- an official SQL tracing plugin that silently did nothing on SQLAlchemy 2.1
- a plain-copy backup that lost rows still in SQLite's write-ahead log

The guide covers these and more.

---

© 2026 Tamrat Damtew. All rights reserved.
