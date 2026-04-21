# Ragent Python

Enterprise RAG System with Agentic Capabilities

## Quick Start

```bash
# Install dependencies
uv sync

# Start infrastructure
make docker-up

# Run development server
make dev
```

## Architecture

- **Web Framework**: FastAPI
- **Database**: PostgreSQL + SQLAlchemy 2.0 (async)
- **Vector DB**: Milvus / PgVector
- **Cache**: Redis
- **Message Queue**: Celery + Redis

## Project Structure

See `python-rag-architecture.md` for detailed architecture documentation.
