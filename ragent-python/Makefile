.PHONY: help install dev test lint format migrate docker-up docker-down clean

help:
	@echo "Available commands:"
	@echo "  install     Install dependencies"
	@echo "  dev         Start development server"
	@echo "  test        Run tests"
	@echo "  lint        Run linter"
	@echo "  format      Format code"
	@echo "  migrate     Run database migrations"
	@echo "  docker-up   Start infrastructure"
	@echo "  docker-down Stop infrastructure"
	@echo "  clean       Clean build artifacts"

install:
	uv sync --all-extras

dev:
	uv run uvicorn ragent.main:app --reload --host 0.0.0.0 --port 8000

test:
	uv run pytest tests/ -v --cov=ragent

lint:
	uv run ruff check src/

format:
	uv run ruff format src/

migrate:
	uv run alembic upgrade head

migrate-revision:
	uv run alembic revision --autogenerate -m "$(m)"

docker-up:
	docker compose -f deploy/docker-compose.yaml up -d

docker-down:
	docker compose -f deploy/docker-compose.yaml down

docker-logs:
	docker compose -f deploy/docker-compose.yaml logs -f

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete
	find . -type f -name "*.pyo" -delete
	find . -type d -name "*.egg-info" -exec rm -rf {} +
	rm -rf dist/ build/ .pytest_cache/ .mypy_cache/ .ruff_cache/
