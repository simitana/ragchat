.PHONY: install test lint typecheck up down logs

install:
	pip install -e ".[dev]"

test:
	pytest

lint:
	ruff check .

typecheck:
	mypy

up:
	docker compose up --build

down:
	docker compose down -v

logs:
	docker compose logs -f
