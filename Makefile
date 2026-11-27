# All targets run inside Docker so the host needs nothing but Docker itself.

COMPOSE = docker compose

.PHONY: up down build test check check-backend check-frontend logs

up:
	$(COMPOSE) up --build -d

down:
	$(COMPOSE) down

build:
	$(COMPOSE) build

logs:
	$(COMPOSE) logs -f

# Integration tests need postgres/redis/minio, so deps are started (a dedicated
# dryads_test database is created and migrated by the test fixtures).
test:
	$(COMPOSE) build api
	$(COMPOSE) run --rm api pytest -q

check: check-backend check-frontend

check-backend:
	$(COMPOSE) build api
	$(COMPOSE) run --rm --no-deps --entrypoint "" api sh -c "ruff check . && mypy --strict dryads"

check-frontend:
	# `docker compose build` has no --target flag; build the lint stage directly.
	docker build --target check ./frontend
