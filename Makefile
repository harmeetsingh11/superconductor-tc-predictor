# Common tasks. Run `make help` to list them.
# Every target runs inside the project's uv-managed virtual environment.

.DEFAULT_GOAL := help
IMAGE ?= superconductor-tc-predictor:latest
.PHONY: help setup check-env data lint format test notebook train serve docker-build docker-run

help: ## Show available commands
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | \
		awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-12s\033[0m %s\n", $$1, $$2}'

setup: ## Create .venv and install all dependencies from uv.lock
	uv sync --frozen

check-env: ## Verify every ML library runs on this CPU
	uv run python scripts/check_env.py

data: ## Download the dataset if it is missing (it is committed, so usually a no-op)
	uv run python -m superconductor_tc.data

lint: ## Check code style and common bugs
	uv run ruff check .
	uv run ruff format --check .

format: ## Auto-format code
	uv run ruff format .
	uv run ruff check --fix .

test: ## Run the test suite
	uv run pytest

notebook: ## Re-run notebook.ipynb top to bottom in a fresh kernel and save outputs (~10-15 min)
	uv run jupyter nbconvert --to notebook --execute --inplace \
		--ExecutePreprocessor.timeout=3600 notebook.ipynb

train: ## Train the final models from configs/train.yaml and save them to models/ (~1 min)
	uv run python train.py

serve: ## Start the prediction API on http://localhost:9696 (docs at /docs)
	uv run uvicorn predict:app --host 0.0.0.0 --port 9696

docker-build: ## Build the production Docker image
	docker build -t $(IMAGE) .

docker-run: ## Run the Docker image on http://localhost:9696 (Ctrl+C to stop)
	docker run --rm --name superconductor-tc -p 9696:9696 $(IMAGE)
