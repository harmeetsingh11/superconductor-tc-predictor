# Common tasks. Run `make help` to list them.
# Every target runs inside the project's uv-managed virtual environment.

.DEFAULT_GOAL := help
IMAGE_NAME := superconductor-tc-predictor
VERSION := $(shell grep -m1 '^version = ' pyproject.toml | cut -d '"' -f2)
IMAGE ?= $(IMAGE_NAME):$(VERSION)
LAMBDA_IMAGE ?= $(IMAGE_NAME)-lambda:$(VERSION)
CLUSTER := superconductor-tc
METRICS_SERVER_VERSION := v0.9.0
.PHONY: help setup check-env data lint format test notebook train serve docker-build docker-run \
	k8s-up k8s-down load-test onnx lambda-build lambda-run site site-serve space-deploy

help: ## Show available commands
	@grep -E '^[a-zA-Z0-9_-]+:.*?## ' $(MAKEFILE_LIST) | \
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

onnx: ## Export the models to models/model.onnx and verify it against XGBoost (run after train)
	uv run python -m superconductor_tc.onnx_export

serve: ## Start the prediction API on http://localhost:9696 (docs at /docs)
	uv run uvicorn predict:app --host 127.0.0.1 --port 9696

docker-build: ## Build the production Docker image (tagged with the version and latest)
	docker build -t $(IMAGE) -t $(IMAGE_NAME):latest .

docker-run: ## Run the Docker image on http://localhost:9696 (Ctrl+C to stop)
	docker run --rm --name superconductor-tc -p 127.0.0.1:9696:9696 $(IMAGE)

k8s-up: docker-build ## Create a local kind cluster with metrics-server and deploy the API (port 30096)
	kind create cluster --config k8s/kind-config.yaml
	kubectl apply -f https://github.com/kubernetes-sigs/metrics-server/releases/download/$(METRICS_SERVER_VERSION)/components.yaml
	kubectl -n kube-system patch deployment metrics-server --type=json \
		-p '[{"op":"add","path":"/spec/template/spec/containers/0/args/-","value":"--kubelet-insecure-tls"}]'
	kind load docker-image $(IMAGE) --name $(CLUSTER)
	kubectl apply -k k8s/
	kubectl rollout status deployment/superconductor-tc --timeout=180s

k8s-down: ## Delete the local kind cluster
	kind delete cluster --name $(CLUSTER)

load-test: ## Load-test the API on the cluster for 120 s (watch: kubectl get hpa -w)
	uv run python scripts/load_test.py --url http://localhost:30096

lambda-build: ## Build the AWS Lambda container image (ONNX runtime only)
	docker build -f serverless/Dockerfile -t $(LAMBDA_IMAGE) .

lambda-run: ## Run the Lambda image locally on port 9000 (AWS runtime interface emulator)
	docker run --rm --name superconductor-tc-lambda -p 127.0.0.1:9000:8080 $(LAMBDA_IMAGE)

site: ## Build the static in-browser demo into site/ (the Hugging Face static Space)
	uv run python -m superconductor_tc.browser_export --output site

site-serve: site ## Build the static demo and serve it on http://localhost:8000
	uv run python -m http.server 8000 --bind 127.0.0.1 --directory site

space-deploy: ## Deploy the committed code to the Hugging Face Space (CI does this; DRY_RUN=1 previews)
	bash scripts/deploy_space.sh
