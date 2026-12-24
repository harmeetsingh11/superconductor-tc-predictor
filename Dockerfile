# Production image for the prediction API (predict.py).
#
#   docker build -t superconductor-tc-predictor .
#   docker run --rm -p 9696:9696 superconductor-tc-predictor
#
# Two stages: the builder installs the locked runtime dependencies with uv; the final
# image gets only the virtual environment, predict.py and the trained models. No
# compilers, no uv, no tests, no notebook or PyTorch extras, and it runs as a non-root user.
# Works with both BuildKit and Docker's legacy builder (no BuildKit-only syntax).

ARG PYTHON_IMAGE=python:3.12-slim-trixie

# ---------------------------------------------------------------------------------------
# Stage 1: build the virtual environment
# ---------------------------------------------------------------------------------------
FROM ${PYTHON_IMAGE} AS builder

# uv, pinned to the same version that created uv.lock (official distroless image)
COPY --from=ghcr.io/astral-sh/uv:0.11.31 /uv /bin/uv

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_NO_CACHE=1 \
    UV_PYTHON_DOWNLOADS=0

WORKDIR /app

# Dependencies first, in their own layer: it is rebuilt only when the lock file changes.
# --no-default-groups installs the runtime dependencies only (no dev, ml or nn groups).
COPY pyproject.toml uv.lock .python-version ./
RUN uv sync --frozen --no-default-groups --no-install-project --no-editable

# Then the package itself, installed into the environment (not as an editable link),
# so the final image does not need the source tree.
COPY README.md LICENSE ./
COPY src ./src
RUN uv sync --frozen --no-default-groups --no-editable

# ---------------------------------------------------------------------------------------
# Stage 2: the runtime image
# ---------------------------------------------------------------------------------------
FROM ${PYTHON_IMAGE}

LABEL org.opencontainers.image.title="superconductor-tc-predictor" \
    org.opencontainers.image.description="Predicts a superconductor's critical temperature from its chemical formula" \
    org.opencontainers.image.source="https://github.com/harmeetsingh11/superconductor-tc-predictor" \
    org.opencontainers.image.licenses="MIT"

# A dedicated unprivileged user. A numeric UID lets Kubernetes verify runAsNonRoot.
RUN groupadd --gid 10001 app \
    && useradd --uid 10001 --gid app --no-create-home --shell /usr/sbin/nologin app

WORKDIR /app
COPY --from=builder /app/.venv /app/.venv
COPY predict.py ./
COPY models/regressor.ubj models/quantile.ubj models/classifier.ubj models/metadata.json ./models/

ENV PATH="/app/.venv/bin:$PATH" \
    MODELS_DIR=/app/models \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

# Files stay owned by root, so the service cannot modify its own code or models.
USER 10001

EXPOSE 9696

HEALTHCHECK --interval=15s --timeout=5s --start-period=20s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://localhost:9696/health', timeout=4)"]

# Exec form: uvicorn runs as PID 1 and receives SIGTERM directly for a graceful shutdown.
# Set WEB_CONCURRENCY to run several worker processes in one container.
CMD ["uvicorn", "predict:app", "--host", "0.0.0.0", "--port", "9696"]
