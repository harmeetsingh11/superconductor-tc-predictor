# AWS Lambda container image: the prediction service as a serverless function.
# Runs the ONNX export of the models with onnxruntime + NumPy only (no XGBoost, pandas or
# scikit-learn). Build from the repository root:
#
#   docker build -f serverless/Dockerfile -t superconductor-tc-lambda .
#   docker run --rm -p 9000:8080 superconductor-tc-lambda
#   curl -s localhost:9000/2015-03-31/functions/function/invocations -d '{"formula": "YBa2Cu3O7"}'
#
# The AWS base image includes the Lambda runtime interface emulator used by that curl.
# To deploy to AWS, build with BuildKit and `--provenance=false` (an AWS requirement).
# Works with both BuildKit and Docker's legacy builder (no BuildKit-only syntax).

ARG LAMBDA_IMAGE=public.ecr.aws/lambda/python:3.12

# ---------------------------------------------------------------------------------------
# Stage 1: install the locked serverless dependencies (the "serverless" group in uv.lock)
# ---------------------------------------------------------------------------------------
FROM ${LAMBDA_IMAGE} AS deps

COPY --from=ghcr.io/astral-sh/uv:0.11.31 /uv /bin/uv
ENV UV_NO_CACHE=1 \
    UV_PYTHON_DOWNLOADS=0

WORKDIR /build
COPY pyproject.toml uv.lock ./
RUN uv export --frozen --only-group serverless --no-emit-project --output-file requirements.txt \
    && uv pip install --target /opt/deps --requirement requirements.txt

# ---------------------------------------------------------------------------------------
# Stage 2: the function image
# ---------------------------------------------------------------------------------------
FROM ${LAMBDA_IMAGE}

LABEL org.opencontainers.image.title="superconductor-tc-lambda" \
    org.opencontainers.image.description="Serverless (AWS Lambda, ONNX) superconductor critical temperature predictor" \
    org.opencontainers.image.source="https://github.com/harmeetsingh11/superconductor-tc-predictor" \
    org.opencontainers.image.licenses="MIT"

COPY --from=deps /opt/deps ${LAMBDA_TASK_ROOT}
COPY src/superconductor_tc ${LAMBDA_TASK_ROOT}/superconductor_tc
COPY models/model.onnx models/metadata.json ${LAMBDA_TASK_ROOT}/models/
COPY serverless/lambda_function.py ${LAMBDA_TASK_ROOT}/

ENV MODELS_DIR=${LAMBDA_TASK_ROOT}/models

CMD ["lambda_function.lambda_handler"]
