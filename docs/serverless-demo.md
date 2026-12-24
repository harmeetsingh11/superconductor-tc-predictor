# Serverless deployment: AWS Lambda container (ONNX)

Recorded on 24 December 2026 on the development laptop (Intel Core i7-2620M, 8 GB RAM,
Ubuntu 24.04, Docker 29.1.3) with AWS's Lambda base image
`public.ecr.aws/lambda/python:3.12` and its built-in runtime interface emulator.
No AWS account is needed to reproduce it.

## Two ways to serve the same models

| | FastAPI service ([`Dockerfile`](../Dockerfile)) | Lambda function ([`serverless/Dockerfile`](../serverless/Dockerfile)) |
|---|---|---|
| Model runtime | XGBoost | ONNX Runtime (`models/model.onnx`, built by `make onnx`) |
| Python dependencies | 26 packages, including NumPy, pandas, SciPy, scikit-learn, XGBoost and FastAPI (396 MB installed) | 5 packages: NumPy, onnxruntime, protobuf, flatbuffers, packaging (129 MB installed) |
| Base image | `python:3.12-slim-trixie` (Debian) | `public.ecr.aws/lambda/python:3.12` (Amazon Linux 2023) |
| Image size: download / on disk | 166 MB / 728 MB | 239 MB / 950 MB |
| Explanations (SHAP) | yes | no: they need the XGBoost trees |
| Scaling | Kubernetes autoscaler, 2–5 pods ([demo](kubernetes-demo.md)) | per request, down to zero when idle |
| Best for | steady traffic, explanations, predictable latency | occasional or bursty use, paying only per request |

**On image size:** the Lambda image is larger even though its dependencies are three times
smaller, because AWS's base image (Amazon Linux 2023 with the Lambda runtime and emulator)
is much bigger than Debian slim. A slim base plus AWS's runtime interface client would be
smaller, but local testing would then need the emulator installed separately; the
standard AWS base image was kept for simplicity. "On disk" is what Docker 29 reports
(the compressed download plus the unpacked files).

## Same predictions as the API

- The ONNX file is written only after every output matches XGBoost on all 15,144
  materials ([`models/onnx_parity.json`](../models/onnx_parity.json)): largest differences
  3.8e-4 K (Tc), 2.8e-4 K (interval) and 5.1e-7 (probability).
- `tests/test_onnx.py` compares the two services on every material, and
  `tests/test_lambda.py` checks that the function returns the same JSON as `POST /predict`
  (with `"explanation": null`).
- Example: YBa2Cu3O7 gives 90.31 K, an 80% interval of 82.0–96.23 K and P(Tc ≥ 77 K) =
  0.9954 from both services.

## Reproduce it

```bash
make lambda-build                 # build the image
make lambda-run                   # terminal 1: run it with the emulator on port 9000

# terminal 2
URL=localhost:9000/2015-03-31/functions/function/invocations
curl -s $URL -d '{"formula": "YBa2Cu3O7"}'
curl -s $URL -d '{"formulas": ["MgB2", "HgBa2Ca2Cu3O8", "Cu-O", "XeF2"]}'
curl -s $URL -d '{"body": "{\"formula\": \"Nb3Sn\"}"}'    # the format a Lambda function URL sends
curl -s $URL -d '{"formula": "Xx2"}'                       # 422 with the reason
```

After retraining (`make train`), run `make onnx` to re-export and re-check `model.onnx`;
a test fails if the committed ONNX file no longer matches the XGBoost models.

## Measurements (emulator on the laptop)

| Invocation | Status | Duration |
|---|---|---|
| Cold start: imports plus loading the 11.5 MB `model.onnx` | – | 833 ms |
| `{"formula": "YBa2Cu3O7"}` | 200 | 3.2 ms |
| Batch of 4 formulas, one invalid | 200 | 4.0 ms |
| HTTP-style event (`Nb3Sn`) | 200 | 4.9 ms |
| `{"formula": "Xx2"}` | 422 | 1.5 ms |

The cold start is the emulator's `INIT REPORT`; the durations are its `INVOKE RTDONE`
times. Two fields of the emulator's `REPORT` lines are not measurements and are not
quoted: `Max Memory Used` repeats the configured memory size, and `Init Duration` does not
include the initialisation. On AWS, the `REPORT` line measures both.

```
INIT REPORT(durationMs: 832.818000)
INVOKE RTDONE(status: success, produced bytes: 0, duration: 3.167000ms)
INVOKE RTDONE(status: success, produced bytes: 0, duration: 4.045000ms)
INVOKE RTDONE(status: success, produced bytes: 0, duration: 4.931000ms)
rejected request (422): unknown element symbol 'Xx'
INVOKE RTDONE(status: success, produced bytes: 0, duration: 1.465000ms)
```

## Deploying to AWS (not done in this project)

Lambda requires images built with BuildKit and without provenance attestations
([AWS documentation](https://docs.aws.amazon.com/lambda/latest/dg/python-image.html)):

```bash
docker buildx build --platform linux/amd64 --provenance=false \
  -f serverless/Dockerfile -t superconductor-tc-lambda:0.1.0 .
```

Push the image to Amazon ECR, create the function from it, and add a function URL or an
API Gateway route; the handler accepts both direct invocations and HTTP events.
