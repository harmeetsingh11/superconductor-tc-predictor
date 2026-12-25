# Security

This project is a public demo of a machine-learning service. This page describes how it is
protected, what is deliberately out of scope, and how to report a problem.

The public demo on Hugging Face is a static site: the models run in the visitor's browser,
so there is no server behind it to attack, and nothing typed into it leaves the device. The
protections below apply to the API, which the repository also builds and deploys (Docker,
Kubernetes, AWS Lambda), and to the page in both forms.

## Reporting a vulnerability

Please report security problems privately through GitHub: on the repository's **Security**
tab, choose **Report a vulnerability**. Please don't open a public issue for them.

## What the service stores

Nothing. There are no accounts, cookies, database or uploads; formulas are processed in
memory and the answer is returned. Request bodies are never logged. A formula appears in the
standard access log only when it is part of a shared page link (`/?formula=...`).

## Protections

| Threat | Protection | Where |
|---|---|---|
| Cross-site scripting | User input and API output are inserted with `textContent` only (no `innerHTML`, no `eval`); no third-party scripts; a strict Content-Security-Policy allows only the page's own inline script and stylesheet, pinned by SHA-256 hash | `src/superconductor_tc/web/index.html`, `src/superconductor_tc/security.py` |
| Script injection on the static demo | The same strict policy, delivered in a `<meta>` tag (static hosting cannot send headers): only same-origin scripts, i.e. the page's pinned inline script and `browser.js`; no inline event handlers, no `eval`, no third-party code | `src/superconductor_tc/browser_export.py` |
| Clickjacking | CSP `frame-ancestors` allows embedding only by the page itself and Hugging Face Spaces | `security.py` |
| Oversized requests (memory exhaustion) | Request bodies over 256 KB are refused with 413 while they arrive, whether their size is declared or streamed | `security.py` |
| Malformed or hostile input | Strict request schemas (formula of at most 200 characters, at most 1,000 formulas, at most 100 explanations); the formula parser accepts only element symbols, amounts and parentheses; clear 422 errors and no stack traces | `predict.py`, `src/superconductor_tc/formula.py` |
| Injection (SQL, shell, file paths) | No database, shell command or file access is driven by input | – |
| Cross-site request forgery | No cookies or sessions, so there is nothing to forge | – |
| MIME sniffing, referrer leaks | `X-Content-Type-Options: nosniff`, `Referrer-Policy: no-referrer` on every response | `security.py` |
| Exposure on a shared network | Local development commands (`make serve`, `make docker-run`, `make lambda-run` and the kind cluster) listen on 127.0.0.1 only, so other devices on the same Wi-Fi cannot reach them. Inside containers the service listens on all interfaces, as the container network requires | `Makefile`, `k8s/kind-config.yaml` |
| Vulnerable dependencies | Versions locked with hashes in `uv.lock`; CI audits every shipped package with pip-audit on each push | `.github/workflows/ci.yml` |
| Leaked deployment credentials | The demo is deployed by CI with a fine-grained Hugging Face token that can write to this one Space only; it is an encrypted secret of a GitHub environment that only the deployment job on `main` can use (never pull requests or forks), and it is read from an environment variable, never a file or the command line | `scripts/deploy_space.sh`, `ci.yml` |
| Supply chain in CI | The third-party GitHub Action is pinned to a commit SHA; uv is pinned to one version everywhere | `ci.yml`, `Dockerfile` |
| Damage after a container compromise | Runs as non-root (UID 10001) with code and models read-only; on Kubernetes also a read-only root filesystem, all Linux capabilities dropped, no privilege escalation, the default seccomp profile and no service-account token | `Dockerfile`, `k8s/deployment.yaml` |
| Malicious model files | Models are stored as XGBoost UBJ and ONNX, data formats that cannot run code when loaded (unlike pickle) | `models/` |

The tests in `tests/test_api.py` and `tests/test_security.py` check the size limit, the
headers and the policy on every CI run.

## Out of scope and known limitations

- **No authentication or rate limiting in the application.** Anyone can call the API. Rate
  limits belong in front of the service (an API gateway, an ingress controller or the
  hosting platform); on this demo, abuse can at worst slow it down.
- **TLS is terminated by the platform** (Hugging Face Spaces, or an ingress on Kubernetes),
  not by the application.
- The `X-Served-By` header shows the pod or container name, to demonstrate load balancing.
  It is harmless here but would be removed from a production service.
- `/model-info` is public by design: model ID, training configuration, metrics and library
  versions.
- The local Kubernetes demo runs metrics-server with `--kubelet-insecure-tls`, which is
  acceptable on a kind cluster on a laptop and never on a real cluster.
