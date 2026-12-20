# Superconductor Critical Temperature Predictor

Predict the critical temperature (Tc) of a superconductor from nothing more than its
chemical formula, and serve the model as a production-style API.

> **Status:** in progress (ML Zoomcamp 2026, Capstone 1). This README is completed as
> each stage lands; the final version documents the problem, results, and how to run
> every part of the project.

## Quick start (development)

Requirements: Linux or macOS, [uv](https://docs.astral.sh/uv/), `make`.

```bash
git clone https://github.com/harmeetsingh11/superconductor-tc-predictor.git
cd superconductor-tc-predictor
make setup        # create .venv and install locked dependencies
make check-env    # confirm every ML library runs on your CPU
make test         # run the test suite
```

## Data

UCI Superconductivity dataset (21,263 materials), CC BY 4.0. Original records from the
NIMS SuperCon database. Details and citation: [data/README.md](data/README.md).

## License

Code: [MIT](LICENSE). Data: CC BY 4.0 (see [data/README.md](data/README.md)).