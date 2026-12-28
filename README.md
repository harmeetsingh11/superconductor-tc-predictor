# Superconductor Tc Predictor

Estimate the critical temperature of a superconductor from nothing but its chemical
formula, together with a calibrated uncertainty range, the probability that cheap liquid
nitrogen is cold enough to use it, and an explanation of what drove the estimate.

[![CI](https://github.com/harmeetsingh11/superconductor-tc-predictor/actions/workflows/ci.yml/badge.svg)](https://github.com/harmeetsingh11/superconductor-tc-predictor/actions/workflows/ci.yml)
[![Open in Spaces](https://huggingface.co/datasets/huggingface/badges/resolve/main/open-in-hf-spaces-sm.svg)](https://huggingface.co/spaces/harmeetsingh11/superconductor-tc-predictor)
![Python 3.12](https://img.shields.io/badge/python-3.12-blue?logo=python&logoColor=white)
[![uv](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/uv/main/assets/badge/v0.json)](https://github.com/astral-sh/uv)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

**Live demo: <https://huggingface.co/spaces/harmeetsingh11/superconductor-tc-predictor>**
(nothing to install; the models run in your browser).

<p align="center">
  <img src="docs/screenshots/deploy_live_demo.png" width="760"
       alt="The live demo on Hugging Face Spaces: MgB2 predicted at 35.5 K with an 80% interval of 29.3 to 39.2 K, the features behind the estimate, and seven formulas ranked by predicted Tc">
</p>

| | |
|---|---|
| **Input** | A chemical formula, for example `YBa2Cu3O7` or `(Ba0.6K0.4)Fe2As2` |
| **Output** | Predicted Tc in kelvin, an 80% prediction interval, the probability that Tc ≥ 77 K, and the five features that moved the estimate most |
| **Data** | 21,263 measurements from Japan's NIMS SuperCon database (via UCI), cleaned to 15,144 unique materials |
| **Models** | Three XGBoost models: a Tc regressor, a quantile model for the interval, a 77 K classifier |
| **Test-set results** | RMSE 9.1 K (R² 0.93), ROC AUC 0.986 for Tc ≥ 77 K, 81% coverage for the 80% interval |
| **Serving** | FastAPI in Docker, Kubernetes with autoscaling, an AWS Lambda container (ONNX), and a static in-browser version on Hugging Face |
| **Course** | [ML Zoomcamp 2026](https://github.com/DataTalksClub/machine-learning-zoomcamp) by DataTalks.Club, Capstone 1 |

> **Peer reviewers:** the [peer review guide](#peer-review-guide) maps every evaluation
> criterion to the file and section that covers it. The quickest check is the live demo;
> a full local check (`make setup && make test && make serve`) takes about ten minutes.

## Contents

- [The problem](#the-problem)
- [Peer review guide](#peer-review-guide)
- [Dataset](#dataset)
- [Exploratory data analysis](#exploratory-data-analysis)
- [Features](#features)
- [Model training and selection](#model-training-and-selection)
- [Final evaluation on the test set](#final-evaluation-on-the-test-set)
- [Limitations](#limitations)
- [Run the project locally](#run-the-project-locally)
- [Use the API](#use-the-api)
- [Run it in Docker](#run-it-in-docker)
- [Deployment](#deployment)
  - [Kubernetes with autoscaling](#kubernetes-with-autoscaling)
  - [AWS Lambda container with ONNX](#aws-lambda-container-with-onnx)
  - [In-browser version on Hugging Face Spaces](#in-browser-version-on-hugging-face-spaces)
- [Architecture](#architecture)
- [Design decisions](#design-decisions)
- [Testing and CI/CD](#testing-and-cicd)
- [Reproducibility](#reproducibility)
- [Project structure](#project-structure)
- [Commands](#commands)
- [Tech stack](#tech-stack)
- [Security](#security)
- [Future improvements](#future-improvements)
- [Acknowledgements and license](#acknowledgements-and-license)

---

## The problem

### Why the critical temperature matters

A superconductor carries electric current with **zero resistance**, but only when it is
colder than its **critical temperature, Tc**. MRI scanners, particle accelerators,
fusion magnets and some power cables already rely on superconductors, and Tc decides how
expensive they are to run:

| Coolant | Boils at | What it means |
|---|---|---|
| Liquid helium | 4.2 K | Scarce and expensive; needed for conventional superconductors such as Nb₃Sn |
| Liquid hydrogen | 20.3 K | Colder than nitrogen can reach, but flammable |
| **Liquid nitrogen** | **77.4 K** | Cheap and plentiful. A material with Tc above 77 K can be cooled with it |

That 77 K line is why "high-temperature" superconductors, the copper oxides (cuprates)
discovered in the late 1980s, mattered so much, and why researchers still look for new
materials that cross it.

### Why predict Tc from a formula

There is no accepted theory that predicts Tc for cuprates or iron-based superconductors,
so new superconductors are still found largely by trial and error: synthesise a candidate,
cool it, measure. Each candidate costs days of lab work. A model that estimates Tc from
the **chemical formula alone** lets a researcher rank hundreds of candidate compositions
in seconds and spend lab time on the most promising ones. The formula is the one piece
of information available before anything has been made.

### How the solution is used

A materials researcher has a list of candidate compositions, for example a doping series
like `Ba1-xKxFe2As2` for several values of x. They paste the list into the demo's
**Rank several formulas** box (or send it to `POST /screen`) and get the candidates ranked
by predicted Tc. For each one they see:

- **the predicted Tc**, for ranking;
- **an 80% prediction interval**, which tells them how far to trust it: about ±3 K for a
  conventional superconductor, often ±15 K for a cuprate;
- **the probability that Tc ≥ 77 K**, the commercially important question;
- **the five features that moved the estimate**, so a surprising prediction can be
  checked against chemical intuition;
- **warnings** when a formula contains an element the model never saw in training.

The same models are available as a JSON API, as a Docker image, on Kubernetes, as an AWS
Lambda function and as a static web page, so the tool can sit inside a lab's own
pipeline or be used directly in a browser.

### What it cannot do

Every material in the training data **is** a superconductor. The model therefore answers
"if this composition superconducts, how high would Tc be?", not "does it superconduct at
all?". It also sees only the formula: pressure, oxygen content, sample quality and
crystal structure are invisible to it. More in [Limitations](#limitations).

### Two prediction tasks, one input

| Task | Type | Main metric | Why this metric |
|---|---|---|---|
| Predict Tc in kelvin | Regression | RMSE (plus MAE and R²) | The error is in kelvin, the unit researchers think in; RMSE penalises large misses |
| Is Tc ≥ 77 K? | Binary classification | ROC AUC (plus PR AUC and F1) | Only 17.6% of materials are positive, so accuracy would be misleading |

---

## Peer review guide

Each ML Zoomcamp
[evaluation criterion](https://github.com/DataTalksClub/machine-learning-zoomcamp/blob/master/projects/README.md#evaluation-criteria)
and where to find it:

| Criterion | Where to look | Summary |
|---|---|---|
| **Problem description** | [The problem](#the-problem) | What Tc is, why 77 K matters, who uses the tool and how, and what it cannot do |
| **EDA** | [`notebook.ipynb`](notebook.ipynb) sections 3–8, summarised in [EDA](#exploratory-data-analysis) | Value ranges, missing values, a data-quality audit (23 bad records), duplicate analysis, target distribution, families and elements, feature importance with Spearman correlation and mutual information |
| **Model training** | Notebook sections 9–15, summarised in [Model training](#model-training-and-selection) | Seven model families (dummy, Ridge/logistic, decision tree, random forest, XGBoost, LightGBM and a PyTorch neural network), each tuned with cross-validation or early stopping and compared with the same 5-fold cross-validation; log target tested for each family |
| **Exporting notebook to script** | [`train.py`](train.py), [`src/superconductor_tc/training.py`](src/superconductor_tc/training.py), [`configs/train.yaml`](configs/train.yaml) | `make train` retrains the final models from the config in about a minute |
| **Reproducibility** | [Reproducibility](#reproducibility), [`data/`](data) | Dataset committed with SHA-256 checksums, locked dependencies, fixed seeds; `make notebook` re-runs the notebook top to bottom, and a test fails if it was not run that way |
| **Model deployment** | [`predict.py`](predict.py), [Use the API](#use-the-api) | FastAPI service with `/predict`, `/screen`, `/health`, `/model-info` and Swagger docs at `/docs` |
| **Dependency and environment management** | [`pyproject.toml`](pyproject.toml), [`uv.lock`](uv.lock), [Run locally](#run-the-project-locally) | uv with a locked virtual environment; the README shows how to install it and activate it |
| **Containerization** | [`Dockerfile`](Dockerfile), [Run it in Docker](#run-it-in-docker) | Two-stage image, non-root user, health check; build and run commands below |
| **Cloud deployment** | [Deployment](#deployment) | Live URL on Hugging Face Spaces, deployed by CI; Kubernetes manifests with an autoscaling test ([results](docs/kubernetes-demo.md)); an AWS Lambda container ([results](docs/serverless-demo.md)) |

**A ten-minute check:**

1. Open the [live demo](https://huggingface.co/spaces/harmeetsingh11/superconductor-tc-predictor)
   and try a few formulas.
2. Skim the notebook, rendered on
   [nbviewer](https://nbviewer.org/github/harmeetsingh11/superconductor-tc-predictor/blob/main/notebook.ipynb)
   if GitHub does not display it.
3. `git clone`, `make setup`, `make test` (166 tests), `make serve`, then open
   <http://localhost:9696>. Details in [Run the project locally](#run-the-project-locally).

---

## Dataset

### Source

| | |
|---|---|
| Dataset | [Superconductivity Data](https://archive.ics.uci.edu/dataset/464/superconductivty+data), UCI Machine Learning Repository (id 464), DOI [10.24432/C53P47](https://doi.org/10.24432/C53P47) |
| Original records | SuperCon database of the National Institute for Materials Science (NIMS), Japan |
| Size | 21,263 rows, one per reported measurement |
| License | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), which allows redistribution with attribution |
| Citation | Hamidieh, K. (2018). A data-driven statistical model for predicting the critical temperature of a superconductor. *Computational Materials Science* 154, 346–354 |

The files are committed in [`data/raw/`](data/raw) (about 27 MB) with checksums in
[`data/checksums.sha256`](data/checksums.sha256). [`data/README.md`](data/README.md)
describes them and how to download them again from UCI.

### Why this dataset

- **It is the largest public collection of measured critical temperatures**, compiled by a
  national research institute from the published literature.
- **It is a known benchmark.** The dataset author's paper reports an RMSE of about 9.5 K,
  which gives a reference point for my results.
- **It fits the problem exactly.** It contains a chemical formula and a Tc for every row,
  which is all a formula-only model needs.
- **Its license allows committing it**, so the project works even if the UCI site is
  down.
- **It has real-world flaws worth handling properly:** typos, retracted results and
  repeated measurements. Cleaning them turned out to be one of the most important parts
  of the project.

### Two files, and why only one is used for training

| File | Contents | Used for |
|---|---|---|
| `unique_m.csv` | The formula string, how many atoms of each of 86 elements (H to Rn) it contains, and `critical_temp` in kelvin | **Training.** The API receives a formula, so every feature must be computable from a formula |
| `train.csv` | 81 features the dataset author computed from element properties (atomic mass, radius, valence, ...) | Not used: they need the author's element-property tables, which are not part of the dataset, so the API could not compute them for a new formula |

### Data-quality problems I found

**23 bad records** (notebook section 3.3). A non-cuprate with a very high Tc is
suspicious, so I read through those records one by one:

| Problem | Records | Example |
|---|---|---|
| Typo | 1 | `Pr185Ce0.15Cu1O4` is the cuprate Pr₁.₈₅Ce₀.₁₅CuO₄ with a missing decimal point; as written it would be 97% praseodymium |
| Retracted results | 5 | Superconductivity in C₆₀ at 41–52 K and in C₆₀/CHBr₃ at 115 K, from the J. H. Schön papers retracted in 2002–2003 after a misconduct investigation |
| Copper lost during data entry | 17 | `Y1Ba23O` is YBa₂Cu₃O with "Cu" dropped ("Ba2" + "Cu3" became "Ba23"); in `Hg0.8Mo0.2Sr2Y0.35Ca0.65Ca2O6`, "Cu2" was recorded as "Ca2" |

Each excluded record and its reason is listed in
[`src/superconductor_tc/dataset.py`](src/superconductor_tc/dataset.py), and a test checks
that every entry matches a real row. Some surprising records are genuine and were kept:
H₂S superconducts at high Tc, but only under extreme pressure, and Na-doped WO₃ at 91 K is
a reported surface effect.

**Repeated measurements** (section 3.4). SuperCon records measurements, not materials:
YBa₂Cu₃O₇ appears 110 times. **28.7% of the rows repeat a composition**, and 351
compositions are written in more than one way (`V3Si0.9Al0.1` and `V0.75Si0.225Al0.025`
are the same material). A random row split would put the same material in both the
training and the test set and flatter the score. I therefore merged rows by
**normalised composition**, using the median reported Tc.

**A noise floor.** Repeated reports of the same composition disagree by **7.1 K RMS**,
because oxygen content, pressure and sample quality differ between experiments. No
formula-only model can beat the measurements themselves, so an RMSE in the high single
digits is close to the best achievable.

<p align="center">
  <img src="docs/figures/duplicate_spread.png" width="720"
       alt="Spread of repeated Tc reports for the most-measured materials">
</p>

**Result:** 21,263 rows → 15,144 unique materials, each appearing once, so any random
split is automatically grouped by material.

---

## Exploratory data analysis

The full analysis is in [`notebook.ipynb`](notebook.ipynb). The main findings:

**Shape and missing values.** 21,263 rows and 88 columns, no missing values. Every one of
the 21,263 formulas is parsed by the project's own parser, which reproduces the dataset's
element-count columns exactly (largest difference 1.1 × 10⁻¹⁶).

**Value ranges.** Tc runs from about 0.0002 K to 185 K (mean 34.4 K, median 20 K). Large
element amounts such as `Nb80Ga20` or `B105` are legitimate: alloys are often written in
atomic percent and fullerides contain 60 carbon atoms. Because the features use atomic
fractions, `Nb80Ga20` and `Nb4Ga1` become identical.

**The target.** Tc is right-skewed (skewness 0.88) and has two humps: conventional
superconductors below about 20 K and cuprates between 30 and 130 K. **2,662 materials
(17.6%) have Tc ≥ 77 K.** A log target was tested for every model family (it lost to the
raw target for all tree models).

<p align="center">
  <img src="docs/figures/target_distribution.png" width="760" alt="Distribution of Tc and of log(1 + Tc)">
</p>

**Material families.** Almost all high-Tc materials are cuprates, so the classifier's real
job is to tell which cuprates reach 77 K (about 35% of them do):

| Family | Materials | Median Tc | Tc ≥ 77 K |
|---|---|---|---|
| Cuprates (copper oxides) | 7,509 | 62.0 K | 2,659 (35.4%) |
| Iron-based | 1,232 | 19.0 K | 0 |
| Other | 6,403 | 4.2 K | 3 |

<p align="center">
  <img src="docs/figures/tc_by_family.png" width="760" alt="Tc by material family">
</p>

**Elements.** Hg and Tl top the chart of median Tc by element (they form the highest-Tc
cuprate families), and the cuprate building blocks O, Cu, Ba, Ca and Y also sit at the
high end. Elements of classic low-temperature superconductors (Sn, Mo, V, Nb, B) sit at
the low end. Nine elements
never appear (He, Ne, Ar, Kr, Xe, Pm, Po, At, Rn), so **the API warns** when a formula
contains one. Materials with four to six elements reach the highest Tc.

<p align="center">
  <img src="docs/figures/elements_median_tc.png" width="760" alt="Median Tc of materials containing each element">
</p>

**Feature importance.** Measured against the targets with Spearman rank correlation and
mutual information. The engineered summary features earn their place: by rank
correlation with log(1 + Tc), `is_cuprate` (0.78), `n_elements` (0.70), `mixing_entropy`
(0.64) and `group_std` (0.61) lead; by mutual information, `group_std` and `group_mean`
rank with the copper and oxygen fractions at the top. Only 5 of the 98 features carry no
information about either target, and all 98 were kept because tree models ignore
uninformative features on their own.

<p align="center">
  <img src="docs/figures/feature_importance_mi.png" width="760" alt="Mutual information of each feature with Tc and with the 77 K label">
</p>

**From findings to decisions:**

| Finding | Decision |
|---|---|
| 23 bad records | Dropped, each with a documented reason |
| 29% of rows repeat a material; some materials have several spellings | One row per normalised composition (median Tc), so every split is grouped by material |
| Repeated reports disagree by about 7 K RMS | Treat about 7 K as the noise floor when judging RMSE |
| Tc is right-skewed and bimodal | Test a log(1 + Tc) target against the raw target for each model family |
| Only 17.6% of materials have Tc ≥ 77 K | ROC AUC and PR AUC, stratified splits |
| Nearly all high-Tc materials are cuprates | A cuprate feature, and errors reported per family |
| Nine elements never seen | The API returns a warning for formulas containing them |
| Non-linear relationships, many sparse features | Compare linear models, tree ensembles and a neural network |

---

## Features

[`FormulaFeaturizer`](src/superconductor_tc/features.py) turns a formula into **98
numbers**: the atomic fraction of each of the 86 elements, plus 12 summary features.

| Summary feature | What it measures |
|---|---|
| `n_elements` | Number of distinct elements |
| `z_mean`, `z_std`, `z_min`, `z_max` | Composition-weighted mean and spread of atomic numbers, lightest and heaviest element |
| `period_mean` | Weighted mean periodic-table row |
| `group_mean`, `group_std` | Weighted mean and spread of periodic-table columns |
| `mixing_entropy` | −Σ x ln x over the element fractions: how evenly mixed the composition is |
| `max_fraction` | Share of the most abundant element |
| `is_cuprate` | Contains copper and oxygen |
| `is_iron_based` | Contains iron with As, P, S, Se or Te, and is not a cuprate |

Two details matter for serving:

- **The same code runs everywhere.** Training, the notebook, the API, the Lambda function
  and (through a JavaScript port) the browser all compute features with the same
  implementation in [`descriptors.py`](src/superconductor_tc/descriptors.py), so there is
  no training/serving skew.
- **The features are bit-for-bit deterministic.** NumPy's dot product lets the BLAS library
  choose the order of additions, and that order changes with the CPU, so the same formula
  could produce features that differ in the last bit on two machines. That is enough to
  tip a tree split for a material sitting right at a threshold. Sums therefore use
  `math.fsum` (exactly rounded, independent of order) and the logarithm is a port of
  fdlibm's, written in plain IEEE arithmetic. I found this while building the browser
  version: before the change, 4 of 15,144 predictions differed from the JavaScript
  version by up to 0.17 K.

---

## Model training and selection

### Protocol

- **Hold-out test set:** 20% of the materials (3,029), stratified by the 77 K label, set
  aside first and used **once**, for the final numbers.
- **Model selection:** 5-fold cross-validation on the other 80% (12,115 materials).
- Each row is a unique material, so the split and every fold are grouped by material: no
  material is in both training and validation data.
- The split and the scoring functions live in
  [`modeling.py`](src/superconductor_tc/modeling.py), so `train.py` uses the identical
  test set.

### What was trained and tuned

| Model | Tuned | Best setting |
|---|---|---|
| Dummy (median / class prior) | – | Reference point |
| Ridge regression | `alpha` ∈ {0.1, 1, 10, 100}, raw and log target | `alpha` = 0.1, log target |
| Logistic regression | `C` ∈ {0.01, 0.1, 1, 10} | `C` = 10 |
| Decision tree | `max_depth` ∈ {5, 10, 15, 20, 30, none} × `min_samples_leaf` | depth 30, leaf 5 |
| Random forest | `max_features` ∈ {0.2, 0.33, 0.5} × `min_samples_leaf` ∈ {1, 3}; number of trees from the out-of-bag error curve; class weighting | 0.5 and 1; 200 trees |
| XGBoost | `max_depth` × `min_child_weight` (regression), `max_depth` ∈ {4, 6, 8} (classification); number of trees by early stopping | depth 8, `min_child_weight` 3, 865 trees; classifier depth 8, 256 trees |
| LightGBM | `num_leaves` × `min_child_samples`; early stopping | 31 leaves, 5 samples, 1,273 trees |
| Neural network (PyTorch MLP) | Units per hidden layer ∈ {64, 128, 256} × dropout ∈ {0, 0.2}, then learning rate ∈ {0.0003, 0.001, 0.003}; early stopping | 2 × 256 units, dropout 0.2, learning rate 0.001 |

For the boosting models and the network, each candidate was trained on 80% of the
training set and early-stopped on the other 20%. Only the chosen configuration was then scored with the
same 5-fold cross-validation as the other models, so the comparison stays fair.

### Results (5-fold cross-validation, best configuration per family)

| Regression | RMSE (K) | MAE (K) | R² |
|---|---|---|---|
| Dummy (median) | 36.86 | 27.09 | −0.18 |
| Ridge, log target | 18.02 | 12.26 | 0.717 |
| Decision tree | 12.06 | 6.84 | 0.873 |
| Random forest | 9.47 ± 0.32 | 5.36 | 0.922 |
| **XGBoost** | **9.37 ± 0.19** | 5.30 | 0.924 |
| LightGBM | 9.43 ± 0.21 | 5.36 | 0.923 |
| Neural network | 10.86 ± 0.40 | 6.60 | 0.897 |

| Classification (Tc ≥ 77 K) | ROC AUC | PR AUC |
|---|---|---|
| Dummy (class prior) | 0.500 | 0.176 |
| Rule: "is it a cuprate?" | 0.803 | – |
| Logistic regression | 0.942 | 0.735 |
| Random forest | 0.982 | 0.912 |
| **XGBoost** | **0.982** | 0.912 |
| LightGBM | 0.982 | 0.914 |

<p align="center">
  <img src="docs/figures/model_comparison.png" width="800" alt="Cross-validated scores of the best model of each family">
</p>

### The neural network

Tree ensembles usually beat neural networks on tabular data, but I wanted to check rather
than assume. Notebook section 14 trains a multilayer perceptron in PyTorch: the 98
standardised features, two hidden layers of ReLU units with dropout, Adam, mini-batches of
256 and early stopping on the validation RMSE. It is wrapped in the scikit-learn interface,
so it goes through exactly the same cross-validation as every other model, and fixed seeds
with PyTorch's deterministic algorithms make every run give the same weights.

- **Dropout decides the result for the larger networks.** Without it, networks of 128 and
  256 units stop improving before epoch 100 and start memorising the training data; with
  dropout 0.2 they keep improving past epoch 150 and finish lower. For the 64-unit network,
  dropout removes more capacity than it saves.
- **The best network reaches 10.86 K** in cross-validation: better than a single decision
  tree, but about 1.5 K behind the tree ensembles. The log target was worse here too
  (12.04 K against 10.80 K on the validation split).
- **Why the trees win.** Most features are element fractions that are zero for almost
  every material. A tree uses them with one "present or not" split; a network has to
  approximate such steps with smooth functions, which takes more data than 12,000
  materials. This matches the wider finding of Grinsztajn et al. (2022) on tabular data of
  this size. The network would also lose the quantile output and the exact explanations
  that the service returns.

### Why XGBoost

LightGBM, XGBoost and the random forest are **statistically tied**: they differ by about
0.1 K, less than the fold-to-fold standard deviation (0.2–0.3 K), and every strong model
lands about 2 K above the 7 K noise floor. Their order is not even stable. When I made the
features bit-for-bit deterministic, which changed a few values in their last digit,
LightGBM moved from 9.33 K to 9.43 K, while XGBoost stayed at exactly 9.37 K. With the
leaders tied, I chose on engineering grounds:

- XGBoost is already the service's runtime dependency, and its models are saved in its
  own UBJ format rather than pickle, which cannot run code when loaded.
- One XGBoost model can predict several quantiles at once, which the prediction
  interval uses.
- It computes exact SHAP contributions natively (`pred_contribs`), which the API returns
  as explanations.
- Its trees convert exactly to ONNX, which the Lambda function uses.
- It is stable: retraining reproduces the same model files byte for byte (see
  [Reproducibility](#reproducibility)).

The raw target was kept: the log target was worse for every tree model (validation RMSE
10.64 K versus 9.78 K for XGBoost), because it spends the model's effort on low-Tc
materials.

---

## Final evaluation on the test set

The final models were refit on the whole training set and evaluated once on the 3,029
held-out materials.

### Predicted Tc

| | RMSE | MAE | R² |
|---|---|---|---|
| **All test materials** | **9.11 K** | **5.11 K** | **0.927** |
| Cuprates (1,464) | 12.21 K | 8.11 K | 0.843 |
| Iron-based (263) | 6.80 K | 4.91 K | 0.732 |
| Other (1,302) | 4.00 K | 1.77 K | 0.732 |

The test RMSE matches the cross-validation estimate (9.37 ± 0.19 K), so model selection did
not overfit. Cuprates are hardest: their Tc depends on oxygen content and doping, which a
nominal formula captures only roughly, the same reason repeated reports of YBa₂Cu₃O₇
disagree.

<p align="center">
  <img src="docs/figures/test_predicted_vs_measured.png" width="520" alt="Predicted versus measured Tc on the test set">
</p>

### Tc ≥ 77 K

The decision threshold, **0.34**, maximises F1 on out-of-fold predictions on the training
set (never on the test set). On the test set: **ROC AUC 0.986, PR AUC 0.937**, precision
0.82, recall 0.89, F1 0.85.

| | Predicted < 77 K | Predicted ≥ 77 K |
|---|---|---|
| **Actual < 77 K** | 2,393 | 104 |
| **Actual ≥ 77 K** | 58 | 474 |

### Prediction intervals

A quantile XGBoost model predicts the 10th and 90th percentiles of Tc. Raw quantile
intervals are usually too narrow on new data, so they are calibrated with **conformalized
quantile regression** (Romano et al., 2019): on held-out calibration data, measure how far
the intervals miss, then widen them by exactly that margin. The margin is computed **per
material family**, so each family gets its own 80%, not just the dataset as a whole. The
code is in [`intervals.py`](src/superconductor_tc/intervals.py).

| Family | Coverage before | Coverage after | Mean width after |
|---|---|---|---|
| **All** | 61% | **81%** | 18.8 K |
| Cuprates | 62% | 82% | 31.2 K |
| Iron-based | 54% | 74% | 17.1 K |
| Other | 61% | 82% | 5.2 K |

Calibration works for cuprates and other materials. Iron-based materials stay at 74%:
their margin is estimated from only about 200 calibration materials, so read their
intervals as somewhat optimistic.

### Explanations

For every prediction, XGBoost computes **SHAP contributions**: how many kelvin each feature
added to or removed from the average training material (33.6 K). They add up exactly to
the prediction. The API returns the top five; averaged over the test set, they show what
the model relies on:

<p align="center">
  <img src="docs/figures/final_feature_importance.png" width="760" alt="Mean absolute SHAP contribution of the top features on the test set">
</p>

Being a cuprate moves a prediction by about 20 K on average. Within cuprates, the Ba, Cu,
Ca and O fractions refine it, reflecting the structure family and doping level.
Praseodymium also ranks highly: substituting Pr into YBa₂Cu₃O₇ is known to suppress
superconductivity, and the model learned this from the data alone.

### Compared with the noise floor and the original paper

The test RMSE of 9.1 K is about 2 K above the 7.1 K disagreement between repeated
measurements. The dataset author reports about 9.5 K, from a random split that keeps
repeated measurements. My split keeps every material on one side only, so its results are
a fair estimate of performance on materials the model has not seen.

---

## Limitations

- **It estimates how high Tc would be, not whether a compound superconducts.** Every
  training material is a superconductor; asking about table salt still returns a number.
- **It sees only the formula.** Pressure (H₂S reaches 185 K only under extreme pressure),
  oxygen content, sample quality and crystal structure are invisible, so polymorphs and
  high-pressure phases are out of scope.
- **Cuprate predictions are the least precise** (RMSE 12.2 K); the wider intervals for
  cuprates reflect this.
- **Interval coverage is below target for iron-based materials** (74% instead of 80%).
- **Elements never seen in training** (He, Ne, Ar, Kr, Xe, Pm, Po, At, Rn) produce a
  warning; such predictions are extrapolations.
- Heavier elements than radon are rejected, because the training data stops at Rn.

---

## Run the project locally

### Prerequisites

| Tool | Version used | Needed for |
|---|---|---|
| Linux or macOS (on Windows, use WSL2) | Xubuntu 24.04 | Everything |
| [uv](https://docs.astral.sh/uv/getting-started/installation/) | 0.11.31 | Python environment; it also installs Python 3.12 if you do not have it |
| `git`, `make` | – | Cloning, project commands |
| [Docker](https://docs.docker.com/engine/install/) | 29.1.3 | Container, Kubernetes and Lambda sections |
| [kind](https://kind.sigs.k8s.io/docs/user/quick-start/#installation) and [kubectl](https://kubernetes.io/docs/tasks/tools/) | 0.33.0 and 1.38.0 | Kubernetes section only |
| [Node.js](https://nodejs.org/) 20 or newer | 20.15.0 | Optional: the tests that compare the browser version with the API |

Everything was developed and tested on a 2011 laptop (Intel Core i7-2620M, 8 GB RAM), so
any recent machine is enough. That CPU lacks AVX2, which some ML wheels require, hence
the `make check-env` step below.

Install uv with the official installer if you do not have it:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

### 1. Clone and create the environment

```bash
git clone https://github.com/harmeetsingh11/superconductor-tc-predictor.git
cd superconductor-tc-predictor
make setup        # uv sync --frozen: creates .venv with the exact versions in uv.lock
```

`make setup` creates a virtual environment in `.venv` and installs every dependency group
(runtime, development, notebook, serverless and PyTorch's CPU build), in about a minute
when uv already has the packages cached.
To activate it in your shell:

```bash
source .venv/bin/activate
```

You do not have to activate it: every `make` command runs inside it through `uv run`, and
so does `uv run <command>`.

| Dependency group | Contents | Installed by |
|---|---|---|
| runtime | NumPy, pandas, scikit-learn, XGBoost (CPU build), FastAPI, Uvicorn, Pydantic, PyYAML | everything, including the Docker image |
| `dev` | pytest, httpx, ruff | `make setup`, CI |
| `ml` | LightGBM, matplotlib, seaborn, JupyterLab, ONNX tools | `make setup` |
| `serverless` | ONNX Runtime | `make setup`, the Lambda image |
| `nn` | PyTorch (CPU build), for the notebook's neural network | `make setup` |

### 2. Check that the libraries run on your CPU

```bash
make check-env
```

This runs a small real computation with each ML library in a separate process. On CPUs
without AVX2, some wheels crash with "Illegal instruction" only when they first do work,
not at import time; this check finds that in seconds.

### 3. Run the tests

```bash
make test
```

Expected: `166 passed` in about two minutes. Without Node.js, the 9 tests that run the
JavaScript version are skipped (`157 passed, 9 skipped`); CI always runs them.

### 4. Explore the notebook

```bash
uv run jupyter lab notebook.ipynb   # browse it interactively
make notebook                       # or re-run it top to bottom and save the outputs (20-30 min)
```

### 5. Retrain the models

```bash
make train        # uv run python train.py
```

This reads [`configs/train.yaml`](configs/train.yaml) (the hyperparameters chosen in the
notebook), trains the three models, calibrates the intervals, chooses the decision
threshold, evaluates on the test set and writes the results to `models/`. It took 55
seconds on the laptop above.

| File in `models/` | Contents |
|---|---|
| `regressor.ubj` | Tc regressor (XGBoost UBJ format) |
| `quantile.ubj` | 10th/90th percentile model for the interval |
| `classifier.ubj` | Tc ≥ 77 K classifier |
| `metadata.json` | Model ID, threshold, interval margins, feature names, test metrics, library versions |
| `model.onnx`, `onnx_parity.json` | All three models in one ONNX file for the Lambda function, and its verification report (`make onnx`) |

`python train.py --config my.yaml --output /tmp/models` trains with another config or
writes elsewhere.

### 6. Start the API

```bash
make serve        # uv run uvicorn predict:app --host 127.0.0.1 --port 9696
```

Then open:

- <http://localhost:9696>: the demo page shown at the top of this README;
- <http://localhost:9696/docs>: interactive API documentation (Swagger UI).

<details>
<summary>Screenshot: the demo page served by the API</summary>

<p align="center">
  <img src="docs/screenshots/demo.png" width="760"
       alt="The demo page served by the FastAPI service at localhost:9696, predicting 130.5 K for HgBa2Ca2Cu3O8 and ranking seven formulas">
</p>

</details>

---

## Use the API

| Method | Path | What it does |
|---|---|---|
| `POST` | `/predict` | Predict one formula, with explanation |
| `POST` | `/screen` | Rank up to 1,000 formulas by predicted Tc; unreadable formulas are listed separately |
| `GET` | `/health` | Liveness check, used by Docker and Kubernetes |
| `GET` | `/model-info` | Model ID, training configuration, test metrics, library versions |
| `GET` | `/` | The demo page |
| `GET` | `/docs` | Swagger UI, generated from the request and response schemas |

### Predict one formula

```bash
curl -s localhost:9696/predict -H 'Content-Type: application/json' \
  -d '{"formula": "YBa2Cu3O7"}'
```

```json
{
  "formula": "YBa2Cu3O7",
  "family": "cuprate",
  "tc_k": 90.31,
  "interval": { "low_k": 82.0, "high_k": 96.23, "coverage": 0.8 },
  "above_77k": { "probability": 0.9954, "predicted": true, "threshold": 0.34 },
  "explanation": {
    "baseline_k": 33.63,
    "top_contributions": [
      { "feature": "is_cuprate", "description": "cuprate (contains Cu and O)", "contribution_k": 25.81 },
      { "feature": "frac_Ba", "description": "Ba fraction", "contribution_k": 10.11 },
      { "feature": "frac_Cu", "description": "Cu fraction", "contribution_k": 8.1 },
      { "feature": "group_std", "description": "spread of periodic-table columns", "contribution_k": 3.54 },
      { "feature": "frac_O", "description": "O fraction", "contribution_k": 2.67 }
    ]
  },
  "warnings": [],
  "model_id": "ff40f762ff7d"
}
```

YBa₂Cu₃O₇'s measured Tc is about 90 K. The model starts from the 33.6 K average, and the
contributions explain how it gets to 90.3 K: being a cuprate adds 25.8 K, the barium and
copper fractions another 18 K, and so on.

### Rank several formulas

```bash
curl -s localhost:9696/screen -H 'Content-Type: application/json' \
  -d '{"formulas": ["MgB2", "HgBa2Ca2Cu3O8", "Cu-O", "Nb3Sn"], "explain_top": 0}'
```

The response lists the valid formulas by rank (HgBa₂Ca₂Cu₃O₈ 130.5 K, MgB₂ 35.5 K, Nb₃Sn
17.5 K) and reports `Cu-O` under `errors` with the reason
`unexpected character '-' at position 3`. `explain_top` (default 10) limits explanations
to the highest-ranked candidates, because explanations are the expensive part.

### Errors and limits

| Request | Response |
|---|---|
| `{"formula": "Xx2"}` | `422` with `"unknown element symbol 'Xx'"` |
| `{"formula": "XeF2"}` | `200`, with a warning that xenon never appeared in training |
| A formula longer than 200 characters, more than 1,000 formulas, `explain_top` above 100 | `422` with the reason |
| A request body larger than 256 KB | `413` |

Formulas may use decimals and parentheses: `Ba0.6K0.4Fe2As2`, `(Ba0.6K0.4)Fe2As2` and
`Ca2.5Ba2(Cu3O7)2` all work.

### Example client

[`scripts/request_example.py`](scripts/request_example.py) uses only the Python standard
library:

```bash
uv run python scripts/request_example.py
```

<details>
<summary>Output</summary>

```text
POST /screen  6 formulas, ranked by predicted Tc
rank  formula             Tc (K)   80% interval (K)  P(>=77 K)
   1  HgBa2Ca2Cu3O8        130.5      111.3 - 135.0       1.00
   2  YBa2Cu3O7             90.3        82.0 - 96.2       1.00
   3  MgB2                  35.5        29.3 - 39.2       0.00
   4  Ba0.6K0.4Fe2As2       35.2        17.8 - 39.2       0.00
   5  Nb3Sn                 17.5        14.6 - 19.9       0.00
   6  Al                     0.9          0.0 - 2.4       0.00
```

It first prints the full `/predict` response for HgBa₂Ca₂Cu₃O₈.

</details>

<p align="center">
  <img src="docs/screenshots/api-docs.png" width="640" alt="Swagger UI at /docs with a successful POST /predict request">
</p>

---

## Run it in Docker

```bash
make docker-build    # builds superconductor-tc-predictor:0.1.0 (and :latest)
make docker-run      # runs it on http://localhost:9696 (Ctrl+C to stop)
```

Or with plain Docker:

```bash
docker build -t superconductor-tc-predictor .
docker run --rm -p 127.0.0.1:9696:9696 superconductor-tc-predictor
```

Then test it from another terminal:

```bash
curl -s localhost:9696/health
# {"status":"ok","model_id":"ff40f762ff7d","version":"0.1.0"}
uv run python scripts/request_example.py
docker ps --format '{{.Image}}  {{.Status}}'
# superconductor-tc-predictor:0.1.0  Up 24 seconds (healthy)
```

How the [`Dockerfile`](Dockerfile) is built:

- **Two stages.** The first installs the locked runtime dependencies with uv; the final
  image gets only the virtual environment, `predict.py` and the three model files. No
  compilers, uv, tests, notebook or PyTorch.
- **Small.** Based on `python:3.12-slim-trixie`: a 166 MB download (728 MB on disk), with a
  CPU-only XGBoost build that avoids about 200 MB of unused NVIDIA libraries.
- **Non-root.** Runs as UID 10001 and cannot modify its own code or models.
- **Health check** on `/health`, used by `docker ps` and by Kubernetes probes.
- Works with Docker's legacy builder as well as BuildKit.

---

## Deployment

The same models are deployed four ways. Each has a different trade-off:

| | FastAPI in Docker | Kubernetes | AWS Lambda (ONNX) | In-browser (Hugging Face) |
|---|---|---|---|---|
| Code | [`Dockerfile`](Dockerfile) | [`k8s/`](k8s) | [`serverless/`](serverless) | [`browser_export.py`](src/superconductor_tc/browser_export.py), [`browser.js`](src/superconductor_tc/web/browser.js) |
| Model runtime | XGBoost | XGBoost | ONNX Runtime | JavaScript |
| Explanations | yes | yes | no | yes |
| Scaling | one container | 2–5 pods, CPU autoscaling | per request, to zero | every visitor's own device |
| Evidence | CI smoke test, [fresh-clone run](#verified-from-a-fresh-clone) | [Load test](#kubernetes-with-autoscaling) with screenshots | [Emulator run](#aws-lambda-container-with-onnx) | [Live URL](https://huggingface.co/spaces/harmeetsingh11/superconductor-tc-predictor) |

### Kubernetes with autoscaling

The manifests in [`k8s/`](k8s) deploy the Docker image to a local
[kind](https://kind.sigs.k8s.io/) cluster:

- a **Deployment** with startup, readiness and liveness probes on `/health`, CPU and memory
  requests and limits (250m/256Mi, 1 CPU/512Mi), a read-only root filesystem, no root
  user, and rolling updates that never reduce capacity (`maxUnavailable: 0`);
- a **HorizontalPodAutoscaler** that keeps 2 to 5 pods at 60% CPU;
- a **NodePort Service** on port 30096, bound to 127.0.0.1 only.

```bash
make k8s-up                                   # build the image, create the cluster, install metrics-server, deploy
curl -s localhost:30096/predict -H 'Content-Type: application/json' -d '{"formula": "MgB2"}'
kubectl get hpa superconductor-tc --watch     # terminal 1: watch the autoscaler
make load-test                                # terminal 2: 8 concurrent clients for 120 s
make k8s-down                                 # delete the cluster
```

**Results.** I ran the load test again from a fresh clone on 28 December 2026: 8
concurrent clients sending `POST /predict` for 120 s, on the 2011 laptop described in
[Prerequisites](#prerequisites).

| | |
|---|---|
| Requests | 3,959 in 120 s, **0 failed** |
| Scale-up | 2 → 5 pods within one metrics cycle (15 s) of CPU reaching 206% of the request, against a 60% target |
| Throughput | about 28 requests/s on 2 pods → about 43 requests/s on 5 pods |
| Latency under overload | p50 198 ms, p90 447 ms, p99 956 ms |
| Scale-down | 5 → 4 → 2 pods about 90 s after the load stopped |
| Load balancing | All five pods served traffic, 16–26% of the requests each |

<p align="center">
  <img src="docs/screenshots/kubernetes-hpa.png" width="760"
       alt="kubectl get hpa --watch: CPU jumps to 206% of the target, the replicas go from 2 to 5, and back to 2 after the load">
</p>

<p align="center">
  <img src="docs/screenshots/kubernetes-load-test.png" width="760"
       alt="The load test: 3,959 requests and 0 errors, with the pods serving rising from 2 to 5">
</p>

The dip at 30–40 s is the three new pods starting and loading the models while the first
two carry the load; after that, throughput climbs to about 43 requests/s. It grows about
1.5×, not 2.5×, because all pods and the load generator share the four hardware threads of
one laptop; on a multi-node cluster each new pod brings its own CPU. No request failed
while pods were added or removed, thanks to readiness probes and `maxUnavailable: 0`.
[`docs/kubernetes-demo.md`](docs/kubernetes-demo.md) has the raw output of this run and of
an earlier one, which gave the same picture.

### AWS Lambda container with ONNX

For occasional or bursty use, the models also run as an AWS Lambda container that needs
neither XGBoost nor scikit-learn:

- `make onnx` converts all three XGBoost models into one 11.5 MB ONNX file and writes it
  only after every output matches XGBoost on all 15,144 materials (largest difference
  0.0004 K).
- [`serverless/lambda_function.py`](serverless/lambda_function.py) accepts a direct
  invocation or an HTTP event from a function URL, and answers in the HTTP format that
  function URLs and API Gateway expect.
- The image is built on AWS's official base image, which includes the runtime interface
  emulator, so it can be tested locally without an AWS account.

```bash
make lambda-build
make lambda-run                               # terminal 1: emulator on port 9000

URL=localhost:9000/2015-03-31/functions/function/invocations   # terminal 2
curl -s $URL -d '{"formula": "YBa2Cu3O7"}'
curl -s $URL -d '{"formulas": ["MgB2", "HgBa2Ca2Cu3O8", "Cu-O"]}'
```

The response comes in the HTTP format, with the prediction as a JSON string in `body`
(shortened here):

```text
{"statusCode": 200, "headers": {"Content-Type": "application/json"}, "body": "{\"formula\": \"YBa2Cu3O7\", ...}"}
```

Decoded, `body` is the same JSON as `/predict`, with `explanation` set to `null` because
explanations need the XGBoost trees:

```json
{
  "formula": "YBa2Cu3O7",
  "family": "cuprate",
  "tc_k": 90.31,
  "interval": { "low_k": 82.0, "high_k": 96.23, "coverage": 0.8 },
  "above_77k": { "probability": 0.9954, "predicted": true, "threshold": 0.34 },
  "explanation": null,
  "warnings": [],
  "model_id": "ff40f762ff7d"
}
```

A list of formulas comes back ranked, like `/screen`, with unreadable ones under `errors`.
Measured with the emulator from a fresh clone: an 869 ms cold start (starting ONNX Runtime
and loading the model), then about 5 ms per invocation. I did not deploy it to AWS;
[`docs/serverless-demo.md`](docs/serverless-demo.md) has the measurements and the exact
commands for doing so.

<details>
<summary>Screenshot: the emulator starting (left) and a batch invocation (right)</summary>

<p align="center">
  <img src="docs/screenshots/lambda-invoke.png" width="860"
       alt="The Lambda emulator log with an 869 ms cold start, and a batch invocation ranking HgBa2Ca2Cu3O8 first and reporting Cu-O as unreadable">
</p>

</details>

### In-browser version on Hugging Face Spaces

The [live demo](https://huggingface.co/spaces/harmeetsingh11/superconductor-tc-predictor)
is a **static site**: the three models run in the visitor's browser, so there is no
server to pay for or attack, and the formulas people type never leave their device.

**Why static:** Hugging Face now offers Docker Spaces only on paid plans, while static
Spaces are free. Rather than drop the explanations or pay for hosting, I ported the
prediction path to JavaScript.

**How it works:**

- [`browser_export.py`](src/superconductor_tc/browser_export.py) exports every tree of
  the three XGBoost models as compact typed arrays, gzip-compressed and stored as text
  (2.2 MB): Hugging Face serves small text files from the Space itself, while binary files
  would be redirected to a CDN that the page's security policy does not allow.
- [`browser.js`](src/superconductor_tc/web/browser.js) (no dependencies) parses formulas, computes the same 98 features, evaluates the trees in 32-bit floats as
  XGBoost does, and computes exact TreeSHAP explanations.
- XGBoost's probability uses the C library's `expf` and `logf`, which are not correctly
  rounded, so I ported glibc's versions too.
- The page is the same HTML file the API serves; one attribute switches it to in-browser
  mode.

**It gives exactly the API's answers.** On every CI run, `tests/test_browser.py` runs the
JavaScript under Node.js and checks that, for all 15,144 training materials, the features
and the raw outputs of all three models are bit-identical to Python and XGBoost, and the
JSON responses (including error messages for 28 tricky inputs) are identical to the API's.
Explanations agree with XGBoost to within 0.0001 K.

**Try the static version locally:**

```bash
make site-serve          # builds site/ and serves it on http://localhost:8000
```

<details>
<summary>Screenshot: the static version served locally</summary>

<p align="center">
  <img src="docs/screenshots/demo_model_run_in_browser.png" width="760"
       alt="The static version at localhost:8000, with the footer note that the models run in the browser">
</p>

</details>

**Continuous deployment.** After every push to `main` whose tests and container builds
pass, the `deploy-space` CI job builds the site from that exact commit and uploads it with
the official Hugging Face CLI ([`scripts/deploy_space.sh`](scripts/deploy_space.sh)).
`DRY_RUN=1 make space-deploy` shows what would be uploaded without uploading anything.

<details>
<summary>Setting up deployment for your own fork</summary>

1. Create a free **Static** Space on Hugging Face (template: Blank).
2. Create a **fine-grained** access token with write access to that Space only.
3. In your GitHub repository, open **Settings → Environments → New environment**, name it
   `huggingface-space`, restrict it to the `main` branch, and add the token as the
   environment secret `HF_TOKEN`.
4. Change `SPACE_ID` in `scripts/deploy_space.sh` and the URL in the `deploy-space` job of
   `.github/workflows/ci.yml`.
5. Push to `main`, or run the workflow manually from the Actions tab.

Without the secret, the deploy job prints a notice and skips the upload, so forks and pull
requests never fail because of it.

</details>

---

## Architecture

```mermaid
flowchart TB
    data[("data/raw<br/>21,263 measurements")] --> pkg["src/superconductor_tc<br/>parser, cleaning, features<br/>training, intervals, prediction"]
    pkg --> nb["notebook.ipynb<br/>EDA and model selection"]
    nb -- "chosen hyperparameters" --> cfg["configs/train.yaml"]
    cfg --> train["train.py"]
    pkg --> train
    train --> models[("models/<br/>3 XGBoost models, metadata.json")]

    models --> api["predict.py<br/>FastAPI"]
    api --> docker["Docker image"]
    docker --> k8s["Kubernetes<br/>2 to 5 pods, autoscaling"]

    models --> onnx["model.onnx"]
    onnx --> lambda["AWS Lambda container"]

    models --> site["Static site<br/>browser.js and the trees"]
    site --> space["Hugging Face Space<br/>(the live demo)"]
```

One package, [`src/superconductor_tc`](src/superconductor_tc), holds every piece of
logic: parsing, cleaning, features, training, intervals and prediction. The notebook,
`train.py`, the API, the Lambda function and the browser export all import it, so the
notebook's results are exactly what gets deployed.

---

## Design decisions

**One row per material, not per measurement.** Merging the 6,096 repeated measurements was
the single most important modelling decision. Without it, the test set would contain
materials the model had already seen, and the score would look better than the model is.

**Features from the formula only.** The dataset's 81 ready-made features would have been
easier, but they cannot be computed for a new formula without the author's element tables.
A model that cannot be served is not useful.

**Calibrated intervals, per family.** A point estimate alone hides how uncertain a cuprate
prediction is. Conformalized quantile regression gives intervals with a measured coverage,
and calibrating per family stops easy materials from masking the hard ones.

**Explanations from the model itself.** XGBoost's native SHAP values are exact and cost no
extra dependency, so every prediction can be explained in the API, the demo page and the
static site.

**A threshold chosen without the test set.** The 0.34 threshold comes from out-of-fold
predictions on the training data, so the test set stays a fair estimate.

**uv with a lock file and dependency groups.** The Docker image installs only the runtime
group (no notebook, ONNX tools or PyTorch), and every environment uses the exact versions
in `uv.lock`.

**A neural network as a fair challenger.** Tree ensembles usually win on tabular data, but
I tested that instead of assuming it: the network got the same tuning protocol and the same
cross-validation as every other model, and finished about 1.5 K behind.

**ONNX for serverless.** Lambda bills per memory and start-up time. ONNX Runtime needs
5 Python packages instead of 26 for the FastAPI service, and the conversion is verified
on every material before the file is written.

**A static demo instead of a paid server.** Running the models in the browser made the
demo free to host, private for its users and impossible to overload, at the cost of a
JavaScript port that the tests hold to bit-for-bit parity.

---

## Testing and CI/CD

### Tests

166 tests in [`tests/`](tests) run in about two minutes (`make test`):

| File | What it checks |
|---|---|
| `test_formula.py` | The parser, including that all 21,263 dataset formulas reproduce their element-count columns |
| `test_elements.py` | The periodic-table data matches the dataset's element columns |
| `test_data.py` | Download and extraction: row counts, checksums, path-traversal protection |
| `test_dataset.py` | Composition keys, merging repeated measurements, every excluded record exists in the raw data |
| `test_features.py` | Fractions sum to 1, formula scale does not change features, scikit-learn pipeline compatibility |
| `test_modeling.py` | The split is disjoint, stratified and reproducible; metric functions |
| `test_intervals.py` | Conformal calibration restores the requested coverage, overall and per group |
| `test_training.py` | Config validation, all artifacts written, saved models reload with identical predictions |
| `test_predictor.py` | Known materials, point inside its interval, contributions add up to the prediction, warnings |
| `test_api.py` | Every endpoint, error messages, request limits, security headers, oversized bodies refused |
| `test_security.py` | The Content-Security-Policy pins the page's exact inline script and stylesheet |
| `test_onnx.py` | The ONNX service matches XGBoost on every material; the committed ONNX file is up to date |
| `test_lambda.py` | The Lambda handler returns the same JSON as the API, for direct and HTTP invocations |
| `test_browser.py` | The JavaScript version is bit-identical to Python and XGBoost (see above); the static site's files and links work on Hugging Face |
| `test_notebook.py` | The notebook has no error outputs and was run top to bottom in one session |
| `test_package.py` | Package version and paths |

### Continuous integration and deployment

Every push runs [`.github/workflows/ci.yml`](.github/workflows/ci.yml):

| Job | What it does |
|---|---|
| Lint and test | `ruff check`, `ruff format --check`, all 166 tests |
| Audit | `pip-audit` on every package the services ship |
| Docker | Builds the image, starts it, waits for the health check, calls `/predict` and `/screen`, checks it does not run as root |
| Lambda | Builds the Lambda image, starts it with the emulator and invokes it |
| Deploy | On `main` only, after all of the above: rebuilds the static site and deploys it to Hugging Face |

<p align="center">
  <img src="docs/screenshots/ci-pipeline.png" width="860"
       alt="A GitHub Actions run with all five jobs green, ending with the deployment to Hugging Face Spaces">
</p>

---

## Reproducibility

- **Data:** committed, with SHA-256 checksums verified on load; `make data` downloads it
  again from UCI if it is missing.
- **Environment:** `uv.lock` pins every package version and hash; `.python-version` pins
  Python 3.12.
- **Randomness:** one seed (42) for every split and model, set in
  [`configs/train.yaml`](configs/train.yaml); the neural network also uses PyTorch's
  deterministic algorithms.
- **Notebook:** `make notebook` re-executes it in a fresh kernel; a test fails if the saved
  notebook contains errors or cells run out of order.
- **Training:** `make train` reproduces the deployed models **byte for byte**: the retrained
  model files have the same SHA-256 as the committed ones, which I checked on two machines
  with different CPUs. Each model set also has an ID derived from the configuration and the
  data checksum (`ff40f762ff7d`), shown in every API response and on the demo page.
- **Features:** deterministic to the last bit on any CPU (see [Features](#features)).

### Verified from a fresh clone

On 28 December 2026 I cloned the repository into an empty folder and followed this README
exactly as a reviewer would:

| Step | Result |
|---|---|
| `make setup`, `make check-env` | Every library works, including on a CPU without AVX2 |
| `make test` | 165 passed |
| `make train` | Test RMSE 9.11 K; all three model files byte-identical to the committed ones |
| `make serve`, `scripts/request_example.py` | The answers shown in [Use the API](#use-the-api) |
| `make docker-build`, `make docker-run` | The same answers; the container reports `healthy` |
| `make k8s-up`, `make load-test` | 3,959 requests, 0 failed; 2 → 5 → 2 pods |
| `make lambda-build`, `make lambda-run` | The same predictions; 869 ms cold start |
| `make site-serve` | The static version works, loading only its four files |

---

## Project structure

```text
superconductor-tc-predictor/
├── notebook.ipynb              # EDA, model selection, tuning, final evaluation
├── train.py                    # Trains the final models from configs/train.yaml
├── predict.py                  # FastAPI service (the demo page, /predict, /screen, ...)
├── configs/train.yaml          # Final hyperparameters chosen in the notebook
├── data/
│   ├── raw/                    # unique_m.csv (used) and train.csv (comparison only)
│   ├── checksums.sha256
│   └── README.md               # Source, license, citation, re-download instructions
├── src/superconductor_tc/      # All shared logic, imported by everything above
│   ├── formula.py              #   Chemical formula parser
│   ├── elements.py             #   Periodic-table data (H to Rn)
│   ├── data.py                 #   Download and checksum verification
│   ├── dataset.py              #   Cleaning: excluded records, merging repeated measurements
│   ├── descriptors.py          #   The 98 features (NumPy only, deterministic)
│   ├── features.py             #   scikit-learn transformer around descriptors.py
│   ├── modeling.py             #   Train/test split, cross-validation, metrics
│   ├── intervals.py            #   Conformalized quantile regression
│   ├── training.py             #   Final training procedure used by train.py
│   ├── artifacts.py            #   Model file names and locations
│   ├── predictor.py            #   Loads the models, predicts, explains, warns
│   ├── postprocess.py          #   Shared response formatting (API, Lambda)
│   ├── onnx_export.py          #   XGBoost to ONNX conversion with parity check
│   ├── onnx_predictor.py       #   ONNX Runtime predictor for Lambda
│   ├── browser_export.py       #   Builds the static in-browser site
│   ├── security.py             #   Content-Security-Policy, request size limit
│   └── web/                    #   index.html (demo page), browser.js (in-browser models)
├── models/                     # Trained models, metadata.json, model.onnx
├── tests/                      # 166 tests (tests/js: Node.js runner for the browser tests)
├── Dockerfile                  # Production image for the API
├── k8s/                        # kind cluster, Deployment, Service, HorizontalPodAutoscaler
├── serverless/                 # AWS Lambda handler and Dockerfile
├── space/README.md             # Hugging Face Space card
├── scripts/                    # check_env.py, request_example.py, load_test.py, deploy_space.sh
├── docs/                       # Figures, screenshots, Kubernetes and serverless write-ups
├── .github/workflows/ci.yml    # CI/CD pipeline
├── Makefile                    # All project commands (make help)
├── pyproject.toml, uv.lock     # Dependencies, locked
└── SECURITY.md                 # Threat model and protections
```

---

## Commands

`make help` lists them all:

| Command | What it does |
|---|---|
| `make setup` | Create `.venv` and install all dependencies from `uv.lock` |
| `make check-env` | Verify every ML library runs on this CPU |
| `make data` | Download the dataset if it is missing (it is committed, so usually nothing to do) |
| `make lint` / `make format` | Check / fix code style with ruff |
| `make test` | Run the test suite |
| `make notebook` | Re-run the notebook top to bottom and save the outputs (20–30 min) |
| `make train` | Train the final models and save them to `models/` (about 1 min) |
| `make onnx` | Export the models to `models/model.onnx` and verify it against XGBoost |
| `make serve` | Start the API on <http://localhost:9696> |
| `make docker-build` / `make docker-run` | Build / run the Docker image |
| `make k8s-up` / `make k8s-down` | Create / delete the local Kubernetes cluster with the API deployed |
| `make load-test` | Load-test the API on the cluster for 120 s |
| `make lambda-build` / `make lambda-run` | Build / run the Lambda image locally on port 9000 |
| `make site` / `make site-serve` | Build / serve the static in-browser version on <http://localhost:8000> |
| `make space-deploy` | Deploy to the Hugging Face Space (CI does this; `DRY_RUN=1` previews) |

---

## Tech stack

| Area | Tools |
|---|---|
| Language | Python 3.12, JavaScript (browser version) |
| Data and EDA | pandas, NumPy, matplotlib, seaborn, JupyterLab |
| Models | scikit-learn, XGBoost 3.4, LightGBM, PyTorch (the neural-network comparison) |
| Uncertainty and explanations | Conformalized quantile regression, TreeSHAP |
| Serving | FastAPI, Uvicorn, Pydantic |
| Environment | uv, `pyproject.toml`, `uv.lock` |
| Containers and orchestration | Docker, kind, Kubernetes (HorizontalPodAutoscaler, metrics-server) |
| Serverless | ONNX, ONNX Runtime, AWS Lambda base image and emulator |
| Static hosting | Hugging Face Spaces (static), Hugging Face CLI |
| Quality | pytest, ruff, pip-audit, GitHub Actions |

---

## Security

The demo is public, so the service was hardened even though it stores nothing:

- user input is only ever inserted into the page as text, and a strict
  Content-Security-Policy allows only the page's own script and stylesheet, pinned by
  SHA-256 hash;
- request bodies over 256 KB are refused while they arrive, and request schemas cap
  formula length and batch size;
- the containers run as a non-root user with read-only code and models;
- local commands bind to 127.0.0.1, so other devices on the same network cannot reach
  them;
- the deployment token can write to the one Space only and is readable only by the
  deploy job on `main`;
- dependencies are locked with hashes and audited on every push.

The threat model, the out-of-scope items and how to report a vulnerability are in
[`SECURITY.md`](SECURITY.md).

---

## Future improvements

- **Calibrate the intervals on more data**, using out-of-fold predictions over the whole
  training set, to bring iron-based coverage up to 80%.
- **Add physical descriptors** (crystal structure, from a source such as the Materials
  Project) and pressure as an optional input, for the families the formula describes
  only roughly.
- **Answer "does it superconduct at all?"**, which needs non-superconducting materials as
  negative examples, from another database.
- **Deploy the API itself to a managed cloud service**, for example the Lambda container
  behind a function URL, alongside the static demo.
- **Monitor it in production.** Log each request's material family, warnings and
  prediction, and track how often inputs fall outside the training data (unseen elements,
  unusual chemistries) and how the predictions shift over time: early signs that the
  model is being used on chemistry it never learned.
- **Track experiments in a model registry** such as MLflow once the data changes over
  time. For now, the model ID (derived from the configuration and the data checksum) in
  every API response ties each prediction to the exact training run.
- **Active learning:** suggest which candidates to measure next, where the model is most
  uncertain.

---

## Acknowledgements and license

- **Data:** Kam Hamidieh, *Superconductivity Data*, UCI Machine Learning Repository
  ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)), built from the SuperCon
  database of the National Institute for Materials Science (NIMS), Japan.
- **Course:** [ML Zoomcamp](https://github.com/DataTalksClub/machine-learning-zoomcamp) by
  DataTalks.Club.
- **Methods:** Y. Romano, E. Patterson and E. Candès, *Conformalized Quantile Regression*
  (NeurIPS 2019); S. M. Lundberg et al., *Consistent Individualized Feature Attribution
  for Tree Ensembles* (2018), the TreeSHAP algorithm in XGBoost; L. Grinsztajn, E. Oyallon
  and G. Varoquaux, *Why do tree-based models still outperform deep learning on tabular
  data?* (NeurIPS 2022).
- **Numerics:** the browser version ports fdlibm's logarithm and glibc's `expf` and `logf`.

**License:** code under the [MIT License](LICENSE); data under CC BY 4.0, as above.
