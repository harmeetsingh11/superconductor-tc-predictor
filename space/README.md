---
title: Superconductor Tc Predictor
emoji: 🧊
colorFrom: blue
colorTo: gray
sdk: static
app_file: index.html
license: mit
short_description: Critical temperature of a superconductor from its formula
pinned: true
---

# Superconductor critical temperature predictor

Type a chemical formula such as `YBa2Cu3O7` and get its predicted superconducting critical
temperature (Tc), a calibrated 80% prediction interval, the probability that liquid
nitrogen (77 K) is cold enough, and the features that drove the estimate.

**The models run entirely in your browser.** The first visit downloads about 4 MB (the
three tree models and a small script); after that, every prediction is computed on your
device, and the formulas you type never leave it.

**Source code, tests and full documentation:**
[github.com/harmeetsingh11/superconductor-tc-predictor](https://github.com/harmeetsingh11/superconductor-tc-predictor).
This Space is rebuilt and redeployed automatically after every change that passes CI.

## Same answers as the API

The repository also serves these models as a JSON API (FastAPI) in a Docker image, on
Kubernetes and as an AWS Lambda function. This page computes the same features, tree
predictions and SHAP explanations in JavaScript, and on every CI run a test checks that it
returns exactly the API's answers for all 15,144 training materials, including the same
error messages for formulas it cannot read.

## Model card

**Models.** Three XGBoost models on 98 composition features (element fractions plus
summaries such as mean atomic number and mixing entropy): a Tc regressor, a quantile model
for the interval (10% and 90% quantiles, calibrated per material family with conformalized
quantile regression), and a classifier for Tc ≥ 77 K. Explanations are exact TreeSHAP
contributions of the regressor.

**Data.** The UCI Superconductivity dataset (Hamidieh, 2018; compiled from the NIMS
SuperCon database), CC BY 4.0. After removing 23 erroneous records and merging repeated
reports of the same composition: 15,144 materials, 17.6% of them above 77 K.

**Evaluation** on a held-out test set of 3,029 materials:

| | Result |
|---|---|
| Tc error (RMSE / MAE) | 9.1 K / 5.1 K, R² = 0.93 |
| Error by family (RMSE) | cuprates 12.2 K, iron-based 6.8 K, others 4.0 K |
| Above 77 K (ROC AUC / PR AUC) | 0.986 / 0.937; F1 0.85 at the chosen threshold |
| 80% interval coverage | 81% overall; about 74% for iron-based materials |

For scale: repeated measurements of the same material in the data disagree by about 7 K
(RMS), so part of the remaining error is noise in the labels themselves.

**Intended use.** Ranking and screening candidate compositions, and teaching. Not a
substitute for measurement.

**Limitations.**
- Every training material is a superconductor, so the model estimates how high Tc would be,
  not *whether* a compound superconducts.
- It sees only the chemical formula: no crystal structure, pressure or processing, so
  polymorphs and high-pressure phases are out of scope.
- Elements never seen in training trigger a warning; such predictions are extrapolations.
- Interval coverage is below target for iron-based materials, the smallest family.

**License.** Code MIT; data CC BY 4.0 (Hamidieh, K. (2018). A data-driven statistical model
for predicting the critical temperature of a superconductor. *Computational Materials
Science* 154, 346–354).
