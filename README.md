# Predicting Concrete Compressive Strength

**A non-linear problem, solved within the linear regression framework.**

Term project for **END3975 Artificial Intelligence and Expert Systems**, Department of Industrial Engineering, Yıldız Technical University (Fall 2026), Group GR3.

**Team (Group GR3):** Altay Erdal · Ömer Malik Sönmez · Osman Çetin · Elif Ulusoy

📊 **Presentation:** [presentation/Concrete_Strength_GR3_presentation.pdf](presentation/Concrete_Strength_GR3_presentation.pdf)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/maliksonmez/concrete-strength-prediction/blob/main/notebooks/concrete_strength_prediction.ipynb)

---

## The problem

Compressive strength is the key quality measure of concrete. It is measured by crushing a specimen in a lab press, usually **28 days** after casting, which is slow and costly. The goal of this project is to **predict compressive strength (MPa) from the mixture recipe and the age of the concrete**, so that a recipe can be checked before it is poured.

The problem statement describes strength as *"a highly nonlinear function of age and ingredients."* The project shows how far the **linear regression family** can go on such a problem. "Linear" refers to the coefficients, not the inputs. With a log transform and polynomial and interaction terms, the model can follow curves and interactions while remaining linear in its coefficients, so OLS, Ridge and Lasso still apply.

**Scope:** by design, only methods covered in Weeks 1–9 of the course are used: linear regression, statistical tests, feature engineering, polynomial terms, Ridge/Lasso and cross-validation.

## Data

`data/GR3_Prediction.xlsx`: 1,030 concrete mixtures. Each row has 8 inputs and 1 target:

| Input | Unit | Role |
|---|---|---|
| cement | kg/m³ | main binder |
| blast furnace slag, fly ash | kg/m³ | by-products that replace part of the cement |
| water | kg/m³ | needed for hardening; excess weakens concrete |
| superplasticizer | kg/m³ | admixture that reduces the water needed |
| coarse aggregate, fine aggregate | kg/m³ | gravel and sand |
| age | days (1–365) | time from casting to testing |
| **compressive strength** | **MPa** | **target** |

The file was provided by the course instructor. It is based on the *Concrete Compressive Strength* dataset by I-Cheng Yeh (UCI Machine Learning Repository, CC BY 4.0). The course version contains a few deliberate data-quality issues (missing cells, duplicate rows), which are handled in Stage 1.

## Results

All model selection used **5-fold cross-validation on the training set only**. The locked test set (20%) was used **once**, at the very end.

| Model | CV R² | CV RMSE (MPa) |
|---|---|---|
| Mean baseline | −0.01 | 16.0 |
| OLS, 8 raw features | 0.59 | 10.2 |
| OLS + log(age) | 0.81 | 7.0 |
| OLS + log(age) + log(age)² + w/c ratio | 0.81 | 6.9 |
| OLS, polynomial degree 2 | 0.87 | 5.7 |
| OLS, polynomial degree 3 (overfits) | 0.79 | 7.1 |
| **Ridge, polynomial degree 3, λ = 0.1 (selected)** | **0.895** | **5.1** |

**Final test set (201 unseen mixtures): R² = 0.902, RMSE = 5.40 MPa, MAE = 3.75 MPa.** 74% of the predictions are within ±5 MPa and 95% within ±10 MPa. Compared with plain OLS, the error is cut in half.

![Model progression](figures/06_model_progression.png)

## Approach

### Stage 1: Data preparation and EDA
- Removed 25 exact duplicate rows **before** the split, so that no copy of a row can sit in both the training and test sets (data leakage).
- Split 80/20 **first** (804 / 201 rows, `random_state=42`) and locked the test set.
- Explored the data on the **training set only**.
- Zeros (an ingredient that was not used) are kept as real values.
- Filled the 5 missing cells with the training median, because age is highly skewed (mean ≈ 45 days, median 28).
- Kept outliers such as 365-day tests: they are genuine measurements.
- Median imputation and standardization are inside a scikit-learn `Pipeline`, fitted on training folds only.

![Age vs strength](figures/01_age_vs_strength.png)

The key finding: strength rises quickly in the first weeks and then levels off. On a log scale the relationship is almost linear (correlation 0.35 → 0.57).

### Stage 2: Baselines and diagnosis
- Mean baseline and multiple linear regression (OLS) with t-tests, R² / adjusted R², confidence and prediction intervals, and VIF.
- LINE assumption checks: Durbin–Watson, Shapiro–Wilk and Breusch–Pagan tests, residual plots, and a learning curve.
- **Diagnosis: underfitting (high bias).** The residuals against age form an inverted U, and training and validation errors converge at about 10 MPa.

![OLS residuals vs age](figures/02_ols_residuals_vs_age.png)

### Stage 3: Improvement
1. **Feature engineering:** log(age) gives the largest single gain. A square-root transform was tested and is clearly weaker. log(age)² and the water/cement ratio (Abrams' law) add small gains.
2. **Polynomial and interaction terms:** degree 2 reduces bias. Plain degree 3 (219 terms) overfits: training R² is 0.96 while CV R² is 0.79.
3. **Regularization:** Ridge and Lasso, with λ chosen by 5-fold CV through `GridSearchCV`. Ridge brings degree 3 to the best CV score. Lasso is practically tied and keeps 97 of the 219 terms.
4. A log-transformed target was tested and rejected: it gave a lower CV score.

| Bias–variance trade-off | Choosing λ by cross-validation |
|---|---|
| ![Degree](figures/04_polynomial_degree_bias_variance.png) | ![Lambda](figures/05_ridge_lambda_curve.png) |

### Stage 4: Final test and interpretation
- One-time evaluation on the locked test set. The test scores agree with the CV scores, so the model generalizes.
- "What-if" analysis:
  - Predicted strength follows the known strength-gain curve over time.
  - The cement × age interaction is visible: the curves for different cement levels are not parallel.
  - Higher water/cement ratios give lower strength.
- Lesson learned: the ingredients are linked, because a cubic metre of concrete has a roughly fixed total mass. Changing one ingredient alone can therefore create unrealistic mixtures. The model is reliable only for realistic mixtures similar to the training data.

| Test set: actual vs. predicted | What the model learned |
|---|---|
| ![Test](figures/07_test_actual_vs_predicted.png) | ![Learned](figures/08_what_the_model_learned.png) |

## Limitations
- Prediction errors are somewhat larger for high-strength concrete (unequal variance).
- The selected model has 219 shrunken coefficients and cannot be interpreted term by term. If interpretability mattered most, degree-2 OLS (CV R² ≈ 0.87) would be a reasonable alternative.
- There are few specimens older than 100 days.
- The model should not be used outside the range of realistic mixtures.

## Repository structure

```
├── data/
│   └── GR3_Prediction.xlsx                    # dataset (Info sheet + data sheet)
├── notebooks/
│   └── concrete_strength_prediction.ipynb     # full analysis, Stages 1–4, with outputs
├── figures/                                   # key figures used in this README and in the presentation
├── presentation/
│   └── Concrete_Strength_GR3_presentation.pdf # final presentation slides (15 slides)
├── requirements.txt
├── LICENSE
└── README.md
```

## How to run

**Google Colab:** click the badge at the top and select *Runtime → Run all*. The notebook downloads the dataset from this repository if the file is not present.

**Locally:**
```bash
git clone https://github.com/maliksonmez/concrete-strength-prediction.git
cd concrete-strength-prediction
pip install -r requirements.txt
jupyter notebook notebooks/concrete_strength_prediction.ipynb
```

A full run takes about 3 minutes, because several hundred cross-validated models are fitted. All results are reproducible with `random_state=42`.

## Reference
Yeh, I-C. (1998). *Modeling of strength of high-performance concrete using artificial neural networks.* Cement and Concrete Research, 28(12), 1797–1808. Dataset: UCI Machine Learning Repository, *Concrete Compressive Strength*.

## License
The code in this repository is released under the [MIT License](LICENSE). The dataset is not covered by this license: it is based on the UCI *Concrete Compressive Strength* dataset (CC BY 4.0); see [Data](#data).
