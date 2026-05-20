# GLMnet: Regularized Regression with Cross-Validated Hyperparameter Selection

Lasso, Ridge, and Elastic Net regularization implemented and compared in Python using scikit-learn, with cross-validated λ selection.

**[View Notebook](Assignments/GLMnet.ipynb)** · Part of [Machine-Learning-in-Python](https://github.com/mohassan99/Machine-Learning-in-Python) · UIUC MCS-DS

---

## What this demonstrates

Regularized regression is a foundational technique in healthcare ML — health plan risk models are frequently linear or generalized linear models with regularization, both for interpretability (required for regulatory review) and because high-dimensional claims feature spaces benefit heavily from shrinkage.

### Three regularization methods

**Ridge (L2)** — penalizes sum of squared coefficients. Shrinks all coefficients toward zero but never to exactly zero. Handles multicollinearity well — useful when correlated ICD code groups are all informative.

**Lasso (L1)** — penalizes sum of absolute values of coefficients. Produces sparse solutions: many coefficients shrink to exactly zero. Performs automatic feature selection — useful when most of thousands of ICD/CPT features are irrelevant.

**Elastic Net (L1 + L2)** — combines both penalties, controlled by α (mixing parameter). Handles the Lasso limitation of selecting only one variable from a correlated group — selects the group together (like Ridge) but still produces sparsity (like Lasso). The most practical choice for claims data where ICD codes in the same category are correlated.

### Cross-validation for λ selection

For each regularization method, the regularization strength λ is selected via k-fold cross-validation: fit the model across a grid of λ values, evaluate held-out prediction error for each, select the λ that minimizes CV error. This is the standard model selection pipeline — equivalent to the champion/challenger evaluation in the [AutoML-Pipeline-CloudMP12](https://github.com/mohassan99/AutoML-Pipeline-CloudMP12) project, applied here at the hyperparameter level.

---

## Relevance to healthcare payer ML

| Use case | How regularized regression applies |
|---|---|
| **Risk adjustment / risk scoring** | Lasso on ICD codes for member cost prediction — sparse, interpretable, regulatory-friendly |
| **HEDIS/STARS measure prediction** | Logistic regression with Elastic Net on claims features predicts which members will miss quality measures |
| **Claims-based feature selection** | Lasso identifies the small subset of ICD/CPT codes that actually predict the outcome of interest |
| **Prior auth triage** | Regularized logistic regression on diagnosis history predicts high-cost procedure likelihood |
| **A/B testing / model comparison** | CV-based λ selection is the same cross-validation framework used to compare model variants |

Regularized regression is also the interpretability baseline: for any health plan ML use case, a well-tuned Elastic Net model provides a defensible, auditable alternative to tree-based or neural methods.

---

## Skills demonstrated
`Python` · `scikit-learn` · `Lasso` · `Ridge` · `Elastic Net` · `Cross-Validation` · `Hyperparameter Tuning` · `Feature Selection` · `Regularization` · `Model Validation` · `GLM`

## Course
Applied Machine Learning · University of Illinois Urbana-Champaign · MCS-DS (School of Engineering)
