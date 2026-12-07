# GLMnet: Regularized Regression with Cross-Validated Penalty Selection

Ridge, Lasso and Elastic Net regression fit with the `glmnet` library in Python, with the penalty strength (λ) chosen by 10-fold cross-validation.

**[View Notebook](GLMnet.ipynb)** · Part of [Machine-Learning-in-Python](https://github.com/mohassan99/Machine-Learning-in-Python)

Notebook outputs are cleared and the datasets are not included.

---

## Problem 1: predicting where music comes from

Predicts latitude and longitude of a track's origin from 116 audio features (UCI Geographical Original of Music data), treating the two targets separately.

- **Outlier removal** with Local Outlier Factor before an 80/20 train/test split.
- **Baseline:** unregularized linear regression (glmnet at λ = 0), with residual plots and train/test R² and MSE.
- **Box-Cox transform** of the targets: λ estimated on training labels, model fit in the transformed space, predictions inverse-transformed. The inverse transform is written by hand.
- **Ridge (α = 0), Lasso (α = 1) and Elastic Net (α = 0.25, 0.5, 0.75):** 10-fold cross-validation over 100 λ values, predicting at the λ with minimum CV mean squared error. The notebook compares how many coefficients each model keeps as α moves from ridge to lasso.

## Problem 2: credit card default

Elastic Net logistic regression on the UCI Taiwan credit card default data (23 features), with α from 0 to 1, 10-fold cross-validation on misclassification error, and class predictions at the λ with minimum CV error.

---

## Skills demonstrated
`Python` · `glmnet` · `Ridge` · `Lasso` · `Elastic Net` · `Logistic Regression` · `Cross-Validation` · `Box-Cox` · `Outlier Detection`
