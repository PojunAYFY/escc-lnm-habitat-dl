"""Feature selection in the training cohort.

Variance filter -> z-score -> Mann-Whitney U test (P < 0.05) -> Spearman |rho| > 0.9 (the feature with the larger P value
is removed) -> logistic regression with the LASSO penalty, the penalty being chosen by the log-loss in 10-fold
cross-validation. If `min_keep` is given and fewer features have non-zero coefficients, the penalty is relaxed along the
LASSO path until `min_keep` features are selected.
"""
import warnings
import numpy as np, pandas as pd
from scipy.stats import mannwhitneyu, spearmanr
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings('ignore')
LASSO_CS = np.logspace(-3, 1, 60)            # grid of the inverse penalty C = 1 / lambda


def lasso_fit(X, y, C):
    m = LogisticRegression(penalty='l1', solver='liblinear', C=C, intercept_scaling=100,
                           random_state=42, max_iter=10000)
    return m.fit(X, y)


def selection_chain(X, y, min_keep=None):
    """X: DataFrame of the training cohort, y: labels. Returns (selected features, dict with the count after each step)."""
    info = {'n_input': X.shape[1]}
    X = X.loc[:, X.var() > 0]
    info['n_variance'] = X.shape[1]
    sc = StandardScaler().fit(X)
    Z = pd.DataFrame(sc.transform(X), index=X.index, columns=X.columns)
    p = pd.Series({c: mannwhitneyu(Z.loc[y == 1, c], Z.loc[y == 0, c]).pvalue for c in Z.columns})
    Z = Z.loc[:, p < 0.05]
    info['n_mann_whitney'] = Z.shape[1]
    order = p[Z.columns].sort_values(kind='mergesort').index
    rho = np.abs(spearmanr(Z[order].values).statistic) if len(order) > 2 else \
        np.abs(np.atleast_2d(spearmanr(Z[order].values).statistic))
    rho = np.asarray(rho).reshape(len(order), len(order))
    kept = []
    for i in range(len(order)):
        if all(rho[i, j] <= 0.9 for j in kept):
            kept.append(i)
    Z = Z[order[kept]]
    info['n_spearman'] = Z.shape[1]
    cv = StratifiedKFold(10, shuffle=True, random_state=42)
    lcv = LogisticRegressionCV(Cs=LASSO_CS, cv=cv, penalty='l1', solver='liblinear', scoring='neg_log_loss',
                               intercept_scaling=100, random_state=42, max_iter=10000).fit(Z, y)
    C = float(lcv.C_[0])
    coef = pd.Series(lasso_fit(Z, y, C).coef_[0], index=Z.columns)
    info['C_lambda_min'] = C
    info['n_lasso_lambda_min'] = int((coef != 0).sum())
    if min_keep and info['n_lasso_lambda_min'] < min_keep:
        for C2 in np.logspace(np.log10(C), 1, 2000):
            coef = pd.Series(lasso_fit(Z, y, C2).coef_[0], index=Z.columns)
            if (coef != 0).sum() >= min_keep:
                C = float(C2); break
    sel = coef[coef != 0]
    info['n_selected'] = len(sel)
    info['C_final'] = C
    return list(sel.index), info
