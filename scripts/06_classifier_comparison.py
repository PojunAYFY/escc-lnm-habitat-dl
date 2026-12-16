"""Step 6. Comparison of logistic regression with a support vector machine, a random forest and XGBoost on the features
selected for each model.

    python scripts/06_classifier_comparison.py --cases data/cases.csv --out outputs [--jobs 8]

  a  Each comparator is tuned by grid search in five-fold cross-validation of the training cohort, refitted on the
     training cohort and evaluated in the three cohorts (comparator_classifiers.csv; DeLong test against logistic
     regression in the validation cohorts).
  b  Nested cross-validation within the training cohort: five outer folds repeated 20 times; standardization and
     hyperparameter tuning inside each outer training fold; fold-wise AUC differences from logistic regression tested with
     the corrected resampled t-test of Nadeau and Bengio (nested_cv_summary.csv, nested_cv_folds.csv).
Feature selection is not repeated within the folds.
"""
import argparse, json, pickle, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GridSearchCV, RepeatedStratifiedKFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from escc_lnm.models import read_cases, feature_table, MODELS, COHORTS, LR_C
from escc_lnm import stats as S

N_REPEATS, N_SPLITS = 20, 5


def comparators(spw, n_jobs):
    return {
        # The SVM is scored with its decision function.
        'SVM': (SVC(kernel='rbf', class_weight='balanced', random_state=42), {'C': [0.01, 0.1, 1], 'gamma': ['scale', 0.01]}),
        'RF': (RandomForestClassifier(n_estimators=500, max_features='sqrt', class_weight='balanced_subsample',
                                      random_state=42, n_jobs=n_jobs), {'max_depth': [2, 3], 'min_samples_leaf': [10, 20]}),
        'XGBoost': (XGBClassifier(learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, min_child_weight=5,
                                  scale_pos_weight=spw, eval_metric='logloss', random_state=42, n_jobs=n_jobs),
                    {'n_estimators': [100, 200], 'max_depth': [1, 2], 'reg_lambda': [5, 10]}),
    }


def _scores(m, Z):
    return m.decision_function(Z) if hasattr(m, 'decision_function') else m.predict_proba(Z)[:, 1]


def one_fold(Xk, y, est, grid, a, b, inner):
    sc = StandardScaler().fit(Xk[a]); Za, Zb = sc.transform(Xk[a]), sc.transform(Xk[b])
    if grid is None:
        m, bp = clone(est).fit(Za, y[a]), None
    else:
        gs = GridSearchCV(clone(est), grid, scoring='roc_auc', cv=inner, n_jobs=1).fit(Za, y[a])
        m, bp = gs.best_estimator_, json.dumps(gs.best_params_)
    s = _scores(m, Zb)
    return roc_auc_score(y[b], s), s, bp


def corrected_t_test(d, n_test, n_train):
    J = len(d); v = d.var(ddof=1)
    if v == 0:
        return np.nan
    t = d.mean() / np.sqrt((1 / J + n_test / n_train) * v)
    return 2 * stats.t.sf(abs(t), J - 1)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--cases', required=True); ap.add_argument('--out', default='outputs'); ap.add_argument('--jobs', type=int, default=8)
    a = ap.parse_args()
    out = Path(a.out); cases = read_cases(a.cases)
    g = cases['cohort'].values; y = cases['label'].values; tr = g == 'train'
    X = pd.concat(feature_table(cases, out), axis=1)
    sel = json.load(open(out / 'selected_features.json'))
    prob = pickle.load(open(out / 'results.pkl', 'rb'))['prob']
    spw = (y[tr] == 0).sum() / (y[tr] == 1).sum()
    cv5 = StratifiedKFold(5, shuffle=True, random_state=42)

    # ---- a: tuned comparators in the three cohorts
    rows = []
    for k in MODELS:
        Z = StandardScaler().fit(X.loc[tr, sel[k]]).transform(X[sel[k]])
        for name, (est, grid) in comparators(spw, a.jobs).items():
            gs = GridSearchCV(est, grid, scoring='roc_auc', cv=cv5, n_jobs=4).fit(Z[tr], y[tr])
            p = gs.best_estimator_.decision_function(Z) if name == 'SVM' else gs.best_estimator_.predict_proba(Z)[:, 1]
            r = {'feature_set': k, 'classifier': name, 'hyperparameters': json.dumps(gs.best_params_), 'cv_auc_train': gs.best_score_}
            for G in COHORTS:
                s = g == G
                r[f'auc_{G}'], r[f'auc_{G}_lo'], r[f'auc_{G}_hi'] = S.auc_ci(y[s], p[s])
                if G != 'train':
                    r[f'p_vs_lr_{G}'] = S.delong_test(y[s], prob[k][s], p[s])[3]
            rows.append(r)
        r = {'feature_set': k, 'classifier': 'LR', 'hyperparameters': json.dumps({'C': LR_C[k]})}
        for G in COHORTS:
            s = g == G
            r[f'auc_{G}'], r[f'auc_{G}_lo'], r[f'auc_{G}_hi'] = S.auc_ci(y[s], prob[k][s])
        rows.append(r)
    T = pd.DataFrame(rows); T.to_csv(out / 'comparator_classifiers.csv', index=False)
    pd.set_option('display.width', 250); pd.set_option('display.max_columns', 30)
    print(T.drop(columns='hyperparameters').round(3).to_string(index=False))

    # ---- b: nested cross-validation within the training cohort
    yt = y[tr]
    splits = list(RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=42).split(np.zeros(len(yt)), yt))
    n_test = len(yt) / N_SPLITS; n_train = len(yt) - n_test
    summary, folds = [], []
    for k in MODELS:
        Xk = X.loc[tr, sel[k]].values
        lr = LogisticRegression(class_weight='balanced', max_iter=10000)
        specs = {'LR (fixed C)': (clone(lr).set_params(C=LR_C[k]), None), 'LR (tuned C)': (lr, {'C': [0.001, 0.01, 0.1, 1, 10]}),
                 **comparators(spw, 1)}
        res = {}
        for name, (est, grid) in specs.items():
            o = Parallel(n_jobs=a.jobs)(delayed(one_fold)(Xk, yt, est, grid, i, j, cv5) for i, j in splits)
            res[name] = np.array([v[0] for v in o])
            folds.append(pd.DataFrame({'feature_set': k, 'classifier': name, 'repeat': np.repeat(np.arange(N_REPEATS), N_SPLITS) + 1,
                                       'fold': np.tile(np.arange(N_SPLITS), N_REPEATS) + 1, 'auc': res[name]}))
        for name, fa in res.items():
            d = fa - res['LR (fixed C)']
            summary.append({'feature_set': k, 'classifier': name, 'n_features': len(sel[k]), 'mean_auc': fa.mean(), 'sd_auc': fa.std(ddof=1),
                            'difference_from_lr': d.mean(), 'p_corrected_t': np.nan if name == 'LR (fixed C)' else corrected_t_test(d, n_test, n_train),
                            'folds_above_lr': np.nan if name == 'LR (fixed C)' else int((d > 0).sum())})
        print(k, 'done', flush=True)
    summary = pd.DataFrame(summary); summary.to_csv(out / 'nested_cv_summary.csv', index=False)
    pd.concat(folds, ignore_index=True).to_csv(out / 'nested_cv_folds.csv', index=False)
    print(summary.round(4).to_string(index=False))
