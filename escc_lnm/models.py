"""Case table, feature tables and the five logistic regression models."""
from pathlib import Path
import numpy as np, pandas as pd
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .mil import mil_features

COHORTS = ['train', 'internal', 'external']
MODELS = ['habitat', 'dl25d', 'dl3d', 'fusion_habitat_25d', 'fusion_habitat_3d']
MODEL_NAMES = {'habitat': 'Habitat radiomics model', 'dl25d': '2.5D deep learning model', 'dl3d': '3D deep learning model',
               'fusion_habitat_25d': 'Habitat-2.5D fusion model', 'fusion_habitat_3d': 'Habitat-3D fusion model'}
# Inverse regularization strength of each model. It was chosen between 0.01 and 10 by the AUC of out-of-fold predictions
# in five-fold cross-validation of the training cohort in which network training, feature extraction and feature selection
# were repeated in each fold. That procedure requires the training code and is not part of this repository.
LR_C = {'habitat': 0.01, 'dl25d': 10, 'dl3d': 0.01, 'fusion_habitat_25d': 0.01, 'fusion_habitat_3d': 0.01}
HABITAT_MIN_FEATURES = 10


def read_cases(path):
    """cases.csv: case_id, cohort (train / internal / external), label (1 = lymph node metastasis), ct, mask.
    Paths may be absolute or relative to the folder of the file."""
    path = Path(path)
    c = pd.read_csv(path, dtype={'case_id': str})
    missing = {'case_id', 'cohort', 'label'} - set(c.columns)
    assert not missing, f'missing columns in {path}: {sorted(missing)}'
    assert c['case_id'].is_unique and set(c['cohort']) <= set(COHORTS), 'case_id must be unique; cohort must be train / internal / external'
    for col in ('ct', 'mask'):
        if col in c:
            c[col] = [str(p if Path(p).is_absolute() else (path.parent / p)) for p in c[col]]
    c['label'] = c['label'].astype(int)
    return c


def feature_table(cases, out):
    """All candidate features of all patients, in the order of the case table: 3,390 habitat radiomic features,
    29 multiple-instance features of the 2.5D network and the pooled features of the 3D network."""
    out = Path(out); ids = cases['case_id'].tolist(); tr = (cases['cohort'] == 'train').values
    H = pd.read_csv(out / 'habitat_radiomics.csv', dtype={'case_id': str}).set_index('case_id').loc[ids].astype(float)
    P = pd.read_csv(out / 'dl25d_slice_probabilities.csv', dtype={'case_id': str}).set_index('case_id').loc[ids]
    M = mil_features(P, tr)
    D = pd.read_csv(out / 'dl3d_features.csv', dtype={'case_id': str}).set_index('case_id').loc[ids].astype(float)
    D = D.loc[:, (D[tr] == 0).mean() <= 0.5]          # drop features equal to zero in more than half of the training cohort
    return H, M, D


def fit_model(X, y, train, C):
    """Logistic regression with an L2 penalty and balanced class weights on features standardized in the training cohort.

    The decision score s of the class-weighted model is not on the scale of the observed prevalence. It is mapped to the
    reported probability by a logistic recalibration, P = expit(a * s + b), with a and b fitted to out-of-fold scores of
    five-fold cross-validation in the training cohort.

    X: DataFrame (all patients x selected features), y: labels, train: boolean array.
    """
    X = X.values if hasattr(X, 'values') else np.asarray(X)
    lr = LogisticRegression(C=C, class_weight='balanced', max_iter=10000)
    scaler = StandardScaler().fit(X[train])
    Z = scaler.transform(X)
    model = LogisticRegression(C=C, class_weight='balanced', max_iter=10000).fit(Z[train], y[train])
    score = model.decision_function(Z)
    cv = StratifiedKFold(5, shuffle=True, random_state=42)
    oof = cross_val_predict(make_pipeline(StandardScaler(), lr), X[train], y[train], cv=cv, method='decision_function')
    rc = LogisticRegression(C=1e10, max_iter=10000).fit(oof.reshape(-1, 1), y[train])
    a, b = float(rc.coef_[0, 0]), float(rc.intercept_[0])
    return dict(scaler=scaler, model=model, Z=Z, score=score, a=a, b=b, prob=expit(a * score + b))
