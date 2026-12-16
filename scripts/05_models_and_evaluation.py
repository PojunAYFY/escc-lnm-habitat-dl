"""Step 5. Fit the five logistic regression models in the training cohort and evaluate them in the three cohorts.

    python scripts/05_models_and_evaluation.py --cases data/cases.csv --out outputs

Writes to outputs/
    model_coefficients.csv     standardized coefficients, intercept, training mean and SD of each selected feature,
                               recalibration slope and intercept
    performance.csv            AUC (DeLong 95% CI) and accuracy, sensitivity, specificity, PPV, NPV (Wilson 95% CI) at the
                               cut-off that maximizes the Youden index in the training cohort
    auc_comparisons.csv        DeLong test for every pair of models in each cohort, with Holm correction
    nri_idi.csv                category-free NRI and IDI of each fusion model over its constituent single models
    calibration.csv            Hosmer-Lemeshow test (10 groups, 8 degrees of freedom), calibration intercept and slope, Brier score
    decision_curves.csv        net benefit at threshold probabilities from 0.01 to 0.60
    predictions.csv            score, probability and classification of every patient
    results.pkl                the fitted models, for steps 6 to 8
"""
import argparse, json, pickle, sys
from pathlib import Path
import numpy as np, pandas as pd
from statsmodels.stats.multitest import multipletests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from escc_lnm.models import read_cases, feature_table, fit_model, MODELS, COHORTS, LR_C
from escc_lnm import stats as S

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--cases', required=True); ap.add_argument('--out', default='outputs')
    a = ap.parse_args()
    out = Path(a.out); cases = read_cases(a.cases)
    g = cases['cohort'].values; y = cases['label'].values; tr = g == 'train'
    X = pd.concat(feature_table(cases, out), axis=1)
    sel = json.load(open(out / 'selected_features.json'))

    fits, prob, score, coefs = {}, {}, {}, []
    for k in MODELS:
        f = fit_model(X[sel[k]], y, tr, LR_C[k]); fits[k] = f; prob[k], score[k] = f['prob'], f['score']
        coefs.append(pd.DataFrame({'model': k, 'feature': sel[k], 'coefficient': f['model'].coef_[0],
                                   'train_mean': f['scaler'].mean_, 'train_sd': f['scaler'].scale_}))
        coefs.append(pd.DataFrame({'model': k, 'feature': ['(intercept)', '(recalibration slope)', '(recalibration intercept)'],
                                   'coefficient': [f['model'].intercept_[0], f['a'], f['b']]}))
    pd.concat(coefs, ignore_index=True).to_csv(out / 'model_coefficients.csv', index=False)

    cut = {k: S.youden_cutoff(y[tr], prob[k][tr]) for k in MODELS}
    perf, calib = [], []
    for k in MODELS:
        for G in COHORTS:
            s = g == G
            auc, lo, hi = S.auc_ci(y[s], prob[k][s])
            tm = S.threshold_metrics(y[s], prob[k][s], cut[k])
            r = {'model': k, 'cohort': G, 'n': int(s.sum()), 'n_positive': int(y[s].sum()),
                 'auc': auc, 'auc_lo': lo, 'auc_hi': hi, 'cutoff': cut[k]}
            for m in ['accuracy', 'sensitivity', 'specificity', 'ppv', 'npv']:
                r[m], r[m + '_lo'], r[m + '_hi'] = tm[m]
            r['f1'] = tm['F1']; r.update({x.lower(): tm[x] for x in ['TP', 'FP', 'TN', 'FN']})
            perf.append(r)
            chi2, dfree, pv = S.hosmer_lemeshow(y[s], prob[k][s])
            citl, slope = S.calibration_int_slope(y[s], prob[k][s])
            calib.append({'model': k, 'cohort': G, 'hl_chi2': chi2, 'hl_df': dfree, 'hl_p': pv,
                          'calibration_intercept': citl, 'calibration_slope': slope,
                          'brier': float(np.mean((prob[k][s] - y[s]) ** 2)),
                          'mean_predicted': float(prob[k][s].mean()), 'observed': float(y[s].mean())})
    perf, calib = pd.DataFrame(perf), pd.DataFrame(calib)
    perf.to_csv(out / 'performance.csv', index=False); calib.to_csv(out / 'calibration.csv', index=False)

    dl = []
    for G in COHORTS:
        s = g == G; rows = []
        for i, k1 in enumerate(MODELS):
            for k2 in MODELS[i + 1:]:
                a1, a2, z, p = S.delong_test(y[s], prob[k1][s], prob[k2][s])
                rows.append({'cohort': G, 'model_a': k1, 'model_b': k2, 'auc_a': a1, 'auc_b': a2, 'difference': a1 - a2, 'z': z, 'p': p})
        rows = pd.DataFrame(rows); rows['p_holm'] = multipletests(rows['p'], method='holm')[1]; dl.append(rows)
    pd.concat(dl, ignore_index=True).to_csv(out / 'auc_comparisons.csv', index=False)

    ri = []
    for new, olds in [('fusion_habitat_25d', ['habitat', 'dl25d']), ('fusion_habitat_3d', ['habitat', 'dl3d'])]:
        for old in olds:
            for G in COHORTS:
                s = g == G
                ri.append({'cohort': G, 'new_model': new, 'reference_model': old, **S.nri_idi(y[s], prob[old][s], prob[new][s])})
    pd.DataFrame(ri).to_csv(out / 'nri_idi.csv', index=False)

    TH = np.round(np.arange(0.01, 0.61, 0.01), 2); dca = []
    for G in COHORTS:
        s = g == G
        d = pd.DataFrame({'cohort': G, 'threshold': TH, 'treat_all': S.net_benefit_all(y[s], TH), 'treat_none': 0.0})
        for k in MODELS:
            d[k] = S.net_benefit(y[s], prob[k][s], TH)
        dca.append(d)
    pd.concat(dca, ignore_index=True).to_csv(out / 'decision_curves.csv', index=False)

    pred = cases[['case_id', 'cohort', 'label']].copy()
    for k in MODELS:
        pred[f'{k}_score'] = score[k]; pred[f'{k}_probability'] = prob[k]; pred[f'{k}_positive'] = (prob[k] >= cut[k]).astype(int)
    pred.to_csv(out / 'predictions.csv', index=False)
    pickle.dump(dict(cases=cases, selected=sel, fits=fits, prob=prob, score=score, cutoff=cut), open(out / 'results.pkl', 'wb'))

    pd.set_option('display.width', 250); pd.set_option('display.max_columns', 30)
    print(perf[['model', 'cohort', 'auc', 'auc_lo', 'auc_hi', 'cutoff', 'accuracy', 'sensitivity', 'specificity', 'ppv', 'npv']].round(3).to_string(index=False))
    print(calib.round(3).to_string(index=False))
