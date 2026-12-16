"""Step 7. SHAP values of the five logistic regression models.

    python scripts/07_shap.py --out outputs

Each model is a logistic regression on standardized features, so the SHAP values are computed exactly with the linear
explainer of the shap package, with the training cohort as the background data: phi_j = beta_j * (z_j - mean of z_j in
the training cohort). The values are expressed on the log-odds scale of the reported probability, i.e. multiplied by the
recalibration slope, so that for each patient the base value and the SHAP values sum to the logit of the probability.

Writes outputs/shap_values.csv (long format), outputs/shap_importance.csv (mean absolute SHAP value by cohort, and the
Spearman correlation of the ranking between the training cohort and each validation cohort) and outputs/shap.pkl.
"""
import argparse, pickle, sys
from pathlib import Path
import numpy as np, pandas as pd
import shap
from scipy.special import logit
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from escc_lnm.models import MODELS, COHORTS

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--out', default='outputs')
    a = ap.parse_args(); out = Path(a.out)
    R = pickle.load(open(out / 'results.pkl', 'rb'))
    cases, sel = R['cases'], R['selected']
    g = cases['cohort'].values; tr = g == 'train'
    res, long, imp = {}, [], []
    for k in MODELS:
        f = R['fits'][k]; m, Z = f['model'], f['Z']
        ex = shap.LinearExplainer(m, shap.maskers.Independent(Z[tr], max_samples=int(tr.sum())))
        phi = ex.shap_values(Z)
        assert np.allclose(phi, m.coef_[0] * (Z - Z[tr].mean(0)), atol=1e-10)
        phi = f['a'] * phi
        base = f['a'] * float(np.mean(f['score'][tr])) + f['b']
        assert np.allclose(base + phi.sum(1), logit(f['prob']), atol=1e-8)
        res[k] = dict(features=sel[k], shap=phi, base=base)
        d = pd.DataFrame(phi, columns=sel[k]); d.insert(0, 'case_id', cases['case_id'].values); d.insert(1, 'cohort', g)
        long.append(d.melt(['case_id', 'cohort'], var_name='feature', value_name='shap').assign(model=k))
        t = pd.DataFrame({G: np.abs(phi[g == G]).mean(0) for G in COHORTS}, index=sel[k])
        for G in COHORTS[1:]:
            t[f'rank_correlation_{G}'] = spearmanr(t['train'], t[G]).statistic
        imp.append(t.rename_axis('feature').reset_index().assign(model=k, base_value=base))
    pd.concat(long, ignore_index=True)[['model', 'case_id', 'cohort', 'feature', 'shap']].to_csv(out / 'shap_values.csv', index=False)
    imp = pd.concat(imp, ignore_index=True); imp.to_csv(out / 'shap_importance.csv', index=False)
    pickle.dump(res, open(out / 'shap.pkl', 'wb'))
    print(imp.round(3).to_string(index=False))
