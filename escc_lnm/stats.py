"""Statistics used for model evaluation: DeLong AUC CI / paired test, Wilson CI, Hosmer–Lemeshow,
calibration intercept/slope, NRI (category-free) / IDI, decision-curve net benefit."""
import numpy as np, pandas as pd
from scipy import stats
import statsmodels.api as sm


# ---------- DeLong (Sun & Xu 2014 fast algorithm) ----------
def _midrank(x):
    J = np.argsort(x); Z = x[J]; N = len(x); T = np.zeros(N); i = 0
    while i < N:
        j = i
        while j < N and Z[j] == Z[i]:
            j += 1
        T[i:j] = 0.5 * (i + j - 1) + 1
        i = j
    out = np.empty(N); out[J] = T
    return out


def _fast_delong(preds, y):
    """preds: (k, n) scores; y: 0/1. Returns aucs (k,), covariance (k,k)."""
    y = np.asarray(y).astype(int)
    pos, neg = preds[:, y == 1], preds[:, y == 0]
    m, n = pos.shape[1], neg.shape[1]
    k = preds.shape[0]
    tx = np.array([_midrank(pos[r]) for r in range(k)])
    ty = np.array([_midrank(neg[r]) for r in range(k)])
    tz = np.array([_midrank(np.concatenate([pos[r], neg[r]])) for r in range(k)])
    aucs = tz[:, :m].sum(1) / m / n - (m + 1.0) / 2.0 / n
    v01 = (tz[:, :m] - tx) / n
    v10 = 1.0 - (tz[:, m:] - ty) / m
    sx = np.atleast_2d(np.cov(v01)); sy = np.atleast_2d(np.cov(v10))
    return aucs, sx / m + sy / n


def auc_ci(y, p, alpha=0.05):
    aucs, cov = _fast_delong(np.atleast_2d(p), y)
    a, se = aucs[0], np.sqrt(cov[0, 0])
    z = stats.norm.ppf(1 - alpha / 2)
    return a, max(0, a - z * se), min(1, a + z * se)


def delong_test(y, p1, p2):
    aucs, cov = _fast_delong(np.vstack([p1, p2]), y)
    d = aucs[0] - aucs[1]
    var = cov[0, 0] + cov[1, 1] - 2 * cov[0, 1]
    z = d / np.sqrt(var) if var > 0 else 0.0
    return aucs[0], aucs[1], z, 2 * stats.norm.sf(abs(z))


# ---------- threshold metrics ----------
def wilson(k, n, alpha=0.05):
    if n == 0:
        return np.nan, np.nan, np.nan
    z = stats.norm.ppf(1 - alpha / 2); ph = k / n
    den = 1 + z ** 2 / n
    c = (ph + z ** 2 / (2 * n)) / den
    h = z * np.sqrt(ph * (1 - ph) / n + z ** 2 / (4 * n ** 2)) / den
    return ph, max(0, c - h), min(1, c + h)


def youden_cutoff(y, p):
    from sklearn.metrics import roc_curve
    fpr, tpr, thr = roc_curve(y, p)
    j = np.argmax(tpr - fpr)
    return float(thr[j])


def threshold_metrics(y, p, cut):
    y = np.asarray(y); pr = (np.asarray(p) >= cut).astype(int)
    tp = int(((pr == 1) & (y == 1)).sum()); tn = int(((pr == 0) & (y == 0)).sum())
    fp = int(((pr == 1) & (y == 0)).sum()); fn = int(((pr == 0) & (y == 1)).sum())
    out = {'TP': tp, 'FP': fp, 'TN': tn, 'FN': fn}
    for name, k, n in [('accuracy', tp + tn, len(y)), ('sensitivity', tp, tp + fn), ('specificity', tn, tn + fp),
                       ('ppv', tp, tp + fp), ('npv', tn, tn + fn)]:
        out[name] = wilson(k, n)
    out['F1'] = 2 * tp / (2 * tp + fp + fn) if tp else 0.0
    return out


# ---------- calibration ----------
def hosmer_lemeshow(y, p, g=10):
    d = pd.DataFrame({'y': y, 'p': p})
    d['grp'] = pd.qcut(d['p'].rank(method='first'), g, labels=False)
    t = d.groupby('grp').agg(obs=('y', 'sum'), exp=('p', 'sum'), n=('y', 'size'))
    chi2 = (((t.obs - t.exp) ** 2) / (t.exp * (1 - t.exp / t.n))).sum()
    df = g - 2
    return float(chi2), df, float(stats.chi2.sf(chi2, df))


def calibration_int_slope(y, p):
    lp = np.log(np.clip(p, 1e-8, 1 - 1e-8) / (1 - np.clip(p, 1e-8, 1 - 1e-8)))
    slope = sm.GLM(y, sm.add_constant(lp), family=sm.families.Binomial()).fit()
    citl = sm.GLM(y, np.ones((len(y), 1)), family=sm.families.Binomial(), offset=lp).fit()
    return float(citl.params[0]), float(slope.params[1])


# ---------- reclassification ----------
def nri_idi(y, p_old, p_new):
    y = np.asarray(y).astype(bool)
    up, down = p_new > p_old, p_new < p_old
    ne, nn = y.sum(), (~y).sum()
    pu_e, pd_e = up[y].mean(), down[y].mean()
    pu_n, pd_n = up[~y].mean(), down[~y].mean()
    nri_e, nri_n = pu_e - pd_e, pd_n - pu_n
    nri = nri_e + nri_n
    se_nri = np.sqrt((pu_e + pd_e - (pu_e - pd_e) ** 2) / ne + (pu_n + pd_n - (pu_n - pd_n) ** 2) / nn)
    d = p_new - p_old
    idi = d[y].mean() - d[~y].mean()
    se_idi = np.sqrt(d[y].var(ddof=1) / ne + d[~y].var(ddof=1) / nn)
    z1, z2 = nri / se_nri, idi / se_idi
    return dict(NRI=nri, NRI_lo=nri - 1.96 * se_nri, NRI_hi=nri + 1.96 * se_nri, NRI_P=2 * stats.norm.sf(abs(z1)),
                NRI_events=nri_e, NRI_nonevents=nri_n,
                IDI=idi, IDI_lo=idi - 1.96 * se_idi, IDI_hi=idi + 1.96 * se_idi, IDI_P=2 * stats.norm.sf(abs(z2)))


# ---------- decision curve ----------
def net_benefit(y, p, thresholds):
    y = np.asarray(y); n = len(y); out = []
    for t in thresholds:
        pr = p >= t
        tp = (pr & (y == 1)).sum(); fp = (pr & (y == 0)).sum()
        out.append(tp / n - fp / n * t / (1 - t))
    return np.array(out)


def net_benefit_all(y, thresholds):
    prev = np.mean(y)
    return np.array([prev - (1 - prev) * t / (1 - t) for t in thresholds])
