"""Multiple-instance aggregation of the seven slice probabilities of a patient into 29 features.

  Histo_prob_0.0 ... Histo_prob_0.9   proportion of the slices whose probability falls in each of 10 equal bins
  Histo_pred_1, Histo_pred_0          proportion of the slices with a probability of at least 0.5 and below 0.5
  Tfidf_*                             the same 12 counts weighted by term frequency-inverse document frequency, with the
                                      inverse document frequency fitted in the training cohort
  Slice_prob_mean / max / min / median / std
"""
import numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfTransformer

# Histo_pred_0 equals 1 - Histo_pred_1; Histo_pred_1 is listed first so that it is the one kept by the correlation filter.
TERMS = [f'prob_{k / 10:.1f}' for k in range(10)] + ['pred_1', 'pred_0']


def _counts(p):
    b = np.clip(np.floor(p * 10).astype(int), 0, 9)
    return np.stack([(b == k).sum(1) for k in range(10)] + [(p >= .5).sum(1), (p < .5).sum(1)], 1)


def mil_features(probs, train):
    """probs: DataFrame (patients x 7 slice probabilities); train: boolean array marking the training cohort."""
    p = probs.values.astype(float); c = _counts(p)
    tf = TfidfTransformer().fit(c[np.asarray(train)])
    hist = pd.DataFrame(c / p.shape[1], index=probs.index, columns=[f'Histo_{t}' for t in TERMS])
    tfidf = pd.DataFrame(tf.transform(c).toarray(), index=probs.index, columns=[f'Tfidf_{t}' for t in TERMS])
    st = pd.DataFrame({'Slice_prob_mean': p.mean(1), 'Slice_prob_max': p.max(1), 'Slice_prob_min': p.min(1),
                       'Slice_prob_median': np.median(p, 1), 'Slice_prob_std': p.std(1)}, index=probs.index)
    return pd.concat([hist, tfidf, st], axis=1)
