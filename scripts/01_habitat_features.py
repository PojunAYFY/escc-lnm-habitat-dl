"""Step 1. Habitat generation and radiomic feature extraction for every patient.

    python scripts/01_habitat_features.py --cases data/cases.csv --out outputs [--workers 8] [--select-k]

Writes  outputs/habitat_radiomics.csv            one row per patient, 3,390 features (H1_, H2_, H3_)
With --select-k, the number of clusters is first examined in the training cohort: the Calinski-Harabasz index is computed
for K = 2..5 in each patient, and the K with the highest index in most patients is reported
(outputs/habitat_k_selection.csv). The study used K = 3; pass --k to use another value.
"""
import argparse, sys
from multiprocessing import Pool
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from escc_lnm import habitat
from escc_lnm.models import read_cases


def _features(a):
    return habitat.extract(*a)


def _ch(a):
    return habitat.calinski_harabasz_by_k(*a)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--cases', required=True); ap.add_argument('--out', default='outputs')
    ap.add_argument('--workers', type=int, default=8); ap.add_argument('--k', type=int, default=habitat.K)
    ap.add_argument('--select-k', action='store_true')
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    cases = read_cases(a.cases)
    with Pool(a.workers) as pool:
        if a.select_k:
            tr = cases[cases['cohort'] == 'train']
            ch = pd.DataFrame(pool.map(_ch, list(zip(tr['ct'], tr['mask'])), chunksize=2), index=tr['case_id'])
            ch.rename_axis('case_id').to_csv(out / 'habitat_k_selection.csv')
            votes = ch.idxmax(1).value_counts().reindex(ch.columns).fillna(0).astype(int)
            print('patients in whom each K had the highest Calinski-Harabasz index:', votes.to_dict(), '| chosen K:', int(votes.idxmax()))
            print('mean index:', ch.mean().round(1).to_dict())
        res = pool.map(_features, [(c, m, a.k) for c, m in zip(cases['ct'], cases['mask'])], chunksize=1)
    pd.DataFrame(res, index=cases['case_id']).rename_axis('case_id').to_csv(out / 'habitat_radiomics.csv')
    print('written', out / 'habitat_radiomics.csv', '|', len(res), 'patients,', len(res[0]), 'features')
