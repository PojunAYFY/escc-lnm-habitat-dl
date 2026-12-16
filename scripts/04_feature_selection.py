"""Step 4. Feature selection in the training cohort for the five models.

    python scripts/04_feature_selection.py --cases data/cases.csv --out outputs

The three single models are selected from their own candidate features. For each fusion model, the features selected for
the habitat model are pooled with those selected for the 2.5D or the 3D model, and the pooled set passes through the same
steps. Writes outputs/selected_features.json and outputs/feature_selection_counts.csv.
"""
import argparse, json, sys
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from escc_lnm.models import read_cases, feature_table, HABITAT_MIN_FEATURES
from escc_lnm.selection import selection_chain

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--cases', required=True); ap.add_argument('--out', default='outputs')
    a = ap.parse_args()
    out = Path(a.out); cases = read_cases(a.cases)
    tr = (cases['cohort'] == 'train').values; y = cases['label'].values[tr]
    H, M, D = [t[tr] for t in feature_table(cases, out)]
    sel, info = {}, {}
    sel['habitat'], info['habitat'] = selection_chain(H, y, min_keep=HABITAT_MIN_FEATURES)
    sel['dl25d'], info['dl25d'] = selection_chain(M, y)
    sel['dl3d'], info['dl3d'] = selection_chain(D, y)
    sel['fusion_habitat_25d'], info['fusion_habitat_25d'] = selection_chain(pd.concat([H[sel['habitat']], M[sel['dl25d']]], axis=1), y)
    sel['fusion_habitat_3d'], info['fusion_habitat_3d'] = selection_chain(pd.concat([H[sel['habitat']], D[sel['dl3d']]], axis=1), y)
    json.dump(sel, open(out / 'selected_features.json', 'w'), indent=1)
    t = pd.DataFrame(info).T.rename_axis('model'); t.to_csv(out / 'feature_selection_counts.csv')
    pd.set_option('display.width', 200)
    print(t.to_string())
    for k, f in sel.items():
        print(k, f)
