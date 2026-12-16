"""Step 3. Slice probabilities of the 2.5D network and pooled features of the 3D network.

    python scripts/03_dl_features.py --cases data/cases.csv --out outputs --weights-25d 25d.pt --weights-3d 3d.pt

Writes  outputs/dl25d_slice_probabilities.csv    one row per patient, seven slice probabilities
        outputs/dl3d_features.csv                one row per patient, DL3D_0 ... DL3D_511
        outputs/dl3d_normalization.json          mean and standard deviation of the training cohort used by the 3D network
The network weights are not distributed with this repository.
"""
import argparse, json, sys
from pathlib import Path
import numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from escc_lnm.models import read_cases
from escc_lnm.networks import Net25D, Net3D, norm_3d

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--cases', required=True); ap.add_argument('--out', default='outputs')
    ap.add_argument('--weights-25d', required=True); ap.add_argument('--weights-3d', required=True)
    a = ap.parse_args()
    out = Path(a.out); cases = read_cases(a.cases); ids = cases['case_id'].tolist()

    z = np.load(out / 'dl25d_instances.npz', allow_pickle=True); assert list(z['ids']) == ids
    X = z['X']; n, s = X.shape[:2]
    net = Net25D(a.weights_25d)
    p = net.predict(X.reshape(n * s, *X.shape[2:])).reshape(n, s)
    cols = [f'p_{o:+d}mm' for o in z['offsets_mm']]
    pd.DataFrame(p, index=pd.Index(ids, name='case_id'), columns=cols).to_csv(out / 'dl25d_slice_probabilities.csv')
    print(f'2.5D: {n} patients x {s} slices ({net.dev.type}, {net.mode})')

    z = np.load(out / 'dl3d_cubes.npz', allow_pickle=True); assert list(z['ids']) == ids
    X = z['X']
    mu, sd = norm_3d(X[(cases['cohort'] == 'train').values])
    json.dump({'mean': mu, 'sd': sd}, open(out / 'dl3d_normalization.json', 'w'))
    net = Net3D(a.weights_3d, mu, sd)
    prob, feats = net.run(X)
    f = pd.DataFrame(feats, index=pd.Index(ids, name='case_id'), columns=[f'DL3D_{i}' for i in range(feats.shape[1])])
    f.to_csv(out / 'dl3d_features.csv')
    print(f'3D: {len(f)} patients x {f.shape[1]} features ({net.dev.type}, {net.mode})')
