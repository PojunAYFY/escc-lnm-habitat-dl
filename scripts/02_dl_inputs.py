"""Step 2. Inputs of the 2.5D and 3D networks for every patient.

    python scripts/02_dl_inputs.py --cases data/cases.csv --out outputs [--workers 8]

Writes  outputs/dl25d_instances.npz     ids, X (n, 7, 3, 64, 64), offsets_mm, position of the largest slice
        outputs/dl3d_cubes.npz          ids, X (n, 64, 64, 64)
"""
import argparse, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from escc_lnm import preprocessing as pp
from escc_lnm.models import read_cases


def _one(a):
    ct, m = pp.crop_1mm(*a)
    inst, pos = pp.instances_25d(ct, m)
    return inst, pos, pp.cube_3d(ct, m)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--cases', required=True); ap.add_argument('--out', default='outputs')
    ap.add_argument('--workers', type=int, default=8)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    cases = read_cases(a.cases)
    with Pool(a.workers) as pool:
        res = pool.map(_one, list(zip(cases['ct'], cases['mask'])), chunksize=1)
    ids = cases['case_id'].values
    np.savez_compressed(out / 'dl25d_instances.npz', ids=ids, X=np.stack([r[0] for r in res]),
                        position=np.array([r[1] for r in res]), offsets_mm=np.array(pp.OFFSETS))
    np.savez_compressed(out / 'dl3d_cubes.npz', ids=ids, X=np.stack([r[2] for r in res]))
    print('written', out / 'dl25d_instances.npz', 'and', out / 'dl3d_cubes.npz', '|', len(res), 'patients')
