"""Step 8. Grad-CAM maps of the 2.5D network.

    python scripts/08_gradcam_25d.py --cases data/cases.csv --out outputs --weights-25d 25d.pt [--figures CASE_ID ...]

Grad-CAM is computed from the output of the last residual stage, with the logit for lymph node metastasis as the target.
The maps have 7 x 7 cells of about 4.6 mm over the 32-mm field of view. Writes outputs/gradcam_25d.npz (ids, maps of the
seven slices of every patient, slice probabilities). With --figures, the map of the slice with the largest tumor
cross-section is interpolated to the grid of the network input and saved over the CT slice for the given patients, on a
color scale common to them.
"""
import argparse, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from escc_lnm.models import read_cases
from escc_lnm.networks import Net25D, upsample_cam

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--cases', required=True); ap.add_argument('--out', default='outputs')
    ap.add_argument('--weights-25d', required=True); ap.add_argument('--figures', nargs='*', default=[])
    a = ap.parse_args()
    out = Path(a.out); ids = read_cases(a.cases)['case_id'].tolist()
    z = np.load(out / 'dl25d_instances.npz', allow_pickle=True); assert list(z['ids']) == ids
    X = z['X']; n, s = X.shape[:2]; center = list(z['offsets_mm']).index(0)
    net = Net25D(a.weights_25d)
    cam, prob, img = net.gradcam(X.reshape(n * s, *X.shape[2:]))
    cam, prob, img = cam.reshape(n, s, 7, 7), prob.reshape(n, s), img.reshape(n, s, 224, 224)
    np.savez_compressed(out / 'gradcam_25d.npz', ids=np.array(ids), cam=cam, slice_probability=prob, offsets_mm=z['offsets_mm'])
    print('written', out / 'gradcam_25d.npz')
    if a.figures:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        rows = [ids.index(i) for i in a.figures]
        maps = upsample_cam(cam[rows, center]); vmax = float(maps.max())
        for r, m, i in zip(rows, maps, a.figures):
            fig, ax = plt.subplots(figsize=(3, 3))
            ax.imshow(img[r, center], cmap='gray', vmin=0, vmax=1)
            ax.imshow(m, cmap='hot', vmin=0, vmax=vmax, alpha=np.clip(m / vmax, 0, 1) * 0.8)
            ax.set_axis_off(); ax.set_title(f'slice probability {prob[r, center]:.2f}', fontsize=8)
            fig.savefig(out / f'gradcam_25d_{i}.png', dpi=300, bbox_inches='tight'); plt.close(fig)
