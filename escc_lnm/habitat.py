"""Habitat generation and radiomic feature extraction from a CT volume and a tumor mask.

Steps
  1. The CT and the mask are cropped around the tumor and resampled to 1 x 1 x 1 mm (preprocessing.crop_1mm_images).
  2. Two features are computed for every voxel of the tumor: attenuation (HU) and local entropy in the 3 x 3 x 3
     neighborhood after attenuation between -160 and 240 HU has been quantized into 32 levels. Both are standardized to
     z-scores within the patient.
  3. The voxels are clustered by k-means (k-means++, 10 restarts, seed 42). The habitats are numbered H1 to HK in order of
     increasing mean attenuation.
  4. PyRadiomics features are extracted from each habitat: bin width 25 HU; original image, Laplacian of Gaussian
     (sigma 1, 2 and 3 mm) and wavelet decompositions; all feature classes (1,130 features per habitat).

Requires pyradiomics 3.0.1, SimpleITK, scikit-learn, scipy and threadpoolctl.
"""
import logging
import numpy as np, SimpleITK as sitk
from scipy import ndimage
from sklearn.cluster import KMeans
from sklearn.metrics import calinski_harabasz_score
from threadpoolctl import threadpool_limits

from .preprocessing import crop_1mm_images

SEED, NLEV, K = 42, 32, 3
HU_MIN, HU_MAX = -160, 240
# The order of the feature classes fixes the order of the columns, on which ties in feature selection depend.
FEATURE_CLASSES = ['shape', 'firstorder', 'glcm', 'glrlm', 'glszm', 'gldm', 'ngtdm']


def local_entropy(q, footprint=3):
    k = np.ones((footprint,) * 3, np.float32); n = float(k.sum()); ent = np.zeros(q.shape, np.float32)
    for lev in range(NLEV):
        p = ndimage.convolve((q == lev).astype(np.float32), k, mode='nearest') / n
        with np.errstate(divide='ignore', invalid='ignore'):
            ent -= np.where(p > 0, p * np.log2(p), 0)
    return ent


def voxel_features(ct, m):
    """ct: float32 array on the 1-mm grid, m: bool array. Returns (raw features, z-scored features) of the tumor voxels;
    columns are attenuation and local entropy."""
    zz, yy, xx = np.nonzero(m)
    sl = tuple(slice(max(a.min() - 2, 0), a.max() + 3) for a in (zz, yy, xx))
    q = np.clip(((np.clip(ct[sl], HU_MIN, HU_MAX) - HU_MIN) / (HU_MAX - HU_MIN) * NLEV).astype(int), 0, NLEV - 1)
    ent = np.zeros(ct.shape, np.float32); ent[sl] = local_entropy(q)
    X = np.stack([ct[m], ent[m]], 1)
    return X, (X - X.mean(0)) / (X.std(0) + 1e-6)


def habitats(ct1, m1, k=K):
    """Label image of the habitats (1..k, numbered by increasing mean attenuation) on the 1-mm grid."""
    ct = sitk.GetArrayFromImage(ct1).astype(np.float32); m = sitk.GetArrayFromImage(m1) > 0
    X, Xz = voxel_features(ct, m)
    with threadpool_limits(1):          # multi-threaded k-means is not bit-reproducible
        lab0 = KMeans(k, n_init=10, random_state=SEED).fit_predict(Xz)
    order = np.argsort([X[lab0 == c, 0].mean() for c in range(k)])
    remap = np.empty(k, int); remap[order] = np.arange(1, k + 1)
    h = np.zeros(m.shape, np.uint8); h[m] = remap[lab0]
    him = sitk.GetImageFromArray(h); him.CopyInformation(m1)
    return him


def calinski_harabasz_by_k(ct_path, mask_path, ks=(2, 3, 4, 5)):
    """Calinski-Harabasz index of the k-means solution for each number of clusters, for one patient."""
    ct1, m1 = crop_1mm_images(ct_path, mask_path)
    _, Xz = voxel_features(sitk.GetArrayFromImage(ct1).astype(np.float32), sitk.GetArrayFromImage(m1) > 0)
    out = {}
    with threadpool_limits(1):
        for k in ks:
            out[k] = float(calinski_harabasz_score(Xz, KMeans(k, n_init=10, random_state=SEED).fit_predict(Xz)))
    return out


_EXT = None
def extractor():
    global _EXT
    if _EXT is None:
        from radiomics import featureextractor
        logging.getLogger('radiomics').setLevel(logging.ERROR)
        _EXT = featureextractor.RadiomicsFeatureExtractor(binWidth=25)
        _EXT.disableAllFeatures()
        for c in FEATURE_CLASSES:
            _EXT.enableFeatureClassByName(c)
        _EXT.enableImageTypes(Original={}, LoG={'sigma': [1.0, 2.0, 3.0]}, Wavelet={})
    return _EXT


def extract(ct_path, mask_path, k=K):
    """-> dict of 1,130 x k feature values, prefixed H1_, H2_, ..."""
    ct1, m1 = crop_1mm_images(ct_path, mask_path); him = habitats(ct1, m1, k)
    out = {}
    for h in range(1, k + 1):
        r = extractor().execute(ct1, him, label=h)
        out.update({f'H{h}_{n}': float(v) for n, v in r.items() if not n.startswith('diagnostics')})
    return out
