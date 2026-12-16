"""Image preprocessing shared by the three feature sets, and the inputs of the 2.5D and 3D networks.

The CT and the mask are cropped around the tumor (bounding box plus 40 mm) and resampled to 1 x 1 x 1 mm on an
axis-aligned grid, with B-spline interpolation for the CT and nearest-neighbor interpolation for the mask. Radiomic
features are computed from this image without windowing (habitat.py). For the networks, attenuation is clipped to
-160..240 HU and scaled to 0..1.

  2.5D  seven instances per patient: the axial slice with the largest tumor cross-section and the slices 2, 4 and 8 mm
        above and below it. Each instance has three channels (the slice and the slices 1 mm above and below) and is
        stored as a 64 x 64 mm patch centered on the tumor centroid of the largest slice. The network reads the central
        32 x 32 mm (see networks.py); the wider patch leaves room for augmentation during training.
  3D    a 64-mm cube centered on the tumor centroid, of which the network reads the central 32 mm.

The mask is used only to position the crops; it is not part of either network input.
"""
import numpy as np, SimpleITK as sitk

OFFSETS = [-8, -4, -2, 0, 2, 4, 8]           # mm from the slice with the largest tumor cross-section
PATCH = 64                                   # stored patch / cube side, mm (1-mm voxels)
MARGIN = 40.0                                # mm around the tumor bounding box
HU_MIN, HU_MAX = -160, 240


def read_mask(path):
    """Binary mask: any component and any label above zero."""
    m = sitk.ReadImage(str(path))
    if m.GetNumberOfComponentsPerPixel() > 1:
        arr = sitk.GetArrayFromImage(m).any(-1).astype(np.uint8)
        mm = sitk.GetImageFromArray(arr); mm.CopyInformation(sitk.VectorIndexSelectionCast(m, 0)); m = mm
    return sitk.Cast(m > 0, sitk.sitkUInt8)


def crop_1mm_images(ct_path, mask_path):
    """-> (CT as int16 image in HU, mask as uint8 image), both on the 1-mm grid."""
    ct = sitk.ReadImage(str(ct_path)); m = read_mask(mask_path)
    arr = sitk.GetArrayFromImage(m); zz, yy, xx = np.nonzero(arr)
    cs = np.array([m.TransformIndexToPhysicalPoint((int(x), int(y), int(z)))
                   for z in (zz.min(), zz.max()) for y in (yy.min(), yy.max()) for x in (xx.min(), xx.max())])
    lo = cs.min(0) - MARGIN; hi = cs.max(0) + MARGIN; size = np.ceil(hi - lo).astype(int) + 1
    ref = sitk.Image([int(s) for s in size], sitk.sitkUInt8)
    ref.SetOrigin(tuple(float(v) for v in lo)); ref.SetSpacing((1.0, 1.0, 1.0)); ref.SetDirection((1, 0, 0, 0, 1, 0, 0, 0, 1))
    ct1 = sitk.Resample(ct, ref, sitk.Transform(), sitk.sitkBSpline, -1024.0, sitk.sitkFloat32)
    ct1 = sitk.Cast(sitk.Clamp(ct1, sitk.sitkFloat32, -1024, 3071), sitk.sitkInt16)
    m1 = sitk.Resample(m, ref, sitk.Transform(), sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8)
    return ct1, m1


def crop_1mm(ct_path, mask_path):
    """-> (CT as float32 array in HU, mask as bool array), both on the 1-mm grid, axes (z, y, x)."""
    ct1, m1 = crop_1mm_images(ct_path, mask_path)
    return sitk.GetArrayFromImage(ct1).astype(np.float32), sitk.GetArrayFromImage(m1) > 0


def window(ct):
    return (np.clip(ct, HU_MIN, HU_MAX) - HU_MIN) / (HU_MAX - HU_MIN)


def instances_25d(ct, m):
    """-> (array (7, 3, 64, 64) float16, (z0, cy, cx): index of the largest slice and of the patch center)."""
    z0 = int(np.argmax(m.sum((1, 2)))); yy, xx = np.nonzero(m[z0]); cy, cx = int(round(yy.mean())), int(round(xx.mean()))
    w = window(ct); h = PATCH // 2
    a = np.stack([np.stack([w[z0 + o + d, cy - h:cy + h, cx - h:cx + h] for d in (-1, 0, 1)]) for o in OFFSETS])
    assert a.shape == (len(OFFSETS), 3, PATCH, PATCH), a.shape
    return a.astype(np.float16), (z0, cy, cx)


def cube_3d(ct, m):
    """-> array (64, 64, 64) float16: windowed CT in a 64-mm cube centered on the rounded tumor centroid."""
    c = np.round(np.array(np.nonzero(m)).mean(1)).astype(int); h = PATCH // 2
    ctp = np.pad(ct, [(h, h)] * 3, constant_values=-1024)
    sl = tuple(slice(c[k], c[k] + PATCH) for k in range(3))          # center c -> [c - h, c + h) after padding
    return window(ctp[sl]).astype(np.float16)
