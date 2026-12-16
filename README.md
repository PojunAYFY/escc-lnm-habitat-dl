# CT-based habitat radiomics and deep learning for predicting lymph node metastasis in T1 esophageal squamous cell carcinoma

Code accompanying the study *CT-based habitat radiomics and deep learning for predicting lymph node metastasis in T1
esophageal squamous cell carcinoma: a multicenter study*.

The repository contains the analysis pipeline of the study: image preprocessing, habitat generation and radiomic
feature extraction, feature extraction with the 2.5D and 3D networks, feature selection, model construction, model
evaluation, comparison of classifiers, and model interpretation.

Not included: patient data, the trained network weights, and the scripts used to train the two networks. Steps 3 and 8
therefore require network weights supplied by the user.

## Overview

| Step | Script | What it does | Main output |
|---|---|---|---|
| 1 | `scripts/01_habitat_features.py` | Habitat generation (k-means on attenuation and local entropy) and PyRadiomics features of each habitat | `habitat_radiomics.csv` |
| 2 | `scripts/02_dl_inputs.py` | Seven-slice 2.5D instances and the 3D cube of each patient | `dl25d_instances.npz`, `dl3d_cubes.npz` |
| 3 | `scripts/03_dl_features.py` | Slice probabilities of the 2.5D network; pooled features of the 3D network | `dl25d_slice_probabilities.csv`, `dl3d_features.csv` |
| 4 | `scripts/04_feature_selection.py` | Feature selection in the training cohort for the five models | `selected_features.json` |
| 5 | `scripts/05_models_and_evaluation.py` | Logistic regression models; discrimination, reclassification, calibration, decision curves | `performance.csv`, `calibration.csv`, ... |
| 6 | `scripts/06_classifier_comparison.py` | Comparison with a support vector machine, a random forest and XGBoost; nested cross-validation | `comparator_classifiers.csv`, `nested_cv_summary.csv` |
| 7 | `scripts/07_shap.py` | SHAP values of the five models | `shap_values.csv`, `shap_importance.csv` |
| 8 | `scripts/08_gradcam_25d.py` | Grad-CAM maps of the 2.5D network | `gradcam_25d.npz` |

The functions are in the package `escc_lnm`:

| Module | Content |
|---|---|
| `preprocessing.py` | Cropping and resampling to 1 mm; 2.5D instances; 3D cube |
| `habitat.py` | Voxel features, k-means habitats, choice of the number of clusters, PyRadiomics extraction |
| `networks.py` | ResNet-18 (2.5D) and MedicalNet ResNet-18 (3D): architecture, input transform, inference, Grad-CAM |
| `mil.py` | Multiple-instance aggregation of the slice probabilities into 29 features |
| `selection.py` | Variance filter, Mann-Whitney U test, Spearman correlation filter, LASSO |
| `models.py` | Feature tables, logistic regression, probability recalibration |
| `stats.py` | DeLong confidence interval and test, Wilson interval, Hosmer-Lemeshow test, calibration intercept and slope, NRI, IDI, net benefit |

## Input data

One table, `cases.csv`, with one row per patient:

| Column | Content |
|---|---|
| `case_id` | Unique identifier |
| `cohort` | `train`, `internal` or `external` |
| `label` | 1 = lymph node metastasis, 0 = none |
| `ct` | Path of the CT volume (any format read by SimpleITK, e.g. NRRD or NIfTI) |
| `mask` | Path of the tumor mask on the same CT |

Paths may be absolute or relative to the folder that contains `cases.csv`.

## Environment

The study used Python 3.11 with two environments, because PyRadiomics and PyTorch were installed separately:

```bash
pip install -r requirements-radiomics.txt   # step 1
pip install -r requirements.txt             # steps 2 to 8
```

Habitat radiomic features depend on the versions of PyRadiomics, SimpleITK and scikit-learn; use the listed versions to
obtain the same values.

## Usage

```bash
python scripts/01_habitat_features.py --cases data/cases.csv --out outputs --workers 8 --select-k
python scripts/02_dl_inputs.py        --cases data/cases.csv --out outputs --workers 8
python scripts/03_dl_features.py      --cases data/cases.csv --out outputs --weights-25d weights/25d.pt --weights-3d weights/3d.pt
python scripts/04_feature_selection.py       --cases data/cases.csv --out outputs
python scripts/05_models_and_evaluation.py   --cases data/cases.csv --out outputs
python scripts/06_classifier_comparison.py   --cases data/cases.csv --out outputs --jobs 8
python scripts/07_shap.py                    --out outputs
python scripts/08_gradcam_25d.py      --cases data/cases.csv --out outputs --weights-25d weights/25d.pt --figures CASE_ID_1 CASE_ID_2
```

Every script writes its results to the output folder; the header of each script lists the files.

## Notes on the methods

- **Preprocessing.** The CT and the mask are cropped around the tumor (bounding box plus 40 mm) and resampled to
  1 x 1 x 1 mm, with B-spline interpolation for the CT and nearest-neighbor interpolation for the mask. All three feature
  sets are computed from this image.
- **Habitats.** K = 3 for all patients. With `--select-k`, step 1 recomputes the Calinski-Harabasz index for K = 2 to 5
  in the training cohort and reports the K that is best in most patients.
- **2.5D network.** The network reads a fixed field of view of 32 x 32 mm resized to 224 x 224 pixels. The stored
  patches are 64 x 64 mm; the margin was used for augmentation during training.
- **3D network.** The network reads a cube of 32 mm resampled to 64 x 64 x 64 voxels. The features are the 512 values
  after global average pooling, averaged over the input and its flips along the two in-plane axes.
- **Logistic regression.** L2 penalty, class weights inversely proportional to the class frequencies, features
  standardized in the training cohort. The inverse regularization strength of each model is fixed in
  `escc_lnm/models.py`; it was chosen by cross-validation that included training of the networks, which is not part of
  this repository. The score of the class-weighted model is mapped to a probability by a logistic recalibration fitted to
  out-of-fold scores of five-fold cross-validation in the training cohort.
- **Numerical precision.** The forward passes of the networks run under bfloat16 autocast, as in the study. At this
  precision the slice probabilities of the 2.5D network can change in the third decimal place with the batch size and
  the GPU library. On a device without bfloat16 support the code falls back to float32, and the outputs differ slightly.

## License

MIT License; see `LICENSE`.
