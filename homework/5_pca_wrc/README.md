# Homework 5 — PCA / SVD with White Reality Check

Authoritative source: `submissions/APS1052_5/APS1052_5_Yingxuan.Wang.zip`.
The submitted scripts keep the instructor `incomplete` filenames and match the
working-directory copies.

## Contents

Submitted:

- `logistic_pca_WRC_incomplete.py`
- `logistic_svd_WRC_incomplete.py`
- `logistic_pca_denoise_WRC_incomplete.py`
- `logistic_pca_denoise_WRC_results_incomplete.txt`

Added because the ZIP did not include helpers, data, or figures:

- `fAux.py`, `functions.py`, `detrendPrice.py`, `WhiteRealityCheckFor1.py`
- `USDCAD_H3_200001030000_202107201800.csv`
- `pca_results/`, `svd_results/`
- `pca_denoise_results/` — figures and metrics from `runs/APS1052_5/pca_denoise`

Windows figure paths in the archive copies were changed to POSIX paths.

The original ZIP is stored under `original_submissions/APS1052_5_Yingxuan.Wang.zip`.

## Environment

Use `aps1052_4c` or `aps1052` (Python 3.10). The scripts need scikit-learn PCA/SVD,
phik, and the course helper modules.

## Run

```bash
cd homework/5_pca_wrc
python logistic_pca_WRC_incomplete.py
python logistic_svd_WRC_incomplete.py
python logistic_pca_denoise_WRC_incomplete.py
```

Saved results are included. This archive does not rerun the models.
