# Homework 3a — scorer models

Authoritative source: `submissions/APS1052_3a/Yingxuan.Wang.zip`.

## Contents

Submitted files:

- `logistic_completed.py`
- `logistic_coltrans_completed.py`
- `ridge_completed.py`
- `ridge_coltrans_completed.py`
- `fAux.py`
- `USDCAD_H3_200001030000_202107201800.csv`

Added from the working directory because they were not in the ZIP:

- `Results/` — saved figures from the completed runs
- `Results_logistic/`, `Results_logistic_coltrans/`, `Results_ridge/`, `Results_ridge_coltrans/` — instructor comparison folders
- `results/*.csv` and `results/outputfile.txt` — saved numeric outputs

The original ZIP is stored under `original_submissions/3a_scorer_Yingxuan.Wang.zip`.

## Environment

Use `aps1052` (Python 3.10). The scripts need numpy, pandas, matplotlib,
seaborn, scikit-learn, scipy, statsmodels, and phik.

## Run

```bash
cd homework/3a_scorer
python logistic_completed.py
python logistic_coltrans_completed.py
python ridge_completed.py
python ridge_coltrans_completed.py
```

Each script reads the USDCAD CSV from the current folder and writes figures
under `Results/`. Saved results are included so the archive can be reviewed
without rerunning.
