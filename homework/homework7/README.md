# Homework 7 — time-series split, TA-Lib, SVC, and mixed naive Bayes

Authoritative source: `work/Homework7/Homework7_submission.zip`.

## Contents

The ZIP included the completed scripts, helper modules, and result folders.
`USDCAD_H3_200001030000_202107201800.csv` was missing from the ZIP and was
copied from the working directory.

- `linear_svc_optim_talib.py`
- `nu_scv_optim_talib.py`
- `linear_bayesian_optim_talib.py`
- `mixed_naive_bayes.py`
- `fAux.py`, `detrendPrice.py`, `WhiteRealityCheckFor1.py`
- `Results_linear_svc/`, `Results_nu_svc/`, `Results_bayesian/`, `Results/`

A machine-specific environment path in the archive copy of
`mixed_naive_bayes.py` was rewritten as a portable comment. The original file
was not modified.

The original ZIP is stored under `original_submissions/Homework7_submission.zip`.

## Environment

Use `aps1052_hw7` (Python 3.11). Required packages include TA-Lib, shap, phik,
and the local `mixed_naive_bayes.py` module.

## Run

```bash
cd homework/homework7
python linear_svc_optim_talib.py
python nu_scv_optim_talib.py
python linear_bayesian_optim_talib.py
```

Saved figures and comparison text are included. This archive does not rerun
the searches.
