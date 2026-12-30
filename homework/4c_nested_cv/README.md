# Homework 4c — nested cross-validation

Authoritative source: `submissions/APS1052_4c/APS1052_4c_Yingxuan.Wang.zip`.
The submitted file is still named `logistic_svc_selperc_nestedcv_incomplete.py`,
and it matches the completed working copies.

## Contents

Submitted:

- `logistic_svc_selperc_nestedcv_incomplete.py`

Added because the ZIP contained only the script:

- `fAux.py`, `functions.py`, `detrendPrice.py`, `WhiteRealityCheckFor1.py`
- `USDCAD_H3_200001030000_202107201800.csv`
- `Results/` — figures from `formal_run_v2`, copied out of Windows-style filenames
- `Results_logistic_svc_selperc_nestedcv/` — later saved comparison figures
- `results/outputfile.txt`, `results/results_logistic_svc_reg.csv`

Windows figure paths in the archive copy of the script were changed to POSIX
paths. The original submission was not modified.

The original ZIP is stored under `original_submissions/APS1052_4c_Yingxuan.Wang.zip`.

## Environment

The formal run log refers to `aps1052` (Python 3.10). `aps1052_4c` is the later
dedicated environment exported for this assignment family.

## Run

```bash
cd homework/4c_nested_cv
python logistic_svc_selperc_nestedcv_incomplete.py
```

Saved figures and metrics are included. This archive does not rerun nested CV.
