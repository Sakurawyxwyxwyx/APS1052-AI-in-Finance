# Homework 3c — manual CV and Monte Carlo permutation tests

Authoritative source: `submissions/APS1052_3c3d/APS1052_3c3d_Yingxuan.Wang.zip`.
The workspace notes identify this ZIP as the verified 3c submission.

## Contents

Submitted scripts:

- `logistic_ManualCV_PROFITFACTOR.py`
- `logistic_ManualCV_MonteCarloPermutationTest_PROFITFACTOR.py`
- `ridge_ManualCV_PROFITFACTOR.py`
- `ridge_ManualCV_MonteCarloPermutationTest_PROFITFACTOR.py`

Added because the ZIP contained only the four scripts:

- `fAux.py`
- `USDCAD_H3_200001030000_202107201800.csv`
- `Results_PROFITFACTOR_*` and `Results_MCPT_PROFITFACTOR_*` figures
- `results/` numeric outputs from the completed runs

Windows `Results\\...` figure paths in the archive copies were changed to
`Results/...`. The original submission files were not modified.

The original ZIP is stored under `original_submissions/APS1052_3c3d_Yingxuan.Wang.zip`.

## Environment

Use `aps1052` (Python 3.10).

## Run

```bash
cd homework/3c_manual_cv_mcpt
python logistic_ManualCV_PROFITFACTOR.py
python ridge_ManualCV_PROFITFACTOR.py
python logistic_ManualCV_MonteCarloPermutationTest_PROFITFACTOR.py
python ridge_ManualCV_MonteCarloPermutationTest_PROFITFACTOR.py
```

The permutation-test scripts can take a long time. Saved outputs are included
so they do not need to be rerun to review the submitted work.
