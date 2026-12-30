# Unresolved dependencies and portability issues

This archive is reviewable from the saved code, data, and results. A full
rerun on a new computer still has the issues below. Nothing here was fixed by
retraining, reinstalling packages, or editing the original files.

## Environment recreation

- Raw `environments/*/environment.yml` files still contain
  `name:` and `prefix:` values under `/data/yingxuan/envs/...`.
- `conda-list.txt` headers also name those original prefixes.
- Some `pip-freeze.txt` files record local wheel or editable install paths
  from the original machine, including final-project and unrelated local builds
  in `aps1052` and `aps1052_4c`.
- Use `environment-portable.yml` and `requirements-portable.txt` as the
  portable specs. Those files were already present with the environment export.
- TA-Lib is a native dependency for Homework 7 and Homework 8.
- `aps1052` and `aps1052_4c` contain many packages that the homework scripts
  do not import. Recreating the exact exported env is heavier than installing
  only the homework requirements.

## Data and network access

- Homework 5b loads Treasury data from FRED through `pandas_datareader`.
  No local copy of that dataset was present. A rerun needs network access.
- `homework/pandas/RegressionChannelSimple.py` imports `pandas_datareader` and
  `yfinance`. The local `SPY.csv` file is enough for the archived example path,
  but the download branch is not portable offline.
- Several scripts mention other FX CSVs in comments. Only
  `USDCAD_H3_200001030000_202107201800.csv` is required and included.

## Filenames and incomplete labels

Several submitted files keep instructor names that contain `incomplete`:

- `homework/pandas/moving_average_crossover_simple_incomplete.py`
- `homework/4c_nested_cv/logistic_svc_selperc_nestedcv_incomplete.py`
- `homework/5_pca_wrc/logistic_*_incomplete.py`
- `homework/5b_yield_curve/YieldCurveForecastEndogenousVARPCA_RECURSIVE_incomplete.ipynb`
- `homework/pca_indu/PCA_indu_incomplete_py3.11.ipynb`

These are the submitted or completed working copies. The names were preserved.

## Path leftovers

- Archive copies of homework scripts were updated to POSIX relative paths.
- Original submission ZIPs under `original_submissions/` still contain the
  submitted Windows paths. That is intentional provenance.
- Saved console logs, where present, may still mention original environment
  paths from the machine that produced them.
- Empty `Results/` folders exist in a few homework directories because the
  scripts write there. The saved figures for those assignments are stored in
  the named result folders listed in each homework README.

## Homework 3d and Pandas

- Homework 3d has no official code ZIP. The archive uses the instructor run
  scripts plus saved outputs from `runs/APS1052_3d`.
- The Pandas homework has no official submission ZIP. The archive uses the
  completed working script and the datasets named in `HomeworkPandas.txt`.

## Out of scope

The final project, quiz, instructor RAR archives, wheelhouse, and reference
materials were excluded. `aps1052_final` and `aps1052_backtest` remain in
`environments/` because those six exports were already completed.

## Redistribution

Course datasets and helper modules are included for offline review.
Confirm redistribution permission before publishing them.
