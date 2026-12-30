# APS1052 homework archive

Portable archive of the completed APS1052 homework projects. It is meant for
migration to another computer. Original working files, submission ZIPs, and
conda environments were left unchanged.

This archive does **not** include the final project, quiz materials, or the
course reference set.

## Layout

```
GitHub_Archive/
  README.md
  PORTABILITY.md
  .gitignore
  MANIFEST.sha256
  environments/                 exported conda specs for the six APS1052 envs
  homework/                     one folder per homework
  original_submissions/         unmodified official submission ZIPs
  restricted_instructor_materials/  course datasets and helper modules
```

## Homework folders

| Folder | Assignment | Authoritative source |
|---|---|---|
| `homework/pandas` | Pandas exercise | working directory; no submission ZIP |
| `homework/cocacola` | Coca-Cola notebook | `submissions/HomeworkCocaCola/Yingxuan.Wang.zip` |
| `homework/aapl_feature_selection` | AAPL feature selection | `submissions/HomeworkSCIKITLEARN_AAPL_MILLISECOND_FEATURESELECTION/Yingxuan.Wang.zip` |
| `homework/3a_scorer` | Homework 3a | `submissions/APS1052_3a/Yingxuan.Wang.zip` |
| `homework/3b_profit_ratio` | Homework 3b | `submissions/APS1052_3b/Yingxuan.Wang.zip` |
| `homework/3c_manual_cv_mcpt` | Homework 3c | `submissions/APS1052_3c3d/APS1052_3c3d_Yingxuan.Wang.zip` |
| `homework/3d_feature_selection` | Homework 3d | instructor run scripts; no separate code ZIP |
| `homework/4c_nested_cv` | Homework 4c | `submissions/APS1052_4c/APS1052_4c_Yingxuan.Wang.zip` |
| `homework/5_pca_wrc` | Homework 5 | `submissions/APS1052_5/APS1052_5_Yingxuan.Wang.zip` |
| `homework/5b_yield_curve` | Homework 5b | `submissions/APS1052_5b/APS1052_5b_Yingxuan.Wang.zip` |
| `homework/pca_indu` | PCA Indu | `submissions/HomeworkPCAIndu/HomeworkPCAIndu_Yingxuan.Wang.zip` |
| `homework/homework7` | Homework 7 | `work/Homework7/Homework7_submission.zip` |
| `homework/homework8` | Homework 8 | `work/Homework8/HW8_submission.zip` |

Each homework folder has its own README with contents, environment, and run
commands.

## What was added beyond the submission ZIPs

Official ZIPs were extracted first. Missing pieces required to inspect or
rerun the work were then copied from the working directories or saved runs:

- datasets that the submitted code reads
- helper modules such as `fAux.py`, `functions.py`, `detrendPrice.py`, and `WhiteRealityCheckFor1.py`
- saved metrics, console output, and figures

Saved results were copied as-is. Models were not retrained and experiments
were not rerun.

## Environments

The six environments were exported earlier and were not regenerated for this
step:

| Environment | Python | Typical use |
|---|---|---|
| `aps1052` | 3.10.20 | early homework, Coca-Cola, AAPL, 3a–3d |
| `aps1052_4c` | 3.10.20 | 4c, 5, 5b, PCA Indu |
| `aps1052_hw7` | 3.11.18 | Homework 7 |
| `aps1052_hw8` | 3.11.18 | Homework 8 |
| `aps1052_final` | 3.11.18 | final-project analysis env; exported with the set |
| `aps1052_backtest` | 3.11.18 | final-project backtest env; exported with the set |

Prefer `environment-portable.yml` or `requirements-portable.txt` when recreating
an environment. The raw `environment.yml` files still contain the original
machine prefix.

## Path fixes

Absolute and Windows-only paths were changed only in archive copies:

- `Results\\...` figure and CSV paths were rewritten as `Results/...`
- Homework 7 `mixed_naive_bayes.py` no longer names the original environment path
- result files stored on disk with literal backslash names were copied into normal folders

See `PORTABILITY.md` for remaining issues.

## Redistribution

Course datasets, helper modules, and instructor comparison figures are included
so the homework can be reviewed offline. Redistribution permission for those
course materials should be checked before publishing this archive.

## Integrity

`MANIFEST.sha256` lists SHA-256 hashes for every archived file except itself.
The packaged ZIP is:

`/data/yingxuan/APS1052/APS1052_Homework_Archive.zip`
