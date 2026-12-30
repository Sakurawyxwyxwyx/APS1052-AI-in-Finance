# Homework 5b — yield-curve PCA forecast

Authoritative source: `submissions/APS1052_5b/APS1052_5b_Yingxuan.Wang.zip`.

## Contents

- `YieldCurveForecastEndogenousVARPCA_RECURSIVE_incomplete.ipynb`

The notebook filename still says `incomplete`. It matches the working copy and
contains saved outputs. The original ZIP is stored under
`original_submissions/APS1052_5b_Yingxuan.Wang.zip`.

## Environment

Use `aps1052_4c` (Python 3.10/3.11 family as exported). The notebook imports
pandas, numpy, matplotlib, scikit-learn, statsmodels, scipy, and
`pandas_datareader`.

## Data and portability

The notebook loads Treasury series from FRED through `pandas_datareader`:

```python
web.DataReader(tsy_tickers, 'fred', start_date, end_date)
```

No local dataset was included with the assignment. Re-running the notebook
needs network access to FRED and a working `pandas_datareader` install.
Saved notebook outputs are the archived result. This archive does not
re-download data or re-execute the notebook.
