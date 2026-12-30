# AAPL millisecond feature selection

Authoritative source:
`submissions/HomeworkSCIKITLEARN_AAPL_MILLISECOND_FEATURESELECTION/Yingxuan.Wang.zip`.

## Contents

- `1.FeatureEngineering_logistic_completed.py`
- `2.SelectPercentile_log_classifier_completed.py`
- `AAPL_DailyMillisecondWTarget_Indicators.csv` — submitted processed dataset
- `AAPL_DailyMillisecond.csv` — raw dataset required by the feature-engineering script; it was not in the ZIP
- `results/SelectPercentile_log_classifier_Figure.png` — saved figure from the working directory

The original ZIP is stored under
`original_submissions/aapl_feature_selection_Yingxuan.Wang.zip`.

## Environment

Use `aps1052` (Python 3.10). Feature engineering uses pandas and numpy.
The classifier script uses scikit-learn and matplotlib.

## Run

```bash
cd homework/aapl_feature_selection
python 1.FeatureEngineering_logistic_completed.py
python 2.SelectPercentile_log_classifier_completed.py
```

This archive keeps the saved figure and does not rerun the scripts.
