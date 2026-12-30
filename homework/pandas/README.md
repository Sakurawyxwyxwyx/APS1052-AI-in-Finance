# Pandas homework

This folder archives the Pandas exercise from `work/HomeworkPandasExercise`.
There was no official submission ZIP for this assignment.

## Contents

- `moving_average_crossover_simple_incomplete.py` — student script. The filename still says `incomplete`, but the missing lines are filled in.
- `RegressionChannelSimple.py` — instructor example named in the assignment.
- `HomeworkPandas.txt` — assignment instructions.
- `^GSPC.csv`, `SPY.csv` — datasets used by the scripts.
- `dfP_moving_average_crossover_simple.xlsx`, `dfP_RegressionChannelSimple.xlsx` — Excel comparison files named in the assignment.
- `detrendPrice.py`, `WhiteRealityCheckFor1.py` — helper modules imported by the scripts.
- `Results/dfP_simple_MACO.csv`, `Results/dfP_Simple.csv` — saved script outputs.

Instructor media, cheat sheets, and the unrelated Coca-Cola RAR were left out.

## Environment

Use `aps1052` (Python 3.10). The student script needs pandas, numpy, and matplotlib.

## Run

```bash
cd homework/pandas
python moving_average_crossover_simple_incomplete.py
```

The archive copy writes `Results/dfP_simple_MACO.csv` with a POSIX path.
The original working copy used a Windows path.

## Notes

`RegressionChannelSimple.py` still imports `pandas_datareader` and `yfinance`.
Those imports are unused while the local `SPY.csv` file is present, but they
remain unresolved if the download branch is re-enabled.
