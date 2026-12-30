import warnings
warnings.simplefilter('ignore')


import numpy as np
import pandas as pd
import fAux
import matplotlib.pyplot as plt
import sys

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
import talib as ta
from sklearn.feature_selection import SelectPercentile,  f_classif
from sklearn.feature_selection import mutual_info_classif
from functools import partial

np.random.seed(1)
rs = 2

# Correct annualization for ~8 bars per trading day (H3)
ANNUALIZATION = 252 * 8  # 2016

# ----------------------------
# MCPT configuration
# ----------------------------
# Practical improvement #1: keep a single NREPS assignment (avoid accidental override)
# NREPS should be 500 but it takes too long to run
NREPS = 5  # includes irep==0 (unpermuted). Increase for more stable p-values.
BLOCK_SIZE = 5  # block length for block permutation of the training target (retFut1)

# Epsilon added to the Profit Factor denominator to prevent division-by-zero
# blow-up (inf/nan) when a fold has zero losing trades.
EPS_PF = 1e-6

file_path = 'outputfile.txt'
sys.stdout = open(file_path, "w")


def block_permutation(x: np.ndarray, block_size: int, rng: np.random.RandomState) -> np.ndarray:
    """
    Block permutation: partition x into contiguous, non-overlapping blocks of
    length block_size (the final block is shorter if len(x) is not an exact
    multiple of block_size), then randomly reorder the blocks as whole units
    and concatenate.

    Used here to permute the training target (retFut1) instead of a plain
    element-wise (i.i.d.) shuffle. Ljung-Box testing on this target shows
    statistically significant serial correlation (p<0.05 at lags 5, 10, 20),
    so a naive element-wise shuffle would destroy that local structure and
    risk generating (predictor, target) pairings that could not occur in
    real life -- Masters' constraint (b) for permuting a target. Block
    permutation keeps blocks of block_size consecutive target values intact,
    preserving short-range dependence, while still randomizing the
    block-to-block ordering (and hence the longer-range link to the
    predictors) that the MCPT is meant to destroy.
    """
    x = np.asarray(x)
    n = len(x)
    n_blocks = int(np.ceil(n / block_size))
    blocks = [x[i * block_size: (i + 1) * block_size] for i in range(n_blocks)]
    block_order = rng.permutation(n_blocks)
    return np.concatenate([blocks[i] for i in block_order])

# --------------------------------------------------------------------------------------
# Load data
# --------------------------------------------------------------------------------------
df = pd.read_csv('USDCAD_H3_200001030000_202107201800.csv', sep='\t')

df['<DATETIME>'] = pd.to_datetime(df['<DATE>'] + ' ' + df['<TIME>'])
df = df.set_index('<DATETIME>')
df.drop(['<TIME>'], axis=1, inplace=True)
df.drop(['<DATE>'], axis=1, inplace=True)

# --------------------------------------------------------------------------------------
# Feature engineering
# --------------------------------------------------------------------------------------
for n in range(1, 21):
    df[f'ret{n}'] = df["<OPEN>"].pct_change(periods=n).fillna(0)

df['RSI_5']=ta.RSI(np.array(df['<OPEN>']), timeperiod=5)
df['RSI_10']=ta.RSI(np.array(df['<OPEN>']), timeperiod=10)
df['RSI_15']=ta.RSI(np.array(df['<OPEN>']), timeperiod=15)
df['RSI_20']=ta.RSI(np.array(df['<OPEN>']), timeperiod=20)
df['RSI_25']=ta.RSI(np.array(df['<OPEN>']), timeperiod=25)
df['RSI_30']=ta.RSI(np.array(df['<OPEN>']), timeperiod=30)
df['RSI_35']=ta.RSI(np.array(df['<OPEN>']), timeperiod=35)

# Do not apply feature selection to dummy variables, so it's best to skip them here
# df["hour"] = df.index.hour.values
# df["day"] = df.index.dayofweek.values
# df = df.join(pd.get_dummies(df["hour"], prefix='hour'))
# df = df.join(pd.get_dummies(df["day"], prefix='day'))

df['retFut1'] = df['<OPEN>'].pct_change(1).shift(-1).fillna(0)
df['retFut1_categ'] = np.where(df['retFut1'] > 0, 1, 0)

df['<HIGH>'] = df['<HIGH>'].shift(1)
df['<LOW>'] = df['<LOW>'].shift(1)
df['<CLOSE>'] = df['<CLOSE>'].shift(1)
df['<VOL>'] = df['<VOL>'].shift(1)
df['<SPREAD>'] = df['<SPREAD>'].shift(1)

cols_to_drop = ["<OPEN>", "<HIGH>", "<LOW>", "<CLOSE>", "<TICKVOL>", "<VOL>", "<SPREAD>"]
df_filtered = df.drop(cols_to_drop, axis=1)

X = df_filtered.drop(['retFut1', 'retFut1_categ'], axis=1)
y = df_filtered['retFut1_categ'].astype(int)

x_train = X.iloc[:10000]
x_test = X.iloc[10000:12000]

y_train = y.iloc[:10000]
y_test = y.iloc[10000:12000]

df_train = df_filtered.iloc[:10000]
df_test = df_filtered.iloc[10000:12000]

# --------------------------------------------------------------------------------------
# Model pipeline
# --------------------------------------------------------------------------------------
imputer = SimpleImputer(strategy="constant", fill_value=0)
# Since we have no dummy variables, we can scale now
scaler = StandardScaler(with_mean=True, with_std=True) 
selector = SelectPercentile(
    score_func=partial(mutual_info_classif, random_state=rs),
    percentile=10
)


pipe = Pipeline([
    ("imputer", imputer),
    ("scaler", scaler),
    ("selector", selector),
    ("logistic", LogisticRegression(
        max_iter=1000,
        solver='liblinear',
        penalty='l2'
    ))
])

# Competitors: values of C
c_grid = np.logspace(3, -4, num=20, endpoint=True)

# Time-series CV (fixed rolling window)
split = TimeSeriesSplit(n_splits=5, max_train_size=2000)

def profit_factor(y_true, y_pred):
    """
    y_true: realized future returns (retFut1) on the slice
    y_pred: model predictions (continuous, or class labels {0,1}); we trade sign(y_pred)

    PF = sum(profits) / sum(abs(losses))

    An epsilon is added to the denominator to prevent a division-by-zero
    blow-up (inf) when a slice has zero losing trades. When this guard is
    triggered, a printout alerts that the epsilon fallback was applied.
    """
    positions_arr = np.where(y_pred > 0, 1, -1)
    positions_arr = np.nan_to_num(positions_arr, nan=0.0)

    dailyRet_arr = positions_arr * y_true
    dailyRet_arr = np.nan_to_num(dailyRet_arr, nan=0.0)

    profits = np.where(dailyRet_arr >= 0, dailyRet_arr, 0.0)
    losses = np.where(dailyRet_arr < 0, dailyRet_arr, 0.0)

    denom = float(np.sum(np.abs(losses)))
    if denom == 0.0:
        print(
            "[PF guard] Zero losses encountered (sum(profits)={:.6f}); "
            "applying epsilon={} to denominator to prevent blow-up.".format(
                float(np.sum(profits)), EPS_PF
            )
        )
    return float(np.sum(profits)) / (denom + EPS_PF)

def cv_mean_profit_factor(X_values: np.ndarray, y_values: np.ndarray, ret_values: np.ndarray, C: float) -> float:
    """
    Competitor performance = mean CV Profit Factor on (X_values, y_values) with LogisticRegression(C).

    y_values and ret_values must come from the SAME permutation replication
    (both real, or both derived from the same permuted retFut1) -- this is
    what keeps the training-time pairing and the evaluation-time pairing
    self-consistent, rather than fitting on permuted labels and scoring
    against real returns.

    For each TimeSeriesSplit fold:
      - fit on the training slice
      - predict on the validation slice
      - compute fold Profit Factor via profit_factor(), which internally maps
        predicted class {0,1} to positions {-1,+1} and scores against ret_va

    The returned score is the arithmetic mean of fold PFs.
    """
    fold_scores = []
    for train_idx, val_idx in split.split(X_values):
        X_tr = X_values[train_idx]
        y_tr = y_values[train_idx]
        X_va = X_values[val_idx]
        ret_va = ret_values[val_idx]

        pipe.set_params(logistic__C=C)
        pipe.fit(X_tr, y_tr)

        preds = pipe.predict(X_va)
        fold_pf = profit_factor(ret_va, preds)

        fold_scores.append(fold_pf)

    fold_scores = np.array(fold_scores, dtype=float)
    return float(np.nanmean(fold_scores))

# --------------------------------------------------------------------------------------
# Masters MCPT (full, with selection-bias adjustment)
# --------------------------------------------------------------------------------------
perm_rng = np.random.RandomState(rs)

# Practical improvement #2: work with NumPy arrays for permutations (faster, avoids pandas overhead)
X_train_values = x_train.values
# retFut1 (continuous forward return) is the actual quantity being permuted -- it is
# the "target" in Masters' sense. retFut1_categ is just its sign, a derived label
# used only because LogisticRegression needs a discrete class to fit; it must always
# be re-derived from whichever retFut1 array (real or permuted) is in play for that
# replication, rather than permuted separately. Permuting the two independently would
# be the hybrid pattern: it lets a model trained on scrambled labels get evaluated
# against real, unpermuted returns, decoupling the training-time pairing from the
# evaluation-time pairing.
ret_train_values = df_train.retFut1.to_numpy(copy=True)  # base copy for permutations
y_train_values = y_train.to_numpy(copy=True)             # == sign(ret_train_values), kept for irep==0

original_performance = {}  # C -> performance on unpermuted data
solo_count = {}            # C -> count(perf_perm >= original_perf[C]) incl. irep==0 initialized to 1
unbiased_count = {}        # C -> count(best_perf_perm >= original_perf[C]) incl. irep==0 initialized to 1
orig_rows = []             # for results_logisticreg.csv

for irep in range(NREPS):
    if irep == 0:
        ret_use = ret_train_values
        y_use = y_train_values
    else:
        ret_use = block_permutation(ret_train_values, BLOCK_SIZE, perm_rng)
        y_use = (ret_use > 0).astype(int)  # re-derive the label from the SAME permuted returns

    perf_by_c = {}

    for C in c_grid:
        C = float(C)
        perf = cv_mean_profit_factor(X_train_values, y_use, ret_use, C)
        perf_by_c[C] = perf

        if irep == 0:
            original_performance[C] = perf
            solo_count[C] = 1
            unbiased_count[C] = 1
            orig_rows.append({"C": C, "original_cv_profit_factor": perf})
        else:
            if perf >= original_performance[C]:
                solo_count[C] += 1

    if irep > 0:
        best_performance = max(perf_by_c.values())
        for C in c_grid:
            C = float(C)
            if best_performance >= original_performance[C]:
                unbiased_count[C] += 1

mcpt_rows = []
for C in c_grid:
    C = float(C)
    mcpt_rows.append({
        "C": C,
        "original_cv_profit_factor": original_performance[C],
        "solo_count": solo_count[C],
        "unbiased_count": unbiased_count[C],
        "solo_pval": solo_count[C] / NREPS,
        "unbiased_pval": unbiased_count[C] / NREPS
    })

mcpt_df = pd.DataFrame(mcpt_rows).sort_values("original_cv_profit_factor", ascending=False)
mcpt_df.to_csv("mcpt_logisticreg_PROFITFACTOR.csv", index=False)

# Select best C by original (unpermuted) CV Profit Factor
best_row = mcpt_df.iloc[0]
best_c = float(best_row["C"])
best_cv_profit_factor = float(best_row["original_cv_profit_factor"])

print(f"Best parameters : {{'logistic__C': {best_c}, 'logistic__penalty': 'l2'}}")
print("Best cross-validated Profit Factor : {:.6f}".format(best_cv_profit_factor))
print("MCPT permutation method: block permutation of retFut1 (block_size={})".format(BLOCK_SIZE))
print("MCPT solo p-value (best C)      : {:.6f}".format(float(best_row["solo_pval"])))
print("MCPT unbiased p-value (best C)  : {:.6f}".format(float(best_row["unbiased_pval"])))

# Also store the “plain” grid-search-like results (unpermuted performances)
results = pd.DataFrame(orig_rows).sort_values("original_cv_profit_factor", ascending=False)
results.to_csv("results_logisticreg_PROFITFACTOR.csv", index=False)

# Fit best model on full training set (real y_train, not permuted)
pipe.set_params(logistic__C=best_c)
pipe.fit(x_train.values, y_train.values)

# --------------------------------------------------------------------------------------
# Train set performance
# --------------------------------------------------------------------------------------
positions = np.where(pipe.predict(x_train.values) > 0, 1, -1)
dailyRet = positions * df_train.retFut1.values
dailyRet = np.nan_to_num(dailyRet)

cumret = np.cumprod(dailyRet + 1) - 1

plt.figure(1)
plt.plot(df_train.index, cumret)
plt.title('Cross-validated LogisticRegression on currency: train set')
plt.ylabel('Cumulative Returns')
plt.xlabel('Date')
plt.savefig(r'Results/%s.png' % ("TrainCumulative"))

cagr = (1 + cumret[-1]) ** (ANNUALIZATION / len(cumret)) - 1
maxDD, maxDDD = fAux.calculateMaxDD(cumret)
ratio = (ANNUALIZATION ** 0.5) * np.mean(dailyRet) / np.std(dailyRet)

print((
    'In-sample: CAGR={:0.6} Sharpe ratio={:0.6} maxDD={:0.6} maxDDD={:d} Calmar ratio={:0.6}\n'
).format(cagr, ratio, maxDD, int(maxDDD), -cagr / maxDD))

# --------------------------------------------------------------------------------------
# Test set performance
# --------------------------------------------------------------------------------------
positions2 = np.where(pipe.predict(x_test.values) > 0, 1, -1)
dailyRet2 = positions2 * df_test.retFut1.values
dailyRet2 = np.nan_to_num(dailyRet2)

cumret2 = np.cumprod(dailyRet2 + 1) - 1

plt.figure(2)
plt.plot(df_test.index, cumret2)
plt.title('Cross-validated LogisticRegression on currency: test set')
plt.ylabel('Cumulative Returns')
plt.xlabel('Date')
plt.savefig(r'Results/%s.png' % ("TestCumulative"))

test_accuracy = accuracy_score(y_test.values.ravel(), pipe.predict(x_test.values))

cagr2 = (1 + cumret2[-1]) ** (ANNUALIZATION / len(cumret2)) - 1
maxDD2, maxDDD2 = fAux.calculateMaxDD(cumret2)
ratio2 = (ANNUALIZATION ** 0.5) * np.mean(dailyRet2) / np.std(dailyRet2)

print((
    'Out-of-sample: CAGR={:0.6} Sharpe ratio={:0.6} maxDD={:0.6} maxDDD={:d} Calmar ratio={:0.6}  accuracy_score={:0.6}\n'
).format(cagr2, ratio2, maxDD2, int(maxDDD2), -cagr2 / maxDD2, test_accuracy))