import warnings
warnings.simplefilter('ignore')

import numpy as np
import pandas as pd
import fAux
import matplotlib.pyplot as plt
import sys

from sklearn.linear_model import Ridge
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from scipy.stats import spearmanr
import talib as ta
from sklearn.feature_selection import SelectPercentile,  f_regression
from sklearn.feature_selection import mutual_info_regression
from functools import partial

np.random.seed(1)  # to fix the results
rs = 2  # kept for consistency with other scripts (not used in manual CV)

# Correct annualization for ~8 bars per trading day (H3)
ANNUALIZATION = 252 * 8  # 2016


# ----------------------------
# MCPT configuration
# ----------------------------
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
#df = pd.read_csv('EURUSD_H3_200001030000_202107201800.csv', sep='\t')
#df = pd.read_csv('GBPUSD_H3_200001030000_202107201800.csv', sep='\t')
#df = pd.read_csv('NZDUSD_H3_200001030000_202107201800.csv', sep='\t')
df = pd.read_csv('USDCAD_H3_200001030000_202107201800.csv', sep='\t')
#df = pd.read_csv('USDCHF_H3_200001030000_202107201800.csv', sep='\t')

df['<DATETIME>'] = pd.to_datetime(df['<DATE>'] + ' ' + df['<TIME>'])
df = df.set_index('<DATETIME>')
df.drop(['<TIME>'], axis=1, inplace=True)
df.drop(['<DATE>'], axis=1, inplace=True)

# --------------------------------------------------------------------------------------
# Feature engineering
# --------------------------------------------------------------------------------------
# build window momentum features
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
# df.drop(["hour", "day"], axis=1, inplace=True)

# target assuming we know today's open (trade immediately after open)
df['retFut1'] = df['<OPEN>'].pct_change(1).shift(-1).fillna(0)

# Since we are trading right after the open, we only know yesterday's OHLCV etc.
df['<HIGH>'] = df['<HIGH>'].shift(1)
df['<LOW>'] = df['<LOW>'].shift(1)
df['<CLOSE>'] = df['<CLOSE>'].shift(1)
df['<VOL>'] = df['<VOL>'].shift(1)
df['<SPREAD>'] = df['<SPREAD>'].shift(1)

# select the features (by dropping)
cols_to_drop = ["<OPEN>", "<HIGH>", "<LOW>", "<CLOSE>", "<TICKVOL>", "<VOL>", "<SPREAD>"]
df_filtered = df.drop(cols_to_drop, axis=1)

# distribute the df data into X inputs and y target
X = df_filtered.drop(['retFut1'], axis=1)
y = df_filtered[['retFut1']]

# select the samples
x_train = X.iloc[0:10000]
x_test = X.iloc[10000:12000]

y_train = y.iloc[0:10000]
y_test = y.iloc[10000:12000]

df_train = df_filtered.iloc[0:10000]
df_test = df_filtered.iloc[10000:12000]

# --------------------------------------------------------------------------------------
# Profit Factor scorer (economic score)
# --------------------------------------------------------------------------------------
def profit_factor(y_true, y_pred):
    """
    y_true: realized future returns (retFut1) on the slice
    y_pred: model predictions (continuous); we trade sign(y_pred)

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

# --------------------------------------------------------------------------------------
# Manual CV loop over alpha (TimeSeriesSplit)
# --------------------------------------------------------------------------------------
imputer = SimpleImputer(strategy="constant", fill_value=0)
# Since we have no dummy variables, we can scale now
scaler = StandardScaler(with_mean=True, with_std=True)
selector = SelectPercentile(
    score_func=partial(mutual_info_regression, random_state=rs),
    percentile=10
)


ridge = Ridge(max_iter=1000)

pipe = Pipeline([
    ("imputer", imputer),
    ("scaler", scaler),
    ("selector", selector),
    ("ridge", ridge)
])

alpha_grid = np.logspace(-7, 0, num=20, endpoint=True)

# Time-series split (fixed rolling window)
split = TimeSeriesSplit(n_splits=5, max_train_size=2000)


# Manual CV (Profit Factor) helper for a given alpha
def cv_mean_profit_factor(X_values: np.ndarray, y_values: np.ndarray, alpha: float) -> float:
    """
    Competitor performance = mean CV Profit Factor on (X_values, y_values) with Ridge(alpha).

    For each TimeSeriesSplit fold:
      - fit on the training slice
      - predict on the validation slice
      - trade sign(prediction) on the validation slice
      - compute PF = sum(profits) / sum(abs(losses)) using realized retFut1 on the validation slice
    """
    fold_scores = []
    for train_idx, val_idx in split.split(X_values):
        X_tr = X_values[train_idx]
        y_tr = y_values[train_idx]
        X_va = X_values[val_idx]
        y_va = y_values[val_idx]

        pipe.set_params(ridge__alpha=alpha)
        pipe.fit(X_tr, y_tr)
        preds = pipe.predict(X_va)

        pf_fold = profit_factor(y_va, preds)
        fold_scores.append(pf_fold)

    fold_scores = np.array(fold_scores, dtype=float)
    return float(np.nanmean(fold_scores))

# --------------------------------------------------------------------------------------
# Masters MCPT (full, with selection-bias adjustment)
# --------------------------------------------------------------------------------------
perm_rng = np.random.RandomState(rs)

X_train_values = x_train.values
y_train_values = y_train.values.ravel().copy()  # base copy for permutations (continuous retFut1)

original_performance = {}  # alpha -> performance on unpermuted data
solo_count = {}            # alpha -> count(perf_perm >= original_perf[alpha]) incl. irep==0 initialized to 1
unbiased_count = {}        # alpha -> count(best_perf_perm >= original_perf[alpha]) incl. irep==0 initialized to 1
orig_rows = []             # for results_ridgereg_PROFITFACTOR.csv (unpermuted performances)

for irep in range(NREPS):
    if irep == 0:
        y_use = y_train_values
    else:
        y_use = block_permutation(y_train_values, BLOCK_SIZE, perm_rng)

    perf_by_alpha = {}

    for alpha in alpha_grid:
        alpha = float(alpha)
        perf = cv_mean_profit_factor(X_train_values, y_use, alpha)
        perf_by_alpha[alpha] = perf

        if irep == 0:
            original_performance[alpha] = perf
            solo_count[alpha] = 1
            unbiased_count[alpha] = 1
            orig_rows.append({"ridge__alpha": alpha, "original_cv_profit_factor": perf})
        else:
            if perf >= original_performance[alpha]:
                solo_count[alpha] += 1

    if irep > 0:
        best_performance = max(perf_by_alpha.values())
        for alpha in alpha_grid:
            alpha = float(alpha)
            if best_performance >= original_performance[alpha]:
                unbiased_count[alpha] += 1

mcpt_rows = []
for alpha in alpha_grid:
    alpha = float(alpha)
    mcpt_rows.append({
        "ridge__alpha": alpha,
        "original_cv_profit_factor": original_performance[alpha],
        "solo_count": solo_count[alpha],
        "unbiased_count": unbiased_count[alpha],
        "solo_pval": solo_count[alpha] / NREPS,
        "unbiased_pval": unbiased_count[alpha] / NREPS
    })

mcpt_df = pd.DataFrame(mcpt_rows).sort_values("original_cv_profit_factor", ascending=False)
mcpt_df.to_csv("mcpt_ridgereg_PROFITFACTOR.csv", index=False)

# Select best alpha by original (unpermuted) CV Profit Factor
best_row = mcpt_df.iloc[0]
best_alpha = float(best_row["ridge__alpha"])
best_cv_score = float(best_row["original_cv_profit_factor"])

print("Best parameters : {}".format({"ridge__alpha": best_alpha}))
print("Best cross-validation mean Profit Factor : {:.6f}".format(best_cv_score))
print("MCPT permutation method: block permutation of retFut1 (block_size={})".format(BLOCK_SIZE))
print("MCPT solo p-value (best alpha)      : {:.6f}".format(float(best_row["solo_pval"])))
print("MCPT unbiased p-value (best alpha)  : {:.6f}".format(float(best_row["unbiased_pval"])))

# Also store the “plain” grid-search-like results (unpermuted performances)
results = pd.DataFrame(orig_rows).sort_values("original_cv_profit_factor", ascending=False)
results.to_csv("results_ridgereg_PROFITFACTOR.csv", index=False)

# Fit best model on full training set (real y_train, not permuted)
pipe.set_params(ridge__alpha=best_alpha)
pipe.fit(X_train_values, y_train_values)

# --------------------------------------------------------------------------------------
# Train set performance
# --------------------------------------------------------------------------------------
positions = np.where(pipe.predict(x_train.values) > 0, 1, -1)
dailyRet = positions * df_train.retFut1.values
dailyRet = np.nan_to_num(dailyRet)

cumret = pd.Series(np.cumprod(dailyRet + 1) - 1, index=df_train.index)

plt.figure(1)
plt.plot(cumret.index, cumret.values)
plt.title('Cross-validated RidgeRegression on currency: train set')
plt.ylabel('Cumulative Returns')
plt.xlabel('Date')
plt.savefig(r'Results/%s.png' % ("TrainCumulative"))

cagr = (1 + cumret.iloc[-1]) ** (ANNUALIZATION / len(cumret)) - 1
maxDD, maxDDD = fAux.calculateMaxDD(cumret.values)
ratio = (ANNUALIZATION ** 0.5) * np.mean(dailyRet) / np.std(dailyRet)

print(
    'In-sample: CAGR={:0.6} Sharpe ratio={:0.6} maxDD={:0.6} maxDDD={:d} Calmar ratio={:0.6}\n'
    .format(cagr, ratio, maxDD, int(maxDDD), -cagr / maxDD if maxDD != 0 else np.nan)
)

# --------------------------------------------------------------------------------------
# Test set performance
# --------------------------------------------------------------------------------------
positions2 = np.where(pipe.predict(x_test.values) > 0, 1, -1)
dailyRet2 = positions2 * df_test.retFut1.values
dailyRet2 = np.nan_to_num(dailyRet2)

cumret2 = pd.Series(np.cumprod(dailyRet2 + 1) - 1, index=df_test.index)

plt.figure(2)
plt.plot(cumret2.index, cumret2.values)
plt.title('Cross-validated RidgeRegression on currency: test set')
plt.ylabel('Cumulative Returns')
plt.xlabel('Date')
plt.savefig(r'Results/%s.png' % ("TestCumulative"))

rho, pval = spearmanr(y_test.values.ravel(), pipe.predict(x_test.values))  # Spearman rank correlation

cagr2 = (1 + cumret2.iloc[-1]) ** (ANNUALIZATION / len(cumret2)) - 1
maxDD2, maxDDD2 = fAux.calculateMaxDD(cumret2.values)
ratio2 = (ANNUALIZATION ** 0.5) * np.mean(dailyRet2) / np.std(dailyRet2)

print(
    'Out-of-sample: CAGR={:0.6} Sharpe ratio={:0.6} maxDD={:0.6} '
    'maxDDD={:d} Calmar ratio={:0.6}  Rho={:0.6} PVal={:0.6}\n'
    .format(cagr2, ratio2, maxDD2, int(maxDDD2), -cagr2 / maxDD2 if maxDD2 != 0 else np.nan, rho, pval)
)
