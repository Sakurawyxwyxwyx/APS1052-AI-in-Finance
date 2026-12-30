#install: category_encoders and pywavelets are in the pip: section of py3.11_AI_EXTENDED.yml
#(or, in an existing env: pip install category-encoders==2.11.2 pywavelets==1.9.0)
import os
import sys
import warnings
warnings.simplefilter('ignore')

_WORK_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(_WORK_DIR, 'Results_rfc_target_encoded')
os.makedirs(RESULTS_DIR, exist_ok=True)
if _WORK_DIR not in sys.path:
    sys.path.insert(0, _WORK_DIR)

import numpy as np
import pandas as pd
import fAux
import matplotlib.pyplot as plt
import seaborn as sns
import talib as ta
from category_encoders import TargetEncoder

np.random.seed(1) #to fix the results
rs = 2
SEED = 1 #random_state of the random forest (reproducible trees)

"""
Fill in the missing code. The lines with missing code have the string "#####" or '*'
"INSTRUCTIONS" comments explain how to fill in the mising code.
the outputfile.txt has the printouts from the program.
Your results should be similar within reason, if not, re-run the program,
since we are using RandomizedSearchCV, meaning there is some randomness involved.
Actually, we added np.random.seed() to fix the results, so you can check them.

You will be filling in code in two types of models:
1. a regression model and
2. a classification model.

Most of the time, because of similarities,
you can cut and paste from one model to the other.
But in a few instances, you cannot do this, so
you need to pay attention.
Also, in some cases,
you will find a "hint" for a solution 
in one of the two scripts (regression or classification)
that you can use as inspiration for the other.

This double task gives you the opportunity to look at the results
in both regression and classification approaches.

At the bottom, you will find some questions that we pose.
You do not need to write and turn in the answer to these questions,
but we strongly recommend you find out the answers to them.

"""

"""
IMPORTANT: 
install category_encoders:<py37>conda install -c conda-forge category_encoders
install pywavelets:<py37>conda install pywavelets

In this homework you will implement a RandomForestClassifier
You will process the window inputs with two new functions:
a wavelet smoother (read Wavelets.pdf)
a target encoder (newly installed)
In addition, you will process the inputs with:
a talib optimizer
an imputer

Target encoding is the process of replacing a categorical value with the mean of the target variable.
We are using a target encoder for the date time features because
scikit-learn trees and tree ensembles CAN be negatively affected by the presence of deep categorical variables.
Explanations:
https://archive.is/9PvdZ
https://archive.is/U3ZNy
    
Official websites:
Read: https://archive.is/YGeoQ 
Read: https://archive.is/hACoX

"""

ANNUALIZATION = 252 * 8 #8 H3 bars per trading day

#True: target-encode the categorical features hour/day; False (default): use them as raw integer codes
USE_TARGET_ENCODING = True

file_path = os.path.join(RESULTS_DIR, 'outputfile.txt')
sys.stdout = open(file_path, "w")

#df = pd.read_csv('EURUSD_H3_200001030000_202107201800.csv', sep='\t')
#df = pd.read_csv('GBPUSD_H3_200001030000_202107201800.csv', sep='\t')
#df = pd.read_csv('NZDUSD_H3_200001030000_202107201800.csv', sep='\t')
df = pd.read_csv(os.path.join(_WORK_DIR, 'USDCAD_H3_200001030000_202107201800.csv'), sep='\t')
#df = pd.read_csv('USDCHF_H3_200001030000_202107201800.csv', sep='\t')

df['<DATETIME>'] = pd.to_datetime(df['<DATE>'] + ' ' + df['<TIME>'])
df = df.set_index('<DATETIME>')
df.drop(['<TIME>'], axis=1, inplace=True)
df.drop(['<DATE>'], axis=1, inplace=True)

#save the open for white reality check
openp = df['<OPEN>'].copy()

#train/test split by integer row position
TRAIN_START, TRAIN_END, TEST_END = 0, 10000, 12000


window_features = []
#buld the best window features after the exploratory data analysis:
for n in list(range(1,15)):
    name = 'ret' + str(n)
    window_features.append(name)
    df[name] = df["<OPEN>"].pct_change(periods=n) #for trading with open


#build date-time features
#(pandas 2.x returns int32 here; cast to int64 so select_dtypes(include=['int64']) below finds them)
df["hour"] = df.index.hour.values.astype('int64')
df["day"] = df.index.dayofweek.values.astype('int64')

#build target assuming we know today's open
df['retFut1'] = df['<OPEN>'].pct_change(1).shift(-1).fillna(0) #if you enter the trade immediately after the open

#transform the target
#you have the option of a 3 label target or a 2 label target
#(the quantiles are computed on the training rows only)

#2 label target
#df['retFut1_categ']=0
#df.loc[df['retFut1']>df['retFut1'].iloc[TRAIN_START:TRAIN_END].quantile(q=0.51),'retFut1_categ']=1

#3 label target gets better results
df['retFut1_categ']=0
df.loc[df['retFut1']>df['retFut1'].iloc[TRAIN_START:TRAIN_END].quantile(q=0.66),'retFut1_categ']=1
df.loc[df['retFut1']<df['retFut1'].iloc[TRAIN_START:TRAIN_END].quantile(q=0.34),'retFut1_categ']=-1

#always check to see that the labels occur in equal numbers
dfgroups = df.groupby("retFut1_categ").count() #if they do not, use "balanced" parameter in the estimator(see below)

#Since we are trading right after the open,
#we only know yesterday's  high low close volume spread etc.
df['<HIGH>'] = df['<HIGH>'].shift(1)
df['<LOW>'] = df['<LOW>'].shift(1)
df['<CLOSE>'] = df['<CLOSE>'].shift(1)
df['<VOL>'] = df['<VOL>'].shift(1)
df['<SPREAD>'] = df['<SPREAD>'].shift(1)

#Build some Ta-lib features, with n=10, RSI and ADX are re-computed with an optimized timeperiod in the pipeline.
#All features are LEVEL-FREE (returns, ratios, oscillators): price levels drift without bound, so test prices can
#lie outside the training range (train <OPEN> 1.25-1.62, test 1.16-1.27), where a forest can only treat them as
#"lowest price seen". The prices themselves are still inputs to the RSI/ADX step, but are dropped before the forest.
n=10
df['RSI']=ta.RSI(np.array(df['<CLOSE>']), timeperiod=n) #you can change this to <OPEN> since we are trading the open
sma = df['<CLOSE>'].rolling(window=n).mean()
sar = ta.SAR(np.array(df['<HIGH>']),np.array(df['<LOW>']), 0.2,0.2)
df['Corr']= df['<CLOSE>'].rolling(window=n).corr(sma)
df['ADX']=ta.ADX(np.array(df['<HIGH>']),np.array(df['<LOW>']), np.array(df['<OPEN>']), timeperiod =n)
df['DSMA'] = df['<OPEN>'] / sma - 1 #distance of the open from the moving average, in %
df['DSAR'] = df['<OPEN>'] / sar - 1 #distance of the open from the parabolic SAR, in %
df['OC'] = df['<OPEN>'] / df['<CLOSE>'] - 1 #gap return: yesterday's close to today's open
#(open-to-open return = ret1, so it is not added again)
#VOL: 500-bar rolling volatility of open-to-open returns (uses opens up to today's, so no look-ahead).
#min_periods=50 so the first 500 bars don't all become 0 after the fillna below (a fake "zero-vol" regime).
df['VOL'] = df['<OPEN>'].pct_change(fill_method=None).rolling(window=500, min_periods=50).std()
df.fillna(0, inplace=True)

#select the features (by dropping)
cols_to_drop = ["<TICKVOL>","<VOL>","<SPREAD>"]  #optional
df_filtered = df.drop(cols_to_drop, axis=1)

#distribute the df data into X inputs and y target
X = df_filtered.drop(['retFut1', 'retFut1_categ'], axis=1)
y = df_filtered[['retFut1_categ']]

#select the samples
x_train = X.iloc[TRAIN_START:TRAIN_END]
x_test = X.iloc[TRAIN_END:TEST_END]

y_train = y.iloc[TRAIN_START:TRAIN_END]
y_test = y.iloc[TRAIN_END:TEST_END]

df_train = df_filtered.iloc[TRAIN_START:TRAIN_END]
df_test = df_filtered.iloc[TRAIN_END:TEST_END]


##########################################################################################################################

#set up the grid search and fit
from sklearn.model_selection import GridSearchCV
from sklearn.model_selection import RandomizedSearchCV
from sklearn.metrics import accuracy_score
from sklearn.pipeline import Pipeline
import phik
from phik.report import plot_correlation_matrix
from scipy.special import ndtr
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import FunctionTransformer
from sklearn.metrics import matthews_corrcoef
from sklearn.ensemble import RandomForestClassifier
import detrendPrice
import WhiteRealityCheckFor1
import pywt
from numpy.lib.stride_tricks import sliding_window_view



def phi_k(y_true, y_pred):
    dfc = pd.DataFrame({'y_true': y_true, 'y_pred': y_pred})
    try:
        phi_k_corr = dfc.phik_matrix(interval_cols=[]).iloc[1,0]
        phi_k_sig  = dfc.significance_matrix(interval_cols=[]).iloc[1,0]
        phi_k_p_val = 1 - ndtr(phi_k_sig)
    except:
        phi_k_corr = 0
        phi_k_p_val = 0
    #print(phi_k_corr)
    print(phi_k_p_val)
    return phi_k_corr

#ph_k is supposed to be better than phi, provided here for comparison
def phi(y_true, y_pred):
    mcc = matthews_corrcoef(y_true,y_pred) #a.k.a. phi
    print (mcc)
    return mcc

#for optimizing the timeperiod of RSI and ADX
def RSI_ADX_optimizer(x, timeperiod=None):
    x = pd.DataFrame(x, columns=['<OPEN>','<HIGH>','<LOW>','<CLOSE>', 'RSI', 'ADX'])
    x['RSI'] =ta.RSI(np.array(x['<OPEN>']), timeperiod=timeperiod)
    x['ADX'] = ta.ADX(np.array(x['<HIGH>']),np.array(x['<LOW>']), np.array(x['<OPEN>']), timeperiod=timeperiod)
    x=x.fillna(0)
    return x

#CAUSAL wavelet smoother: the smoothed value at bar t is computed ONLY from the trailing window of bars
#t-window+1..t: denoise the window (threshold = scale * max of that window) and keep its last reconstructed value.
#(Smoothing a whole column at once would mix future bars into bar t: look-ahead bias.)
#The first window-1 bars of a block don't have a full window and are left unsmoothed.
#mode='symmetric' rather than 'per': 'per' would wrap the window's start around to its end, distorting the last value.
def wavelet_smoother(x_train, scale=None, window=64):
        wavelet = "db6"
        x_train = pd.DataFrame(x_train)
        df_wavelets = x_train.copy().astype(float)
        if len(x_train) < window:
            return df_wavelets.fillna(0)

        for j, i in enumerate(x_train.columns):
            signal = x_train[i].to_numpy(dtype=float)
            windows = sliding_window_view(signal, window) #row k = signal[k : k+window], all rows denoised at once
            coefficients = pywt.wavedec(windows, wavelet, mode='symmetric', axis=1)
            thresholds = scale * windows.max(axis=1, keepdims=True) #one threshold per window, from past data only
            coefficients[1:] = [pywt.threshold(c, value=thresholds, mode='soft') for c in coefficients[1:]]
            reconstructed = pywt.waverec(coefficients, wavelet, mode='symmetric', axis=1)
            df_wavelets.iloc[window-1:, j] = reconstructed[:, window-1] #last point of each window = bar t

        df_wavelets = df_wavelets.fillna(0)
        return df_wavelets

#positions from the 3-class prediction, HOLD-ON-MIDDLE rule:
#  predicted +1 (up)     -> go/stay long  (+1)
#  predicted -1 (down)   -> go/stay short (-1)
#  predicted  0 (middle) -> keep the previous position (no trade); flat (0) only before the first up/down prediction
#Why: the 3-level target exists to give the model a "no clear direction" answer (the middle class). The original
#rule (+1 if up, else -1) treated "middle" as "down", which wastes that information and made the strategy short
#~2/3 of the time. Holding the last up/down view uses the middle class as "no change": the strategy is long/short
#roughly half the time each, and trades ~19% less (fewer position changes). It uses only current and past
#predictions (no look-ahead). Flat-on-middle (position 0) is the other natural use of the middle class.
#Evidence (walk-forward 2005-2021, yearly refit, no costs; 18 position rules x refit/no-refit compared with
#Hansen's SPA): the model's skill survives the multiple-testing correction (SPA p ~0.002 vs. zero), but no rule,
#hold-on-middle included, is significantly better than the original +1/-1 rule (SPA p ~0.85). So hold-on-middle
#is chosen for the reasons above, not because it was shown to forecast better.
def hold_on_middle(predictions):
    pos = pd.Series(predictions, dtype=float).replace(0, np.nan) #middle -> "no new signal"
    return pos.ffill().fillna(0).astype(int).values              #carry the last up/down signal forward


#myscorer= "accuracy"  #same as None;
#myscorer = make_scorer(phi_k, greater_is_better=True)
myscorer="f1_macro"
#my_scorer="f1_weighted"
#myscorer = make_scorer(phi, greater_is_better=True)

"""
INSTRUCTIONS
make sure that TimeSeriesSplit is being activated during RandomizedSearchCV and GridSearchCV
to preserve the chronological order of the input series during the construction of the folds.
TimeSeriesSplit is documented here:
https://archive.is/8FZtM
Change the value of split from split=5 to the split created by TimeSeriesSplit with
n_splits set to 5 and max_train_size set to 2000.

"""
#when using smoother, use TimesSeriesSplit
split = TimeSeriesSplit(n_splits=5, max_train_size=2000) #fixed size window

"""
INSTRUCTIONS
wrap the custom RSI_ADX_optimizer and the custom wavelet_smoother in a FunctionTransformer object
so as to provide these functions with a fit_transform method.
Add feature_names_out='one-to-one' as the second argument of FunctionTransformer.
Do the same for the target_encoder method.
Add feature_names_out='one-to-one' as the second argument of FunctionTransformer (again)
"""

#feature_names_out='one-to-one': output columns keep their input names (needed for the pandas output below)
#feature_names_out is keyword-only in scikit-learn 1.6. Default kw_args are replaced
#by the parameter grid during the search.
rsiadx = FunctionTransformer(RSI_ADX_optimizer, feature_names_out='one-to-one', kw_args={'timeperiod': 10})
waveletsmoother = FunctionTransformer(wavelet_smoother, feature_names_out='one-to-one', kw_args={'scale': 0.5})
#target encoding as a fitted pipeline step: it learns the hour/day target means on the training (fold) rows only
#and applies them to new data
targetencoder = TargetEncoder(cols=['hour', 'day'])

print(x_train.dtypes)
categorical_features = list(x_train.select_dtypes(include=['int64']).columns)
numeric_features = list(x_train.select_dtypes(include=['float64']).columns)
all_features = list(x_train.columns)
talib_features = ['<OPEN>','<HIGH>','<LOW>','<CLOSE>','RSI', 'ADX']
level_features = ['<OPEN>','<HIGH>','<LOW>','<CLOSE>']

#Columns are selected BY NAME: every ColumnTransformer outputs its selected columns first and the passthrough
#remainder after them, so column POSITIONS change from step to step. Each step therefore outputs a pandas DataFrame
#that keeps the original column names (set_output + verbose_feature_names_out=False).
def named_ct(name, transformer, columns):
    return ColumnTransformer(transformers=[(name, transformer, columns)], remainder='passthrough',
                             verbose_feature_names_out=False).set_output(transform='pandas')

if USE_TARGET_ENCODING:
    encoder = named_ct('targetenc', targetencoder, all_features)
else:
    encoder = 'passthrough' #no encoding: hour/day stay as raw integer codes
imputer = named_ct('imp', SimpleImputer(strategy='constant', fill_value=0), numeric_features)
smoother = named_ct('wav', waveletsmoother, window_features)
talib = named_ct('rsiadx', rsiadx, talib_features)
#the price levels are inputs to the RSI/ADX step, but not model features: drop them after it
leveldropper = ColumnTransformer(transformers=[('levels', 'drop', level_features)], remainder='passthrough',
                                 verbose_feature_names_out=False).set_output(transform='pandas')

#rfc = RandomForestClassifier(class_weight='balanced', random_state=SEED) #to balance the label categories, if they do not occur in equal numbers
rfc = RandomForestClassifier(random_state=SEED)

"""
INSTRUCTIONS
#Define your pipeline with the following steps in order:
encoder
imputer
talib
leveldropper
"""

pipe = Pipeline(steps=[
    ('encoder', encoder),
    ('imputer', imputer),
    ('t3', smoother),
    ('t4', talib),
    ('leveldropper', leveldropper),
    ('rfc', rfc),
])

n_estimators_rs = [100,600]
timeperiod_rs = [{'timeperiod': 5},{'timeperiod': 10},{'timeperiod': 15}]
scales_rs = [{'scale': .5},{'scale': .1}]

#Define your param_grid dictionary
param_grid = {'t4__rsiadx__kw_args': timeperiod_rs,'t3__wav__kw_args':  scales_rs, 'rfc__n_estimators': n_estimators_rs}


grid_search = RandomizedSearchCV(pipe, param_grid, cv=split, scoring=myscorer, random_state=rs)
#grid_search = GridSearchCV(pipe, param_grid, cv=split, scoring=myscorer, return_train_score=True)

grid_search.fit(x_train, y_train.values.ravel())

best_parameters = grid_search.best_params_
best_model = grid_search.best_estimator_


print("USE_TARGET_ENCODING =", USE_TARGET_ENCODING)
print("Best parameters : {}".format(best_parameters))
#print('Best estimator {}'.format(best_model))
print("Best cross-validation score : {:.2f}".format(grid_search.best_score_*100))

#random forest (impurity-based) feature importances of the best model, by feature name
rfc_fitted = best_model.named_steps['rfc']
importance = pd.DataFrame({'feature_name': rfc_fitted.feature_names_in_, 'importance': rfc_fitted.feature_importances_})
importance = importance.sort_values('importance', ascending=False).reset_index(drop=True)
print("Feature importances (rank, name, importance):")
print(importance.to_string())

results = pd.DataFrame(grid_search.cv_results_)

#print(results.T)
results.to_csv(os.path.join(RESULTS_DIR, 'results_rfc.csv'))



#########################################################################################################################

# Train set
# Make "predictions" on training set (in-sample)
positions = hold_on_middle(grid_search.predict(x_train)) #POSITIONS


dailyRet = pd.Series(positions).fillna(0).values * df_train.retFut1 #for trading right after the open

dailyRet = dailyRet.fillna(0)

cumret = np.cumprod(dailyRet + 1) - 1


plt.figure(1)
plt.plot(cumret.index, cumret)
plt.title('Cross-validated RFC on currency: train set')
plt.ylabel('Cumulative Returns')
plt.xlabel('Date')
#plt.show()
plt.savefig(os.path.join(RESULTS_DIR, 'TrainCumulative.png'))


cagr = (1 + cumret.iloc[-1]) ** (ANNUALIZATION / len(cumret)) - 1
maxDD, maxDDD = fAux.calculateMaxDD(cumret.values)
ratio = np.sqrt(ANNUALIZATION) * np.mean(dailyRet) / np.std(dailyRet)
print (('In-sample: CAGR={:0.6} Sharpe ratio={:0.6} maxDD={:0.6} maxDDD={:d} Calmar ratio={:0.6}\n'\
).format(cagr, ratio, maxDD, maxDDD.astype(int), -cagr/maxDD))

# Test set
# Make "predictions" on test set (out-of-sample)
positions2 = hold_on_middle(grid_search.predict(x_test)) #POSITIONS


dailyRet2 = pd.Series(positions2).fillna(0).values * df_test.retFut1 #for trading right after the open
dailyRet2 = dailyRet2.fillna(0)

cumret2 = np.cumprod(dailyRet2 + 1) - 1

plt.figure(2)
plt.plot(cumret2.index, cumret2)
title = 'Cross-validated RFC on currency: test set'
plt.title(title)
plt.ylabel('Cumulative Returns')
plt.xlabel('Date')
#plt.show()
plt.savefig(os.path.join(RESULTS_DIR, 'TestCumulative.png'))

#metrics
acc_score = accuracy_score(y_test.values.ravel(), grid_search.predict(x_test))

#If this figure does not plot correctly select the lines and press F9 again
arr1 = y_test.values.ravel()
arr2 = grid_search.predict(x_test)
dfc = pd.DataFrame({'y_true': arr1, 'y_pred': arr2})
phi_k_corr = dfc.phik_matrix(interval_cols=[]).iloc[1,0]
significance_overview = dfc.significance_matrix(interval_cols=[])
phi_k_sig  = dfc.significance_matrix(interval_cols=[]).iloc[1,0]
phi_k_p_val = 1 - ndtr(phi_k_sig)
plot_correlation_matrix(significance_overview.fillna(0).values,
                        x_labels=significance_overview.columns,
                        y_labels=significance_overview.index,
                        vmin=-5, vmax=5, title="Significance of the coefficients",
                        usetex=False, fontsize_factor=1.5, figsize=(7, 5))
plt.tight_layout()
#plt.show()
plt.savefig(os.path.join(RESULTS_DIR, 'PhikSignificance.png'))

cagr = (1 + cumret2.iloc[-1]) ** (ANNUALIZATION / len(cumret2)) - 1
maxDD, maxDDD = fAux.calculateMaxDD(cumret2.values)
ratio = np.sqrt(ANNUALIZATION) * np.mean(dailyRet2) / np.std(dailyRet2)
print (('Out-of-sample: CAGR={:0.6} Sharpe ratio={:0.6} maxDD={:0.6} maxDDD={:d} Calmar ratio={:0.6}  phi_k_corr={:0.6} phi_k_p_val={:0.6}  accuracy_score={:0.6}\n'\
).format(cagr, ratio, maxDD, maxDDD.astype(int), -cagr/maxDD, phi_k_corr, phi_k_p_val, acc_score))


#plot the residuals
true_y = y_test.values.ravel()
pred_y = grid_search.predict(x_test)
residuals = np.subtract(true_y, pred_y)

from scipy.stats import norm
from statsmodels.graphics.tsaplots import plot_acf
fig, axes = plt.subplots(ncols=2, figsize=(14,4))
sns.histplot(residuals, stat='density', ax=axes[0], label='Residuals')
mu, sigma = norm.fit(residuals)
xs = np.linspace(residuals.min(), residuals.max(), 200)
axes[0].plot(xs, norm.pdf(xs, mu, sigma), color='k', label='Normal fit')
axes[0].set_xlabel('Residuals')
axes[0].set_title('Residual Distribution')
axes[0].legend()
plot_acf(residuals, lags=10, zero=False, ax=axes[1], title='Residual Autocorrelation')
axes[1].set_xlabel('Lags')
sns.despine()
fig.tight_layout();
#plt.show()
plt.savefig(os.path.join(RESULTS_DIR, 'ResidualDistribution.png'))
plt.close("all")

#Residual autocorrelation
#If the p-value of the test is greater than the required significance (>0.05), residuals are independent
import statsmodels.api as sm
lb = sm.stats.acorr_ljungbox(residuals, lags=[10], boxpierce=False)
print("Ljung-Box test p-value", lb['lb_pvalue'].iloc[0])

#white reality check
open_test = openp.iloc[TRAIN_END:TEST_END].reset_index(drop=True) #0..n-1 index, aligned with pd.Series(positions2)
detrended_open = detrendPrice.detrendPrice(open_test)
#Row t: detrended price change D[t+1]-D[t] = (P[t+1]-P[t]) - trend slope, divided by the ACTUAL price P[t]
#(the price at the start of the return, as in retFut1 = P[t+1]/P[t]-1).
#Do NOT use detrended_open.pct_change(): it divides by the detrended level D[t], which detrendPrice shifts to a
#minimum just above 0, inflating the bar returns 16x-310x unevenly and pushing the test's p-value towards 1.
detrended_retFut1 = (detrended_open.diff().shift(-1) / open_test).fillna(0)
detrended_syst_rets = detrended_retFut1 * pd.Series(positions2).fillna(0)
np.random.seed(1) #reproducible bootstrap
WhiteRealityCheckFor1.bootstrap(detrended_syst_rets)
#plt.show()
plt.savefig(os.path.join(RESULTS_DIR, 'WhiteRealityCheck.png'))
plt.close("all")


plt.figure(figsize=(10, 5))
importance_plot = sns.barplot(x=importance['feature_name'], y=importance['importance'], data=importance,orient='v',dodge=False,order=importance.sort_values('importance',ascending=False).feature_name)
for item in importance_plot.get_xticklabels(): #rotate the x labels by 90 degrees to avoid text overlapping
    item.set_rotation(90)
plt.tight_layout()
#plt.show()
plt.savefig(os.path.join(RESULTS_DIR, 'Importances.png'))


"""
INSTRUCTIONS:
set USE_TARGET_ENCODING = True and run the model again (no need to fill in #####)
Are the results better? Answer the question and save as Answer.txt in Results_rfc
TO SEE WHAT TARGET ENCODING IS DOING:
Read: https://archive.is/YGeoQ
Read: https://archive.is/hACoX

# use target encoding to encode two categorical features
enc = TargetEncoder(cols=['hour', 'day'])

# transform the datasets
x_train_out = enc.fit_transform(x_train, y_train)
"""

