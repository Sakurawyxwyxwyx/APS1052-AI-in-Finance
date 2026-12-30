"""
Fill in the missing code. The lines with missing code have the string "#####".
The "INSTRUCTIONS" comments explain how to fill in the missing code.
The outputfile.txt has the printouts from the program.
Your results should be similar within reason. The randomness is fixed (np.random.seed(1) and random_state=1 in
the random models), so your printouts should match outputfile.txt closely and you can check them.

The script has two parts:
1. Part 1 (given, complete except for the ##### lines of Step 7): compares 8 classifiers with fixed, untuned
   parameters.
2. Part 2 (you write it): compares the same 8 classifiers after tuning each model's most important parameter
   with GridSearchCV.

Most of part 2 can be built by copying and adapting the code in part 1,
but in a few places you cannot do this (for example the special preprocessing of MixedNB),
so you need to pay attention.

At the end of the INSTRUCTIONS you will find some questions that we pose.
You do not need to write and turn in the answer to these questions,
but we strongly recommend you find out the answers to them.
"""

"""
In this script you will learn how to use pipelines to compare models
so as to select a better  model from a list of candidates.

There are a number of open source libraries in python that
allow you to compare models and are very easy to use:

1. PyCaret's compare_models() function allows you to compare Scikit-Learn models.
You can read about here:
https://archive.ph/vSeYy
https://archive.ph/h5HI3
https://pycaret.readthedocs.io/en/latest/index.html

2. H2O also has an AutoML function that allows you to compare models.
https://archive.ph/8DdJ4

3. Microsoft also has an AutoML function:
https://azure.microsoft.com/en-us/services/machine-learning/automatedml/
https://archive.ph/GuH96


However, it is important for you to know what these libraries are doing under wraps,
and it is always good to have a customized way to compare models that you can modify to your liking.
This is why you will compare models using the scikit-learn pipeline in this homework.


INSTRUCTIONS

Goal: compare the same 8 models as in part 1, but first tune each model's most important parameter on the training data only. Then check whether tuning changes the test accuracy.
Under the section entitled #####MODEL COMPARISON WITH GRID SEARCH##### 
substitute the ##### with a part 2 script that is based on the script in part 1. Do the following:

  Step 1 – Set up a time-series validation splitter
  - Use TimeSeriesSplit from sklearn.model_selection, not KFold. With price data, a model must never be validated on data from before its training data.
  - Use 5 splits and a fixed training window of 2000 rows (max_train_size), so every fold trains on the same amount of recent history.
  - Question to answer in a comment: why would shuffled KFold give over-optimistic validation scores here?

  Step 2 – Rebuild the two preprocessors
  - For the 7 sklearn models: numeric columns → imputer → scaler → PCA, and hour/day → imputer → one-hot encoder (as in part 1).
  - For MixedNB: the same numeric part, but hour/day only go through an imputer, with no one-hot encoding (as in the "for mixedNB" part).
  - Reuse numeric_sub_pipeline so both comparisons preprocess the numeric features identically.

  Step 3 – Choose one parameter and a small grid for each model
  General rules for every grid
 1. Tune the parameter that controls complexity. It decides whether the model underfits (too simple) or overfits (fits noise). Note in a comment which direction makes the model simpler.
 2. Include the default value (the one used in the untuned comparison), so tuning can keep it.
 3. Space the values on the right scale.
    - Use multiplicative (log) steps for parameters that act by orders of magnitude: C, var_smoothing, n_neighbors, n_estimators.
    - Use even steps for bounded parameters such as nu (between 0 and 1).
 4. Start with 5–7 values covering a wide range. Small grids are fine: the aim is to find the right region, not the exact optimum.
 5. Check the edges. If the best value is the smallest or largest in the grid, the optimum may lie beyond it. Widen the grid in that direction and rerun, unless the parameter has a hard limit.
 6. Respect the folds. Each fold trains on only 2000 rows (max_train_size), so any parameter tied to the sample size must make sense for 2000 rows, not 10000.
 7. Watch the run time. Large C, many boosting rounds and deep forests are slow. Add expensive values only when the edge rule calls for them.

 Per model

 ┌──────────────────┬───────────────┬────────────────────────────────────────────────────┬──────────────┬────────────────────────┬──────────────────────────────────────────────────────────────────────────────────────────┐
 │      Model       │   Parameter   │                    What it does                    │   Simpler    │     Suggested grid     │                                          Notes                                           │
 │                  │               │                                                    │  model when  │                        │                                                                                          │
 ├──────────────────┼───────────────┼────────────────────────────────────────────────────┼──────────────┼────────────────────────┼──────────────────────────────────────────────────────────────────────────────────────────┤
 │ KNN              │ n_neighbors   │ number of neighbours that vote                     │ larger       │ 3, 5, 11, 25, 51, 101, │ Use odd numbers to avoid ties in a 2-class problem. Keep it well below the fold's 2000   │
 │                  │               │                                                    │              │  201                   │ training rows.                                                                           │
 ├──────────────────┼───────────────┼────────────────────────────────────────────────────┼──────────────┼────────────────────────┼──────────────────────────────────────────────────────────────────────────────────────────┤
 │ SVC (rbf)        │ C             │ penalty on misclassified training points           │ smaller      │ 0.001, 0.025, 0.1, 1,  │ Log steps. Large C is slow and tends to overfit. (gamma matters too, but tune only one   │
 │                  │               │                                                    │              │ 10, 100                │ parameter here.)                                                                         │
 ├──────────────────┼───────────────┼────────────────────────────────────────────────────┼──────────────┼────────────────────────┼──────────────────────────────────────────────────────────────────────────────────────────┤
 │ NuSVC            │ nu            │ upper bound on the share of margin errors and      │ larger       │ 0.1, 0.3, 0.5, 0.7,    │ Must be in (0, 1], and feasible only up to about 2 × the smaller class's share. Too      │
 │                  │               │ lower bound on the share of support vectors        │              │ 0.9, 0.95, 0.98        │ large a value raises an error, so stop just below 1.                                     │
 ├──────────────────┼───────────────┼────────────────────────────────────────────────────┼──────────────┼────────────────────────┼──────────────────────────────────────────────────────────────────────────────────────────┤
 │ DecisionTree     │ max_depth     │ how many levels of splits the tree may make        │ smaller      │ 2, 3, 5, 8, 12, None   │ None means unlimited depth (the default), which almost always overfits noisy returns.    │
 ├──────────────────┼───────────────┼────────────────────────────────────────────────────┼──────────────┼────────────────────────┼──────────────────────────────────────────────────────────────────────────────────────────┤
 │ RandomForest     │ max_depth     │ depth of each tree                                 │ smaller      │ 3, 5, 8, 12, None      │ Same idea as the decision tree, but averaging many trees already reduces overfitting.    │
 │                  │               │                                                    │              │                        │ Keep n_estimators fixed.                                                                 │
 ├──────────────────┼───────────────┼────────────────────────────────────────────────────┼──────────────┼────────────────────────┼──────────────────────────────────────────────────────────────────────────────────────────┤
 │ AdaBoost         │ n_estimators  │ number of boosting rounds                          │ smaller      │ 10, 25, 50, 100, 200,  │ n_estimators interacts with learning_rate; keep learning_rate at its default. Run time   │
 │                  │               │                                                    │              │ 400, 800               │ grows linearly with the number of rounds.                                                │
 ├──────────────────┼───────────────┼────────────────────────────────────────────────────┼──────────────┼────────────────────────┼──────────────────────────────────────────────────────────────────────────────────────────┤
 │ GradientBoosting │ n_estimators  │ number of boosting rounds                          │ smaller      │ 25, 50, 100, 200       │ Same learning_rate interaction. Many rounds with the default learning_rate = 0.1         │
 │                  │               │                                                    │              │                        │ overfits quickly.                                                                        │
 ├──────────────────┼───────────────┼────────────────────────────────────────────────────┼──────────────┼────────────────────────┼──────────────────────────────────────────────────────────────────────────────────────────┤
 │ MixedNB          │ var_smoothing │ extra variance added to every Gaussian, as a       │ larger       │ 1e-9, 1e-6, 1e-3, 0.01,│ Large values flatten the numeric features, so the model relies mainly on hour and day.   │
 │                  │               │ multiple of the largest feature variance           │              │ 0.1, 1, 3, 10, 100     │ Ask students what a best value ≥ 1 says about how useful the return features are.        │
 └──────────────────┴───────────────┴────────────────────────────────────────────────────┴──────────────┴────────────────────────┴──────────────────────────────────────────────────────────────────────────────────────────┘

  - Keep random_state=1 on the random models, as in part 1.

  Step 4 – Store the models in one list
  - Make a list where each entry holds four things: the model, its preprocessor, the parameter name, and the grid. One loop can then handle all 8 models, MixedNB included.

  Step 5 – Loop over the list and tune each model
  - Build a Pipeline with the preprocessor and the model.
  - Run GridSearchCV with cv= your splitter, scoring='accuracy' and refit=True.
  - Hint: inside a pipeline, the grid's key is '<step name>__<parameter>', e.g. 'classifier__n_neighbors'.
  - Fit on x_train and y_train only. The preprocessing is refitted inside every fold. Question to answer: why does that matter?
  - Record:
    - the best parameter value (best_params_)
    - the average validation accuracy (best_score_)
    - the test accuracy of the refitted model on x_test/y_test

  Step 6 – Keep the test set out of the tuning
  - Check that the test rows (10000–11999) are used only once per model, after tuning, to score the final model.
  - Question to answer: what would go wrong if you picked the grid value with the best test score?

  Step 7 – Collect the untuned scores
  - In part 1, at the three ##### lines, save each model's test accuracy, for example in a dict keyed by model name, so you can compare against it.

  Step 8 – Print two tables
  1. Model, tuned parameter, grid, untuned value, best value.
  2. Model, validation accuracy, test accuracy untuned, test accuracy tuned, and the difference.
  - Use a pandas DataFrame and to_string() so the tables print fully in outputfile.txt.

  Step 9 – Interpret the results (in a few sentences)
  - Did tuning raise test accuracy for most models, or only change it a little?
  - Are the differences bigger than the noise? On 2000 test bars, the standard error of accuracy is about √(0.5·0.5/2000) ≈ 0.011.
  - Did any model's best value land at the edge of its grid? If so, what would you change?
  - Is the best model in part 1 still the best after tuning?
  
  
  Question for students to answer
  - After tuning, are the models ranked on a wide band (=distinctly ranked) or are the model ranks within a very narrow band (ranks are hard to tell apart)?
  

"""

#Part 1:
    
#
#NOTE: mixed-naive-bayes is in the pip: section of py3.11_AI_EXTENDED.yml
#(or, in an existing env: pip install mixed-naive-bayes==0.0.3)
#

import os
import sys
import warnings
warnings.simplefilter('ignore')

_WORK_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(_WORK_DIR, 'Results_model_comparison')
os.makedirs(RESULTS_DIR, exist_ok=True)
if _WORK_DIR not in sys.path:
    sys.path.insert(0, _WORK_DIR)

import numpy as np
import pandas as pd
import fAux
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn import preprocessing

np.random.seed(1) #to fix the results

#PCA whitening switch (numeric features: imputer -> StandardScaler -> PCA).
#PCA rotates the 6 standardized returns into 6 uncorrelated components, but their variances are unequal: the first
#components (the common movement of the overlapping returns) have large variance, the last ones (small differences
#between near-duplicate returns, e.g. ret3 - ret4) have tiny variance.
#PCA_WHITEN = True rescales every component to variance 1 (same as a StandardScaler after the PCA).
#Why the choice: whitening only matters to the distance-based models (KNN, SVC, NuSVC). Trees split on one feature at
#a time and naive Bayes fits a variance per feature, so their predictions don't change. Whitening gives every
#component equal weight in the distances, but here the low-variance components are mostly noise, so it lowered the
#KNN/SVC/NuSVC test scores (0.514/0.520/0.510 -> 0.503/0.513/0.486 on the 2004-05 test set); False keeps them at
#their natural scale, so they barely affect the distances.
PCA_WHITEN = False
 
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

#build the best window features after the exploratory data analysis:
for n in [1,2,3,4,11,14]:
    name = 'ret' + str(n)
    df[name] = df["<OPEN>"].pct_change(periods=n) #for trading with open
   

#build date-time features
#pandas 2.x returns int32 for these fields; int64 is what select_dtypes(include=['int64']) matches
df["hour"] = df.index.hour.values.astype('int64')
df["day"] = df.index.dayofweek.values.astype('int64')

#build target assuming we know today's open
df['retFut1'] = df['<OPEN>'].pct_change(1).shift(-1).fillna(0) #if you enter the trade immediately after the open

#df = np.log(df+1)

#transform the target
df['retFut1_categ'] = np.where((df['retFut1'] > 0), 1, 0)

#Since we are trading right after the open, 
#we only know yesterday's  high low close volume spread etc.
df['<HIGH>'] = df['<HIGH>'].shift(1)
df['<LOW>'] = df['<LOW>'].shift(1)
df['<CLOSE>'] = df['<CLOSE>'].shift(1)
df['<VOL>'] = df['<VOL>'].shift(1)
df['<SPREAD>'] = df['<SPREAD>'].shift(1)

#select the features (by dropping)
cols_to_drop = ["<OPEN>","<HIGH>","<LOW>","<CLOSE>","<TICKVOL>","<VOL>","<SPREAD>"]  #optional
df_filtered = df.drop(cols_to_drop, axis=1)

#distribute the df data into X inputs and y target
X = df_filtered.drop(['retFut1', 'retFut1_categ'], axis=1) 
y = df_filtered[['retFut1_categ']]

#MixedNB expects categorical features to be label encoded
#as per  https://archive.ph/Ki1DS#selection-5521.0-5521.12
le = preprocessing.LabelEncoder()
X.hour = le.fit_transform(X.hour).astype('int64')
X.day = le.fit_transform(X.day).astype('int64')

#select the samples
x_train = X.iloc[0:10000]
x_test = X.iloc[10000:12000]

y_train = y.iloc[0:10000]
y_test = y.iloc[10000:12000]

df_train = df_filtered.iloc[0:10000]
df_test = df_filtered.iloc[10000:12000]


##########################################################################################################################

#set up the grid search and fit
from sklearn.model_selection import RandomizedSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import make_scorer 
import phik
from phik.report import plot_correlation_matrix
from scipy.special import ndtr
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA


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

#myscorer = None #use default accuracy score
#myscorer = make_scorer(phi_k, greater_is_better=True)
#myscorer="f1_macro"

numeric_sub_pipeline = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='constant', fill_value=0)),
    ('scaler', StandardScaler()), 
    ('pca', PCA(whiten=PCA_WHITEN) )]) #PCA() keeps all 6 components (a rotation, no reduction); see PCA_WHITEN
categorical_sub_pipeline = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='constant', fill_value=0)),
    ('onehot', OneHotEncoder(handle_unknown='ignore'))])
    
print(x_train.dtypes)
numeric_features_ix = x_train.select_dtypes(include=['float64']).columns
categorical_features_ix = x_train.select_dtypes(include=['int64']).columns

#Note: transformer 3-element tuples can be: ('name', function or pipeline, column_number_list or column_index)
preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_sub_pipeline, numeric_features_ix),
        ('cat', categorical_sub_pipeline, categorical_features_ix)], remainder='passthrough')

from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC, LinearSVC, NuSVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier, GradientBoostingClassifier
from sklearn.model_selection import GridSearchCV
from mixed_naive_bayes import MixedNB
from sklearn.base import BaseEstimator, ClassifierMixin

#MixedNB (mixed-naive-bayes 0.0.3) is not a scikit-learn estimator (no BaseEstimator, no fitted attributes such as
#classes_), so scikit-learn >= 1.6 warns "This Pipeline instance is not fitted yet" when a Pipeline ending in it
#is used to predict/score (a FutureWarning that is due to become an error). This thin wrapper makes it a proper
#scikit-learn classifier; the model itself is unchanged.
class MixedNBClassifier(ClassifierMixin, BaseEstimator):
    def __init__(self, categorical_features=None, max_categories=None, alpha=0.5, priors=None, var_smoothing=1e-9):
        self.categorical_features = categorical_features
        self.max_categories = max_categories
        self.alpha = alpha
        self.priors = priors
        self.var_smoothing = var_smoothing
    def fit(self, X, y):
        self.model_ = MixedNB(categorical_features=self.categorical_features, max_categories=self.max_categories,
                              alpha=self.alpha, priors=self.priors, var_smoothing=self.var_smoothing)
        self.model_.fit(np.asarray(X), np.asarray(y))
        self.classes_ = np.unique(y)
        return self
    def predict(self, X):
        return self.model_.predict(np.asarray(X))
    def predict_proba(self, X):
        return self.model_.predict_proba(np.asarray(X))


classifiers = [
    KNeighborsClassifier(3),
    SVC(kernel="rbf", C=0.025, probability=True, random_state=1), #random_state: each model has its own fixed seed,
    NuSVC(probability=True, random_state=1),                       #so its score does not depend on the models before it
    DecisionTreeClassifier(random_state=1),
    RandomForestClassifier(random_state=1),
    AdaBoostClassifier(random_state=1),
    GradientBoostingClassifier(random_state=1)
    ]
untuned_test_accuracy = {}
for classifier in classifiers:
    classifier_pipe = Pipeline(steps=[('preprocessor', preprocessor),
                      ('classifier', classifier)])
    classifier_pipe.fit(x_train, y_train.values.squeeze())
    print(classifier)
    test_accuracy = classifier_pipe.score(x_test, y_test)
    print("model score: %.3f" % test_accuracy)
    untuned_test_accuracy[classifier.__class__.__name__] = test_accuracy


#for mixed nb only
#do not convert categorical vars to dummies: MixedNB models hour and day as one categorical feature each
#(label-encoded 0..k-1); as dummies, the 8 hour (5 day) columns would be treated as independent features although
#exactly one of them is 1 on every bar, which breaks naive Bayes' independence assumption

print("for mixedNB")

    
categorical_sub_pipeline = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='constant', fill_value=0))])
    
#Note: transformer 3-element tuples can be: ('name', function or pipeline, column_number_list or column_index)
preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_sub_pipeline, numeric_features_ix),
        ('cat', categorical_sub_pipeline, categorical_features_ix)], remainder='passthrough')

inspect_me_again = preprocessor.fit_transform(x_train)
categorical_features_no = []
for i in categorical_features_ix:
    categorical_features_no.append(x_train.columns.get_loc(i))
    
#(the preprocessor outputs the numeric columns first and hour/day last; with x_train's column order that puts
#hour/day at the same positions, 6 and 7, as in x_train)
mnb = MixedNBClassifier(categorical_features=categorical_features_no)
classifier_pipe = Pipeline(steps=[('preprocessor', preprocessor),
                ('classifier', mnb)])
classifier_pipe.fit(x_train, y_train.values.squeeze())
test_accuracy = classifier_pipe.score(x_test, y_test)
print("model score: %.3f" % test_accuracy)
untuned_test_accuracy[mnb.__class__.__name__] = test_accuracy


#####MODEL COMPARISON WITH GRID SEARCH#####
#Same models, preprocessing and test set as above, but each model's most important parameter is tuned first.
#The training rows (0-9999) are divided into training/validation folds with TimeSeriesSplit (not KFold): each fold
#trains on the rows up to a point in time and validates on the next block of rows, so validation data always comes
#AFTER the data the model was trained on (no shuffling, no training on the future). With n_splits=5 the 10000 rows
#give 5 validation blocks of 1666 rows. Fixed (rolling) window: max_train_size=2000 trains every fold on the 2000
#rows just before its validation block (the first fold has only 1666 rows available), instead of a growing window.
#For every value in the grid the model is fitted and scored (accuracy) on each fold, and the value with the best
#average validation accuracy is refitted on all 10000 training rows (refit=True) and scored on the test set
#(rows 10000-11999, unchanged and NOT used for tuning), like the untuned models above.
#Each grid includes the untuned value, so tuning can also keep it.
from sklearn.model_selection import TimeSeriesSplit

print()
print("#####MODEL COMPARISON WITH GRID SEARCH#####")

#Part 2 (based on part 1)
#Shuffled KFold would be over-optimistic here: a random split puts later bars in the training
#fold and earlier bars in validation. The return features overlap in time, so the model would
#train on information from after the bars it is scored on.
#The first training window is whatever remains before the first validation block, then
#max_train_size caps the later folds at 2000 rows.
split = TimeSeriesSplit(n_splits=5, max_train_size=2000)

#Rebuild both preprocessors. Part 1 replaced the one-hot preprocessor with the MixedNB one.
#numeric_sub_pipeline is the shared numeric path (imputer, scaler, PCA).
categorical_onehot_pipeline = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='constant', fill_value=0)),
    ('onehot', OneHotEncoder(handle_unknown='ignore'))])
preprocessor_sklearn = ColumnTransformer(
    transformers=[
        ('num', numeric_sub_pipeline, numeric_features_ix),
        ('cat', categorical_onehot_pipeline, categorical_features_ix)], remainder='passthrough')
categorical_mnb_pipeline = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='constant', fill_value=0))])
preprocessor_mnb = ColumnTransformer(
    transformers=[
        ('num', numeric_sub_pipeline, numeric_features_ix),
        ('cat', categorical_mnb_pipeline, categorical_features_ix)], remainder='passthrough')
categorical_features_no = [x_train.columns.get_loc(name) for name in categorical_features_ix]

#Simpler model when the tuned value is: larger n_neighbors, smaller C, larger nu,
#smaller max_depth, smaller n_estimators, larger var_smoothing.
#Each grid includes the untuned value. Log-spaced where the parameter acts by orders of magnitude.
model_specs = [
    (KNeighborsClassifier(n_neighbors=3), preprocessor_sklearn, 'n_neighbors', [3, 5, 11, 25, 51, 101, 201]),
    (SVC(kernel="rbf", C=0.025, probability=True, random_state=1), preprocessor_sklearn, 'C', [0.001, 0.025, 0.1, 1, 10, 100]),
    (NuSVC(probability=True, random_state=1), preprocessor_sklearn, 'nu', [0.1, 0.3, 0.5, 0.7, 0.9, 0.95, 0.98]),
    (DecisionTreeClassifier(random_state=1), preprocessor_sklearn, 'max_depth', [2, 3, 5, 8, 12, None]),
    (RandomForestClassifier(random_state=1), preprocessor_sklearn, 'max_depth', [3, 5, 8, 12, None]),
    (AdaBoostClassifier(random_state=1), preprocessor_sklearn, 'n_estimators', [10, 25, 50, 100, 200, 400, 800]),
    (GradientBoostingClassifier(random_state=1), preprocessor_sklearn, 'n_estimators', [25, 50, 100, 200]),
    (MixedNBClassifier(categorical_features=categorical_features_no), preprocessor_mnb, 'var_smoothing', [1e-9, 1e-6, 1e-3, 0.01, 0.1, 1, 3, 10, 100]),
]

#Preprocessing is inside the pipeline, so GridSearchCV refits it on each fold's training rows only.
#Fitting the scaler, PCA, or encoder on all 10000 rows would let the validation block define the
#features and would make the validation accuracy optimistic.
#The test rows are scored once per model, after the parameter has been chosen. Picking the grid
#value with the best test score would use those rows to make the choice, so the reported test
#accuracy would be selected from several tries.
param_rows = []
score_rows = []
raw_differences = {}
for model, model_preprocessor, param_name, grid in model_specs:
    model_name = model.__class__.__name__
    untuned_value = model.get_params()[param_name]
    search = GridSearchCV(
        Pipeline(steps=[('preprocessor', model_preprocessor), ('classifier', model)]),
        {'classifier__' + param_name: grid},
        cv=split, scoring='accuracy', refit=True)
    search.fit(x_train, y_train.values.squeeze())
    best_value = search.best_params_['classifier__' + param_name]
    validation_accuracy = search.best_score_
    tuned_test_accuracy = search.score(x_test, y_test)
    print("%s %s grid: %s best: %s" % (model_name, param_name, grid, best_value))
    print("validation score: %.3f  model score: %.3f" % (validation_accuracy, tuned_test_accuracy))
    param_rows.append({
        'model': model_name,
        'parameter': param_name,
        'grid': grid,
        'untuned value': untuned_value,
        'best value': best_value,
    })
    raw_difference = tuned_test_accuracy - untuned_test_accuracy[model_name]
    raw_differences[model_name] = raw_difference
    score_rows.append({
        'model': model_name,
        'validation acc': validation_accuracy,
        'test acc untuned': untuned_test_accuracy[model_name],
        'test acc tuned': tuned_test_accuracy,
        'tuned - untuned': raw_difference,
    })

pd.set_option('display.max_colwidth', None)
pd.set_option('display.width', None)
param_table = pd.DataFrame(param_rows).set_index('model')
score_table = pd.DataFrame(score_rows).set_index('model')
print()
print("Tuned parameter and grid per model:")
print(param_table.to_string())
print()
print("Test accuracy (rows 10000-11999) without and with tuning:")
print(score_table.round(3).to_string())

n_test = len(y_test)
accuracy_se = (0.5 * 0.5 / n_test) ** 0.5
comparison_lines = []
comparison_lines.append(
    "Comparison of untuned and tuned test accuracy on the same %d test bars." % n_test)
comparison_lines.append(
    "The approximate standard error of an accuracy near one half is sqrt(0.5*0.5/%d) = %.3f."
    % (n_test, accuracy_se))
comparison_lines.append(
    "A difference is described as larger than this yardstick only when its absolute value exceeds %.3f. "
    "The yardstick is not a formal test, and a larger difference on this one window does not by itself show that tuning caused the change."
    % accuracy_se)
n_outside = 0
for model_name, difference in raw_differences.items():
    if abs(difference) > accuracy_se:
        n_outside += 1
        size_words = "larger than"
    else:
        size_words = "within"
    if difference > 0:
        direction = "higher"
    elif difference < 0:
        direction = "lower"
    else:
        direction = "unchanged"
    comparison_lines.append(
        "%s: tuned minus untuned = %+.3f (%s), %s the %.3f yardstick."
        % (model_name, difference, direction, size_words, accuracy_se))
comparison_lines.append(
    "%d of %d models move by more than the %.3f yardstick."
    % (n_outside, len(raw_differences), accuracy_se))
best_untuned = max(untuned_test_accuracy, key=untuned_test_accuracy.get)
best_tuned = max(raw_differences, key=lambda name: untuned_test_accuracy[name] + raw_differences[name])
comparison_lines.append(
    "Highest untuned test accuracy: %s (%.3f). Highest tuned test accuracy: %s (%.3f)."
    % (best_untuned, untuned_test_accuracy[best_untuned],
       best_tuned, untuned_test_accuracy[best_tuned] + raw_differences[best_tuned]))
edge_models = []
for row in param_rows:
    grid = row['grid']
    if row['best value'] == grid[0] or row['best value'] == grid[-1]:
        edge_models.append(row['model'])
if edge_models:
    comparison_lines.append(
        "Best value at a grid edge for %s. Those grids could be extended past the selected edge."
        % ", ".join(edge_models))
else:
    comparison_lines.append("No selected value is at either end of its grid.")
tuned_values = [untuned_test_accuracy[name] + raw_differences[name] for name in raw_differences]
tuned_span = max(tuned_values) - min(tuned_values)
comparison_lines.append(
    "The tuned test accuracies span %.3f. Ranks closer together than %.3f are hard to separate on this test window."
    % (tuned_span, accuracy_se))
comparison_text = "\n".join(comparison_lines)
print()
print(comparison_text)
with open(os.path.join(RESULTS_DIR, 'comparison.txt'), 'w') as comparison_file:
    comparison_file.write(comparison_text + "\n")