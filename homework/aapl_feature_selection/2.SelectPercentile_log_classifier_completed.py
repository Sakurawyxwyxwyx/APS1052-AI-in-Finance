"""
Instructions: fill in the #####

Workflow of this script:
Input the features from AAPL_DailyMillisecondWTarget_Indicators.csv
Construct model inputs and model target.
Select features with f_classif (linear) or mutual_info_classif (non linear) (f_classif is faster).
Multiply the returns by scaled (probabilistic) stance (as opposed to categorized 1, -1) stance.
To get the probabilistic stance:
Use predict_(log)_proba or similar (e.g. min_max scaled decision_function)
these are not calibrated probabilities, but reflect the certainty of the model.

"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.feature_selection import SelectPercentile,  f_classif
from sklearn.feature_selection import mutual_info_classif
from sklearn.pipeline import Pipeline
from sklearn.model_selection import RandomizedSearchCV
from sklearn.preprocessing import QuantileTransformer #I used truncation instead
from matplotlib import pyplot as plt
import warnings
warnings.filterwarnings('ignore')

np.random.seed(1) 

rs = 8


shuf = False
test_size = .50

df = pd.read_csv("AAPL_DailyMillisecondWTarget_Indicators.csv", parse_dates=True, index_col='DATE')
df.drop(['Unnamed: 0'], axis=1, inplace=True)
df.head(2)

l = df['DAY_RETURN'].quantile(0.33)
u = df['DAY_RETURN'].quantile(0.66)
df['TARGET'] = np.where(( (df['DAY_RETURN']< l)) ,-1, 0) 
df['TARGET'] = np.where(( (df['DAY_RETURN']> u)) ,1, df['TARGET'])

df['TARGET'] = np.where(( (df['DAY_RETURN']< 0)) ,-1, 1) #binary target


shift = 0
y = df.TARGET.shift(shift) #FeatureEngineering_logistic.py shifted df['DAY_RETURN'] already
X = df.drop(['DAY_RETURN','TARGET'], axis=1)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, shuffle=shuf, random_state=rs)
X_train, X_test, y_train_rets, y_test_rets = train_test_split(X, df['DAY_RETURN'].shift(shift), test_size=test_size, shuffle=shuf, random_state=rs)


# Select top % of features with highest criterion
#f_classif or mutual_info_classif
selector = SelectPercentile(lambda X, y: mutual_info_classif(X, y, random_state=rs), percentile=2)

features_kbest = selector.fit_transform(X_train, y_train)
# Show results
print("Original number of features:", X.shape[1])
print("Reduced number of features:", features_kbest.shape[1])

arr = np.transpose(selector.get_support())
print("index of best features: ", np.asarray(arr==True).nonzero())

model = LogisticRegression(multi_class='multinomial', random_state=rs)

#We have hundreds of features so we will select the best features
#Use a pipeline to do feature selection to avoid leaking information from the train set to the test set

pipe = Pipeline([('select', SelectPercentile(lambda X, y: mutual_info_classif(X, y, random_state=rs))), ('logisticregression', model)])

param_grid = {'select__percentile':[2, 5, 25, 50, 100], 
              'logisticregression__C': [.001, 0.01, 0.1, 1, 10, 100]}
grid_search_object = RandomizedSearchCV(pipe, param_grid, cv=5, n_jobs=-1, random_state=rs)
grid_search_object.fit(X_train, y_train)
print("Best estimator:\n{}".format(grid_search_object.best_estimator_))
print("Best params:\n{}".format(grid_search_object.best_params_))
print("Best score:\n{}".format(grid_search_object.best_score_))

#using categorized stance
stance = pd.Series(grid_search_object.predict(X_test))

#using scaled stance
stance = pd.Series(grid_search_object.predict_proba(X_test)[:,1])
stance = pd.Series(np.where(stance>.49, stance, -1*(1-stance))) 

#calculating the returns
stance = stance.fillna(1).values

syst_rets  = y_test_rets.values * stance
syst_cum_rets = np.cumsum(syst_rets) + 1


plt.figure(1)
plt.plot(syst_cum_rets)
title = 'System Cumulative Returns'
plt.title(title)
plt.show()

"""
#################################################################################
#If the  model does not have predict_proba, you can use the model's decision function 
#stance = grid_search_object.decision_function(X_test), whose
#threshold is equal to 0 (so, >0 means buy, <0 means sell)
#or calibrated probs:
#https://machinelearningmastery.com/calibrated-classification-model-in-scikit-learn/
from sklearn.calibration import CalibratedClassifierCV
calibrator = CalibratedClassifierCV(grid_search_object, method='sigmoid', cv=5)
calibrator.fit(X_train, y_train)
# evaluate the model
stance = calibrator.predict_proba(X_test)[:,1]
stance = pd.Series(np.where(stance>.49, stance, -1*(1-stance))) 
stance = stance.fillna(1).values
syst_rets  = y_test_rets.values * stance
syst_cum_rets = np.cumsum(syst_rets) + 1
plt.figure(2)
plt.plot(syst_cum_rets)
title = 'System Cumulative Returns'
plt.title(title)
plt.show()
"""

