"""Local MixedNB for the homework script.

mixed-naive-bayes==0.0.3 is the estimator named in
linear_bayesian_optim_talib.py. It is not installed in the original course environment,
and this archive does not install packages.
This module supplies the same call used by the script: Gaussian naive Bayes
on the continuous columns and categorical naive Bayes on the named columns,
combined with one class prior. The continuous variance floor and the
categorical smoothing are scikit-learn's GaussianNB and CategoricalNB.
"""

import numpy as np
from sklearn.naive_bayes import CategoricalNB, GaussianNB


class MixedNB:
    def __init__(
        self,
        categorical_features=None,
        max_categories=None,
        alpha=0.5,
        priors=None,
        var_smoothing=1e-9,
    ):
        self.categorical_features = categorical_features
        self.max_categories = max_categories
        self.alpha = alpha
        self.priors = priors
        self.var_smoothing = var_smoothing

    def fit(self, X, y):
        X = np.asarray(X)
        y = np.asarray(y).ravel()
        if self.categorical_features is None:
            categorical = np.array([], dtype=int)
        else:
            categorical = np.asarray(self.categorical_features, dtype=int).ravel()
        self.categorical_features_ = categorical
        gaussian = np.setdiff1d(np.arange(X.shape[1]), categorical)
        self.gaussian_features_ = gaussian
        self.classes_ = np.unique(y)

        self.gaussian_ = None
        if gaussian.size:
            self.gaussian_ = GaussianNB(
                priors=self.priors, var_smoothing=self.var_smoothing
            )
            self.gaussian_.fit(X[:, gaussian], y)

        self.categorical_ = None
        if categorical.size:
            self.categorical_ = CategoricalNB(
                alpha=self.alpha,
                force_alpha=True,
                class_prior=self.priors,
                min_categories=self.max_categories,
            )
            Xc = np.rint(X[:, categorical]).astype(int)
            self.categorical_.fit(Xc, y)
        return self

    def _joint_log_likelihood(self, X):
        X = np.asarray(X)
        parts = []
        if self.gaussian_ is not None:
            parts.append(
                self.gaussian_._joint_log_likelihood(X[:, self.gaussian_features_])
            )
        if self.categorical_ is not None:
            Xc = np.rint(X[:, self.categorical_features_]).astype(int)
            parts.append(self.categorical_._joint_log_likelihood(Xc))
        if len(parts) == 1:
            return parts[0]
        # Both component likelihoods already include the class prior.
        return parts[0] + parts[1] - np.log(self.gaussian_.class_prior_)

    def predict(self, X):
        classes = (
            self.gaussian_.classes_
            if self.gaussian_ is not None
            else self.categorical_.classes_
        )
        return classes[np.argmax(self._joint_log_likelihood(X), axis=1)]

    def predict_proba(self, X):
        jll = self._joint_log_likelihood(X)
        shifted = jll - jll.max(axis=1, keepdims=True)
        proba = np.exp(shifted)
        proba /= proba.sum(axis=1, keepdims=True)
        return proba
