"""Fit atomic positive labels and return one highest-scoring accepted-label candidate."""
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.multiclass import OneVsRestClassifier


class AcceptableLabelClassifier(ClassifierMixin, BaseEstimator):
    def __init__(self, estimator, native_multioutput=False, workers=1):
        self.estimator = estimator
        self.native_multioutput = native_multioutput
        self.workers = workers

    def fit(self, x, targets):
        self.classes_ = np.flatnonzero(targets.sum(axis=0))
        if len(self.classes_) < 2:
            raise ValueError('The training budget contains fewer than two atomic labels')
        targets = targets[:, self.classes_].astype(int)
        self.model_ = self.estimator if self.native_multioutput else OneVsRestClassifier(self.estimator, n_jobs=self.workers)
        self.model_.fit(x, targets)
        return self

    def predict_proba(self, x):
        scores = self.model_.predict_proba(x)
        if isinstance(scores, list):
            classes = self.model_.classes_
            scores = np.column_stack([values[:, list(labels).index(1)] if 1 in labels else np.zeros(len(values))
                                      for values, labels in zip(scores, classes)])
        scores = np.asarray(scores)
        totals = scores.sum(axis=1, keepdims=True)
        return np.divide(scores, totals, out=np.full_like(scores, 1/len(self.classes_)), where=totals>0)

    def predict(self, x):
        return self.classes_[self.predict_proba(x).argmax(axis=1)]
