"""Exact fast L2 logistic regression for p >> n.

Standardise with the training rows (as StandardScaler), then fit sklearn's
LogisticRegression on the n x r row-space coordinates Z V (Z = U S V^T). For an
L2 penalty on w with an unpenalised intercept the optimum lies in the row space of
Z (representer theorem), so w = V a and ||w|| = ||a||: the fitted decision
function is identical to fitting on Z directly, at a fraction of the cost.
Drop-in replacements for adhd_loso.fit_predict / fit_predict_stacked / run_loso*.
"""
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import LeaveOneGroupOut, GridSearchCV, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from loso import CS


class RowSpaceLR(BaseEstimator, ClassifierMixin):
    def __init__(self, C=1.0, class_weight="balanced", max_iter=5000, tol=1e-6, solver="lbfgs"):
        self.C, self.class_weight, self.max_iter, self.tol, self.solver = C, class_weight, max_iter, tol, solver

    def fit(self, X, y):
        X = np.asarray(X, float)
        self.mu_ = X.mean(0)
        sd = X.std(0); sd[sd == 0] = 1.0; self.sd_ = sd
        Z = (X - self.mu_) / sd
        if Z.shape[1] > Z.shape[0]:
            K = Z @ Z.T
            ev, U = np.linalg.eigh(K)
            keep = ev > ev.max() * 1e-12
            s = np.sqrt(ev[keep]); U = U[:, keep]
            self.V_ = (Z.T @ U) / s          # p x r, orthonormal columns
            R = U * s                        # = Z V
        else:
            self.V_ = None; R = Z
        self.lr_ = LogisticRegression(C=self.C, class_weight=self.class_weight,
                                      max_iter=self.max_iter, tol=self.tol, solver=self.solver).fit(R, y)
        self.classes_ = self.lr_.classes_
        return self

    def _r(self, X):
        Z = (np.asarray(X, float) - self.mu_) / self.sd_
        return Z if self.V_ is None else Z @ self.V_

    def decision_function(self, X):
        return self.lr_.decision_function(self._r(X))

    def predict_proba(self, X):
        return self.lr_.predict_proba(self._r(X))

    def predict(self, X):
        return self.lr_.predict(self._r(X))


def _reduce(Xtr, Xte_list):
    mu = Xtr.mean(0); sd = Xtr.std(0); sd[sd == 0] = 1.0
    Z = (Xtr - mu) / sd
    if Z.shape[1] <= Z.shape[0]:
        return Z, [(x - mu) / sd for x in Xte_list]
    ev, U = np.linalg.eigh(Z @ Z.T); k = ev > ev.max() * 1e-12
    s = np.sqrt(ev[k]); U = U[:, k]; V = (Z.T @ U) / s
    return U * s, [((x - mu) / sd) @ V for x in Xte_list]


def _lr(C):
    return LogisticRegression(C=C, class_weight="balanced", max_iter=5000, tol=1e-6)


def fit_predict(X, y, groups, train, test, return_scores=False):
    """Same as adhd_loso.fit_predict (inner LOSO over the training sites, mean
    inner-fold AUC, first maximum), computed in row-space coordinates."""
    from sklearn.metrics import roc_auc_score
    Xtr, ytr, gtr = X[train], y[train], groups[train]
    folds = list(LeaveOneGroupOut().split(Xtr, ytr, gtr))
    score = np.zeros(len(CS)); inner_dec = {}
    for k, (a, b) in enumerate(folds):
        R, (Rb,) = _reduce(Xtr[a], [Xtr[b]])
        for i, c in enumerate(CS):
            d = _lr(c).fit(R, ytr[a]).decision_function(Rb)
            score[i] += roc_auc_score(ytr[b], d) / len(folds)
            inner_dec[(k, i)] = d
    ib = int(np.argmax(score)); c = CS[ib]
    R, (Rt,) = _reduce(Xtr, [X[test]])
    m = _lr(c).fit(R, ytr)
    p = m.predict_proba(Rt)[:, 1]
    if not return_scores:
        return p, c
    s_tr = np.empty(len(ytr))
    for k, (a, b) in enumerate(folds):
        s_tr[b] = inner_dec[(k, ib)]
    return p, c, s_tr, m.decision_function(Rt)


def fit_predict_stacked(Xc, Xi, y, groups, train, test):
    p_img, c, s_tr, s_te = fit_predict(Xi, y, groups, train, test, return_scores=True)
    meta = make_pipeline(StandardScaler(), LogisticRegression(C=1e4, class_weight="balanced", max_iter=5000))
    meta.fit(np.column_stack([Xc[train], s_tr]), y[train])
    return p_img, meta.predict_proba(np.column_stack([Xc[test], s_te]))[:, 1], c


def run_loso_stacked(Xc, Xi, y, groups):
    p_img, p_stk, ch = np.full(len(y), np.nan), np.full(len(y), np.nan), {}
    for s in np.unique(groups):
        te = groups == s
        p_img[te], p_stk[te], ch[s] = fit_predict_stacked(Xc, Xi, y, groups, ~te, te)
    return p_img, p_stk, ch


def run_loso(X, y, groups):
    from loso import run_loso as rl
    return rl(X, y, groups)
