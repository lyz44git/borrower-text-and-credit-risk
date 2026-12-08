"""Test-sample measures shared by the main-window and description-window scripts: paired state-clustered bootstrap
intervals for AUC and for defaults avoided, KS, log loss, calibration and the population stability index."""
import numpy as np
import pandas as pd

from . import models as M


def ci(x):
    return [float(np.quantile(x, 0.025)), float(np.quantile(x, 0.975))]


def interval(point, draws):
    return {"estimate": float(point), "ci95": ci(draws)}


def psi(ref, cur, bins=10):
    """Population stability index of `cur` against `ref` on the deciles of `ref` (missing values dropped)."""
    ref, cur = np.asarray(ref, float), np.asarray(cur, float)
    ref, cur = ref[~np.isnan(ref)], cur[~np.isnan(cur)]
    if len(ref) == 0 or len(cur) == 0:
        return None
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    a = np.histogram(ref, edges)[0] / len(ref) + 1e-6
    b = np.histogram(cur, edges)[0] / len(cur) + 1e-6
    return float(np.sum((b - a) * np.log(b / a)))


def other_measures(p, y):
    dec = pd.qcut(p, 10, labels=False, duplicates="drop")
    cal = (pd.DataFrame({"decile": dec, "predicted": p, "observed": y}).groupby("decile").mean().round(4)
           .reset_index().to_dict("records"))
    return {"ks": M.ks(p, y), "log_loss": M.log_loss(p, y), "calibration_by_decile": cal}


class Clustered:
    """One set of test loans; the same 1,000 draws of states are used for every model (paired comparisons)."""

    def __init__(self, y, state, reps=1000, seed=0):
        self.y = np.asarray(y)
        self.state = np.asarray(state)
        self.states = sorted(np.unique(self.state))
        self.codes = pd.Categorical(self.state, categories=self.states).codes
        self.C = M.bootstrap_counts(len(self.states), reps, seed)

    def auc(self, scores):
        """`scores`: one array per seed. Returns the mean AUC over seeds and its value in each draw."""
        ones = np.ones(len(self.states))
        points, draws = [], []
        for s in scores:
            N, P, Q = M.pair_matrix(np.asarray(s), self.y, self.state, self.states)
            points.append(M.auc_from(N, P, Q, ones))
            draws.append(np.einsum("ri,ij,rj->r", self.C, N, self.C) / ((self.C @ P) * (self.C @ Q)))
        return float(np.mean(points)), np.mean(draws, axis=0)

    def defaults_avoided(self, new, old, rows=None):
        """Declining by `new` instead of `old` (boolean flags): defaults avoided per 10,000 loans and the swap set."""
        rows = np.ones(len(self.y), bool) if rows is None else rows
        k = len(self.states)
        bad = self.y == 1
        a = np.bincount(self.codes[rows], weights=(new & bad)[rows], minlength=k)
        b = np.bincount(self.codes[rows], weights=(old & bad)[rows], minlength=k)
        n = np.bincount(self.codes[rows], minlength=k).astype(float)
        draws = (self.C @ (a - b)) / (self.C @ n) * 1e4     # defaults declined by `new` minus by `old`
        return {"defaults_avoided_per_10000": interval((a.sum() - b.sum()) / n.sum() * 1e4, draws),
                "declined_by_new_only": int((new & ~old)[rows].sum()),
                "declined_by_old_only": int((old & ~new)[rows].sum()),
                "defaults_among_new_only": int((new & ~old & bad)[rows].sum()),
                "defaults_among_old_only": int((old & ~new & bad)[rows].sum()),
                "loans": int(rows.sum())}
