"""Models, text scores, placebos and the state-clustered bootstrap of design/analysis_plan.md."""
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .columns import BUREAU_APPLICATION, CATEGORICAL, check_features

LGB_PARAMS = dict(objective="binary", learning_rate=0.05, num_leaves=31, min_child_samples=200,
                  feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, verbose=-1)
MAX_TREES = 5000
SUB_GRADES = [f"{g}{i}" for g in "ABCDEFG" for i in range(1, 6)]


def grade_code(sub_grade):
    return sub_grade.map({g: i for i, g in enumerate(SUB_GRADES)}).astype(float)


# ---------------------------------------------------------------- text scores (layers J and D2)

def _tfidf_logit(train_text, train_y, ngram, min_df):
    vec = TfidfVectorizer(ngram_range=ngram, min_df=min_df, sublinear_tf=True, dtype=np.float32)
    X = vec.fit_transform(train_text)
    clf = LogisticRegression(C=1.0, max_iter=2000, solver="liblinear")
    clf.fit(X, train_y)
    return vec, clf


def cross_fit_text(texts, y, split, month, ngram=(1, 1), min_df=20, use=None):
    """TF-IDF into an L2 logistic regression, as log-odds. Fit rows get out-of-fold scores (5 folds by issue
    month); other rows are scored by the model fitted on all fit rows. `use` limits fitting and scoring to some
    rows (the others get NaN)."""
    texts = np.asarray(texts, dtype=object)
    y = np.asarray(y)
    split = np.asarray(split)
    month = np.asarray(month)
    use = np.ones(len(texts), bool) if use is None else np.asarray(use, bool)
    out = np.full(len(texts), np.nan)
    fit = (split == "fit") & use
    idx = np.flatnonzero(fit)
    for tr, te in GroupKFold(n_splits=5).split(idx, groups=month[idx]):
        vec, clf = _tfidf_logit(texts[idx[tr]], y[idx[tr]], ngram, min_df)
        out[idx[te]] = clf.decision_function(vec.transform(texts[idx[te]]))
    vec, clf = _tfidf_logit(texts[idx], y[idx], ngram, min_df)
    rest = np.flatnonzero(~fit & use)
    out[rest] = clf.decision_function(vec.transform(texts[rest]))
    return out


# ---------------------------------------------------------------- placebo

def shuffle_within(values, keys, rng, eligible=None):
    """Replace each value by that of another row drawn at random from the same cell (a permutation within each
    cell). Rows outside `eligible` keep their value and are not drawn."""
    values = np.asarray(values, dtype=object if np.asarray(values).dtype == object else float).copy()
    eligible = np.ones(len(values), bool) if eligible is None else np.asarray(eligible, bool)
    frame = pd.DataFrame({"i": np.flatnonzero(eligible)})
    for j, k in enumerate(keys):
        frame[f"k{j}"] = np.asarray(k)[eligible]
    out = values.copy()
    for _, g in frame.groupby([f"k{j}" for j in range(len(keys))])["i"]:
        ix = g.to_numpy()
        out[ix] = values[rng.permutation(ix)]
    return out


# ---------------------------------------------------------------- gradient boosting and the benchmark

def frame(d, extra=(), grade=False):
    cols = list(BUREAU_APPLICATION) + (["sub_grade_code"] if grade else []) + list(extra)
    check_features([c for c in cols if c not in ("sub_grade_code",)])
    X = d[cols].copy()
    for c in CATEGORICAL:
        X[c] = X[c].astype("category")
    return X


def fit_lgb(X, y, split, seed=0):
    fit, val = split == "fit", split == "valid"
    params = dict(LGB_PARAMS, seed=seed, bagging_seed=seed, feature_fraction_seed=seed)
    train = lgb.Dataset(X[fit], y[fit])
    valid = lgb.Dataset(X[val], y[val], reference=train)
    model = lgb.train(params, train, num_boost_round=MAX_TREES, valid_sets=[valid],
                      callbacks=[lgb.early_stopping(100, verbose=False)])
    return model


def predict_lgb(model, X):
    return model.predict(X, num_iteration=model.best_iteration)


def fit_logistic(d, y, split, extra=(), grade=False):
    num = [c for c in BUREAU_APPLICATION if c not in CATEGORICAL] + list(extra) + (["sub_grade_code"] if grade else [])
    fit = split == "fit"
    Xn = d[num].astype(float)
    med = Xn[fit].median()
    miss = Xn.isna().astype(float).add_suffix("_missing").loc[:, lambda m: m[fit].any()]
    Xn = Xn.fillna(med)
    sc = StandardScaler().fit(Xn[fit])
    enc = OneHotEncoder(handle_unknown="ignore").fit(d.loc[fit, CATEGORICAL].astype(str))
    def design(rows):
        from scipy.sparse import hstack, csr_matrix
        return hstack([csr_matrix(sc.transform(Xn[rows])), csr_matrix(miss[rows].to_numpy()),
                       enc.transform(d.loc[rows, CATEGORICAL].astype(str))]).tocsr()
    clf = LogisticRegression(C=1.0, max_iter=5000, solver="lbfgs").fit(design(fit), y[fit])
    return clf.predict_proba(design(np.ones(len(d), bool)))[:, 1]


def fit_grade_only(sub_grade, y, split):
    enc = OneHotEncoder(handle_unknown="ignore").fit(sub_grade[split == "fit"].to_frame())
    clf = LogisticRegression(C=1.0, max_iter=2000).fit(enc.transform(sub_grade[split == "fit"].to_frame()),
                                                       y[split == "fit"])
    return clf.predict_proba(enc.transform(sub_grade.to_frame()))[:, 1]


# ---------------------------------------------------------------- measures

def pair_matrix(score, y, cluster, clusters):
    """N[s, t] = sum over defaults in cluster s and non-defaults in cluster t of 1[score_d > score_n] + ties/2.
    With cluster counts c from a bootstrap draw, the AUC of the draw is c' N c / ((c . P)(c . Q))."""
    k = len(clusters)
    pos_s, neg_s = score[y == 1], score[y == 0]
    pos_c = pd.Categorical(cluster[y == 1], categories=clusters).codes
    neg_c = pd.Categorical(cluster[y == 0], categories=clusters).codes
    N = np.zeros((k, k))
    for t in range(k):
        neg_t = np.sort(neg_s[neg_c == t])
        if len(neg_t) == 0:
            continue
        lo = np.searchsorted(neg_t, pos_s, "left")
        hi = np.searchsorted(neg_t, pos_s, "right")
        N[:, t] = np.bincount(pos_c, weights=lo + 0.5 * (hi - lo), minlength=k)
    P = np.bincount(pos_c, minlength=k).astype(float)
    Q = np.bincount(neg_c, minlength=k).astype(float)
    return N, P, Q


def auc_from(N, P, Q, c):
    return (c @ N @ c) / ((c @ P) * (c @ Q))


def bootstrap_counts(n_clusters, reps=1000, seed=0):
    rng = np.random.default_rng(seed)
    return np.stack([np.bincount(rng.integers(0, n_clusters, n_clusters), minlength=n_clusters)
                     for _ in range(reps)]).astype(float)


def ks(score, y):
    order = np.argsort(score)
    yy = y[order]
    cp = np.cumsum(yy) / yy.sum()
    cn = np.cumsum(1 - yy) / (1 - yy).sum()
    return float(np.max(np.abs(cp - cn)))


def log_loss(p, y):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def declined(score, year, rng, share=0.10):
    """Within each year, the `share` of loans with the highest score; ties broken by a seeded random key."""
    out = np.zeros(len(score), bool)
    key = rng.random(len(score))
    for yr in np.unique(year):
        ix = np.flatnonzero(year == yr)
        k = int(round(share * len(ix)))
        top = ix[np.lexsort((key[ix], -score[ix]))[:k]]
        out[top] = True
    return out
