"""Fits the human models (speed tree, Bayes net, k-means styles) from the logs.

The ML models use scikit-learn, as in the labs. The fitted models are saved together in
models/human_models.pkl; a readable summary goes to models/human_models.json and the
cross-validation, calibration and clustering tables go to data/processed/.
"""
import json
import os

import joblib
import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, silhouette_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from ..agent.models import MODELS, PROCESSED, RAW
from ..agent.opponent_model import SPEED_FEATURES, STYLE_FEATURES
from ..data import dataset as ds
from ..data.table import mean, write_csv
from ..learn.bayesnet import human_risk_net

CLASSES = np.array([-1, 0, 1])          # slow down, hold, speed up


def name_clusters(centroids):
    """Name k-means clusters by mean speed: slowest = conservative, fastest = aggressive."""
    order = np.argsort(centroids[:, 0])
    base = ["conservative", "balanced", "aggressive"] if len(order) == 3 else [f"style_{i + 1}" for i in range(len(order))]
    names = {int(c): base[rank] for rank, c in enumerate(order)}
    return [names[i] for i in range(len(order))]


def speed_tree(seed, depth=5):
    """The decision tree the agent uses to predict a human team's next speed change."""
    return DecisionTreeClassifier(max_depth=depth, min_samples_leaf=20, random_state=seed)


def cross_validate(X, y, groups, seed, out_proc, log):
    """Grouped 5-fold CV of four models; writes the accuracy and confusion tables."""
    candidates = {
        "majority": lambda: DummyClassifier(strategy="most_frequent"),
        "decision_tree": lambda: speed_tree(seed),
        "random_forest": lambda: RandomForestClassifier(n_estimators=12, max_depth=6, min_samples_leaf=10, random_state=seed),
        "softmax_regression": lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
    }
    folds = list(GroupKFold(n_splits=min(5, len(set(groups)))).split(X, y, groups))
    cv_rows, conf_rows = [], []
    for name, make in candidates.items():
        for fold, (tr, te) in enumerate(folds):
            pred = make().fit(X[tr], y[tr]).predict(X[te])
            cv_rows.append(dict(model=name, fold=fold, accuracy=accuracy_score(y[te], pred), n_test=len(te)))
            if fold == 0:
                cm = confusion_matrix(y[te], pred, labels=CLASSES)
                for i, a in enumerate(CLASSES):
                    for j, b in enumerate(CLASSES):
                        conf_rows.append(dict(model=name, actual=int(a), predicted=int(b), count=int(cm[i, j])))
    write_csv(os.path.join(out_proc, "human_model_cv.csv"), cv_rows)
    write_csv(os.path.join(out_proc, "confusion.csv"), conf_rows)
    cv_accuracy = {name: mean([r["accuracy"] for r in cv_rows if r["model"] == name]) for name in sorted(candidates)}
    for name, acc in cv_accuracy.items():
        log(f"{name:20s} {acc:.3f}")
    return cv_accuracy


def fit_styles(sv, ht, k, seed, out_proc):
    """k-means play styles on standardised style vectors, PCA map, and one speed tree per style."""
    F = np.array([[r[f] for f in STYLE_FEATURES] for r in sv], float)
    scaler = StandardScaler().fit(F)
    Z = scaler.transform(F)
    ks = range(1, min(8, len(Z)) + 1)
    elbow = []
    for kk in ks:
        km_k = KMeans(n_clusters=kk, init="k-means++", n_init=10, random_state=seed).fit(Z)
        sil = silhouette_score(Z, km_k.labels_) if 2 <= kk < len(Z) else np.nan
        elbow.append(dict(k=kk, inertia=km_k.inertia_, silhouette=sil))
    write_csv(os.path.join(out_proc, "style_elbow.csv"), elbow)

    km = KMeans(n_clusters=k, init="k-means++", n_init=10, random_state=seed).fit(Z)
    labels = name_clusters(scaler.inverse_transform(km.cluster_centers_))
    pca = PCA(n_components=2).fit(Z)
    for r, c, (pc1, pc2) in zip(sv, km.labels_, pca.transform(Z)):
        r["cluster"], r["pc1"], r["pc2"] = labels[c], pc1, pc2

    style_of = {(r["match_id"], r["team"]): r["cluster"] for r in sv}
    trees = {}
    for lab in labels:
        sub = [r for r in ht if style_of.get((r["match_id"], r["team"])) == lab]
        Xs, ys, _ = ds.speed_samples(sub)
        if len(ys) > 200:
            trees[lab] = speed_tree(seed, depth=4).fit(Xs, ys)
    styles = {"labels": labels, "scaler": scaler, "kmeans": km, "speed_trees": trees}
    summary = {"labels": labels, "silhouette": float(silhouette_score(Z, km.labels_)),
               "pca_evr": pca.explained_variance_ratio_.tolist()}
    return styles, summary


def fit(raw_dir=RAW, out_models=MODELS, out_proc=PROCESSED, k=3, max_samples=12000, seed=0, log=print):
    """Fit and save all human models; write the CV, calibration and style tables."""
    os.makedirs(out_proc, exist_ok=True)
    matches, ticks, events = ds.load(raw_dir)
    if len(matches) == 0:
        raise SystemExit("No logged matches. Run `python -m twintrack.train.pipeline bootstrap` or play some games.")
    cohort = ds.choose_cohort(matches)
    log(f"fitting human models on cohort '{cohort}'")
    ht = ds.human_team_ticks(matches, ticks, cohort)

    X, y, groups = ds.speed_samples(ht)
    if len(set(groups)) < 5:                 # too few players to split by player: split by match
        X, y, groups = ds.speed_samples(ht, group_by="match")
    if len(y) > max_samples:
        idx = np.random.default_rng(seed).choice(len(y), max_samples, replace=False)
        X, y, groups = X[idx], y[idx], groups[idx]
    cv_accuracy = cross_validate(X, y, groups, seed, out_proc, log)

    tree = speed_tree(seed).fit(X, y)
    write_csv(os.path.join(out_proc, "feature_importance.csv"),
              [dict(feature=f, importance=v) for f, v in zip(SPEED_FEATURES, tree.feature_importances_)])

    rows = ds.bn_rows(ht)
    bn = human_risk_net().fit(rows)
    cal = []
    for spd, ph in sorted({(r["Speed"], r["Phase"]) for r in rows}):
        g = [r["Crash"] for r in rows if (r["Speed"], r["Phase"]) == (spd, ph)]
        cal.append(dict(speed=spd, phase=ph, n=len(g), observed=mean(g),
                        predicted=float(bn.query("Crash", {"Speed": spd, "Phase": ph})[1])))
    write_csv(os.path.join(out_proc, "bn_calibration.csv"), cal)

    sv = ds.style_vectors(matches, ht, cohort)
    styles, style_summary = (fit_styles(sv, ht, k, seed, out_proc) if len(sv) >= max(6, k * 2) else (None, None))
    write_csv(os.path.join(out_proc, "style_vectors.csv"), sv)

    ev, rt = ds.reaction_stats(events, matches, cohort)
    if len(ev):
        write_csv(os.path.join(out_proc, "reaction_times.csv"), ev, ["match_id", "team", "player_id", "reaction_ms"])

    n_matches = sum(m["cohort"] == cohort for m in matches)
    os.makedirs(out_models, exist_ok=True)
    joblib.dump({"cohort": cohort, "n_matches": n_matches, "speed_tree": tree, "bayesnet": bn,
                 "styles": styles, "reaction_ms": rt}, os.path.join(out_models, "human_models.pkl"))
    summary = {"cohort": cohort, "n_matches": n_matches, "cv_accuracy": cv_accuracy,
               "styles": style_summary, "reaction_ms": rt}
    with open(os.path.join(out_models, "human_models.json"), "w") as f:
        json.dump(summary, f, indent=2)
    log(f"saved human models ({n_matches} matches, styles: {styles['labels'] if styles else 'none'})")
    return summary
