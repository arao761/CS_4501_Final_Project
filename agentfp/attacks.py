"""The observer's classifiers and the cross-validation used to score them.

An attack turns traces into an array (`transform`) and then behaves like a
scikit-learn estimator. Keeping the two apart lets the random forest, k-NN and
the CNN share one evaluation loop.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .features import feature_matrix
from .trace import Trace


class FeatureAttack:
    """A scikit-learn model on the hand-built features."""

    def __init__(self, name: str, make_model):
        self.name = name
        self._make_model = make_model

    def transform(self, traces: list[Trace]) -> np.ndarray:
        return feature_matrix(traces)[0]

    def new_model(self, seed: int):
        return self._make_model(seed)


def random_forest() -> FeatureAttack:
    return FeatureAttack("random forest", lambda seed: RandomForestClassifier(
        n_estimators=300, n_jobs=-1, random_state=seed))


def knn() -> FeatureAttack:
    # The scaler sits inside the pipeline so it is fitted on training folds only.
    return FeatureAttack("k-NN", lambda seed: make_pipeline(
        StandardScaler(), KNeighborsClassifier(n_neighbors=3, weights="distance")))


@dataclass
class Evaluation:
    attack: str
    classes: list[str]
    fold_accuracy: list[float]
    y_true: np.ndarray = field(repr=False)
    y_pred: np.ndarray = field(repr=False)

    @property
    def accuracy(self) -> float:
        return float(np.mean(self.fold_accuracy))

    @property
    def accuracy_std(self) -> float:
        return float(np.std(self.fold_accuracy))

    @property
    def chance(self) -> float:
        """Accuracy of always guessing the most common class."""
        _, counts = np.unique(self.y_true, return_counts=True)
        return float(counts.max() / counts.sum())

    def per_class(self) -> dict[str, dict[str, float]]:
        p, r, f1, n = precision_recall_fscore_support(
            self.y_true, self.y_pred, labels=self.classes, zero_division=0)
        return {c: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f1[i]), "n": int(n[i])}
                for i, c in enumerate(self.classes)}

    def confusion(self) -> np.ndarray:
        return confusion_matrix(self.y_true, self.y_pred, labels=self.classes)

    def summary(self) -> dict:
        return {"attack": self.attack, "accuracy": self.accuracy, "accuracy_std": self.accuracy_std,
                "chance": self.chance, "folds": self.fold_accuracy, "n": int(len(self.y_true)),
                "per_class": self.per_class(), "classes": self.classes,
                "confusion": self.confusion().tolist()}


def labels(traces: list[Trace], key: str) -> np.ndarray:
    return np.array([trace.meta[key] for trace in traces])


def stratified_splits(y: np.ndarray, folds: int = 5, seed: int = 0):
    return list(StratifiedKFold(folds, shuffle=True, random_state=seed).split(y, y))


def held_out_site_splits(traces: list[Trace]):
    """Folds where the test sites were never seen in training.

    Fold k tests on the k-th site of every category and trains on the rest.
    A category classifier that only memorised sites scores at chance here.
    """
    category, site = labels(traces, "category"), labels(traces, "site")
    sites_by_category = {c: sorted(set(site[category == c])) for c in sorted(set(category))}
    folds = min(len(sites) for sites in sites_by_category.values())
    splits = []
    for k in range(folds):
        held_out = {sites[k] for sites in sites_by_category.values()}
        test = np.isin(site, list(held_out))
        splits.append((np.flatnonzero(~test), np.flatnonzero(test)))
    return splits


def evaluate(attack, traces: list[Trace], y: np.ndarray, splits, seed: int = 0) -> Evaluation:
    X = attack.transform(traces)
    fold_accuracy, y_true, y_pred = [], [], []
    for fold, (train, test) in enumerate(splits):
        model = attack.new_model(seed + fold)
        model.fit(X[train], y[train])
        predicted = model.predict(X[test])
        fold_accuracy.append(float(accuracy_score(y[test], predicted)))
        y_true.append(y[test])
        y_pred.append(predicted)
    return Evaluation(attack.name, sorted(set(y)), fold_accuracy,
                      np.concatenate(y_true), np.concatenate(y_pred))
