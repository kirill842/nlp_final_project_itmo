import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    roc_auc_score,
)

from corpus.dataset import write

METRICS = ("accuracy", "balanced", "f1", "auc")
HEADER = ("split", "model", "n", *METRICS)


def metrics(target, probabilities):
    predicted = probabilities >= 0.5
    return (
        accuracy_score(target, predicted),
        balanced_accuracy_score(target, predicted),
        f1_score(target, predicted),
        roc_auc_score(target, probabilities),
    )


def evaluate(tag, target, scores, mask=None):
    if mask is None:
        mask = slice(None)
    labels = target[mask]
    for name, probabilities in scores.items():
        values = metrics(labels, probabilities[mask])
        yield [tag, name, len(labels), *np.round(values, 5)]


def bootstrap(rows, target, scores):
    sources = list(dict.fromkeys(row["source"] for row in rows))
    positions = {source: index for index, source in enumerate(sources)}
    groups = np.array([positions[row["source"]] for row in rows])
    weights = np.where(target == 0, 0.5, 0.25)
    count = len(sources)
    indices = np.random.default_rng(42).integers(0, count, (5000, count))
    samples = {}
    for name, probabilities in scores.items():
        correct = (probabilities >= 0.5) == target
        per_source = np.bincount(groups, weights=correct * weights)
        samples[name] = per_source[indices].mean(axis=1)
    return samples


def save_intervals(path, samples, reference, column):
    difference = f"{reference}_minus_{column}"
    header = [column, "low", "high", difference + "_low", difference + "_high"]
    estimates = []
    for name, values in samples.items():
        delta = samples[reference] - values
        estimates.append(
            [
                name,
                *np.quantile(values, [0.025, 0.975]),
                *np.quantile(delta, [0.025, 0.975]),
            ]
        )
    write(path, header, estimates)
