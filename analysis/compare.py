import sys

import joblib
import numpy as np

from analysis.evaluation import HEADER, bootstrap, evaluate, save_intervals
from classical.features import BASE_MODELS, NGRAMS, predict_logistic, style_features
from corpus.dataset import aligned, arguments, groq, key, read, ruatd, write
from corpus.split import holdout


def reference_predictions():
    predictions = read(
        "results/predictions.csv", ("id", "split", "target", "mean", "word", "char")
    )
    neural = read("results/bert.csv", ("id", "bert"))
    if not aligned(predictions, neural, "results/bert.csv"):
        return None
    for row, estimate in zip(predictions, neural):
        row["bert"] = estimate["bert"]
    validation = [row for row in predictions if row["split"] == "val"]
    external = [row for row in predictions if row["split"] == "ood"]
    original = groq()
    if not aligned(original, external, "results/predictions.csv"):
        return None
    usable = [
        dict(row, text=source["text"])
        for row, source in zip(external, original)
        if key(source["text"])
    ]
    if {row["target"] for row in usable} != {"0", "1"}:
        print(
            "В непустых текстах Groq должны присутствовать оба класса", file=sys.stderr
        )
        return None
    return validation, usable


def base_predictions(rows, cached):
    if cached:
        saved = read("results/local_scores.csv", ("id", *BASE_MODELS))
        if not aligned(rows, saved, "results/local_scores.csv"):
            return None
        return {
            name: np.array([float(row[name]) for row in saved]) for name in BASE_MODELS
        }
    neural = read("results/local_bert.csv", ("id", "bert"))
    if not aligned(rows, neural, "results/local_bert.csv"):
        return None
    texts = [row["text"] for row in rows]
    scores = {}
    for name in NGRAMS:
        vectorizer, model = joblib.load(name + ".joblib")
        scores[name] = model.predict_proba(vectorizer.transform(texts))[:, 1]
    scores["bert"] = np.array([float(row["bert"]) for row in neural])
    return scores


def adapt(external, local, base):
    labels = np.array([int(row["target"]) for row in external])
    train_style = np.array([style_features(row["text"]) for row in external])
    test_style = np.array([style_features(row["text"]) for row in local])
    train_scores = np.array(
        [[float(row[name]) for name in BASE_MODELS] for row in external]
    )
    test_scores = np.column_stack([base[name] for name in BASE_MODELS])
    mean = (base["word"] + base["char"]) / 2
    return {
        **base,
        "mean": mean,
        "blend": (mean + base["bert"]) / 2,
        "style": predict_logistic(train_style, labels, test_style),
        "stack": predict_logistic(train_scores, labels, test_scores),
        "hybrid": predict_logistic(
            np.c_[train_scores, train_style], labels, np.c_[test_scores, test_style]
        ),
    }


def comparisons(validation, external, local, target, scores):
    for tag, rows in [("val", validation), ("ood", external)]:
        bert = np.array([float(row["bert"]) for row in rows])
        mean = np.array([float(row["mean"]) for row in rows])
        labels = np.array([int(row["target"]) for row in rows])
        yield from evaluate(tag, labels, {"bert": bert, "blend": (mean + bert) / 2})
    yield from evaluate("local", target, scores)
    for field in ("model", "task"):
        for label in sorted({row[field] for row in local} - {"human"}):
            mask = np.array([row[field] in ("human", label) for row in local])
            yield from evaluate(label, target, scores, mask)


def main():
    args = arguments(cache=True)
    reference = reference_predictions()
    if not reference:
        return
    validation, external = reference
    local = holdout(args.root)
    if len(local) < 420:
        print(
            "Для основного сравнения нужно не менее 140 полных троек", file=sys.stderr
        )
        return
    texts = {key(row["text"]) for row in local}
    training = ruatd(args.root, "train")
    if not training:
        return
    if any(key(row["Text"]) in texts for row in training):
        print("Локальная выборка пересекается с train.csv", file=sys.stderr)
        return
    target = np.array([int(row["is_machine"]) for row in local])
    base = base_predictions(local, args.cached)
    if not base:
        return
    scores = adapt(external, local, base)
    results = list(comparisons(validation, external, local, target, scores))
    ids = [row["id"] for row in local]
    write(
        "results/local_scores.csv",
        ["id", "target", *scores],
        zip(ids, target, *scores.values()),
    )
    write("results/comparison.csv", HEADER, results)
    save_intervals(
        "results/intervals.csv", bootstrap(local, target, scores), "hybrid", "method"
    )


if __name__ == "__main__":
    main()
