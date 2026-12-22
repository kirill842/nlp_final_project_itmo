import sys

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold

from analysis.evaluation import HEADER, bootstrap, evaluate, save_intervals
from classical.features import BASE_MODELS, NGRAMS, predict_logistic, style_features
from corpus.dataset import aligned, arguments, read, write
from corpus.split import holdout

FOLDS = 5


def local_tfidf(mode, train, labels, test):
    vectorizer = TfidfVectorizer(analyzer=mode, ngram_range=NGRAMS[mode], min_df=2)
    model = LogisticRegression(C=4, class_weight="balanced")
    model.fit(vectorizer.fit_transform(train), labels)
    return model.predict_proba(vectorizer.transform(test))[:, 1]


def cross_validate(rows, prior, target):
    groups = np.array([row["source"] for row in rows])
    sources = np.unique(groups)
    if len(sources) < FOLDS:
        print("Для проверки нужно хотя бы пять разных исходников", file=sys.stderr)
        return None
    texts = np.array([row["text"] for row in rows])
    style = np.array([style_features(text) for text in texts])
    inputs = {
        "length": style[:, [0]],
        "format": style[:, [0, -1]],
        "style": style,
        "prior": prior,
        "fusion": np.c_[prior, style],
    }
    names = ("length", "format", "style", "word", "char", "prior", "fusion", "ensemble")
    scores = {name: np.zeros(len(rows)) for name in names}
    folds = np.zeros(len(rows), int)
    splitter = KFold(FOLDS, shuffle=True, random_state=42)
    for number, (_, indices) in enumerate(splitter.split(sources), 1):
        test = np.isin(groups, sources[indices])
        train = ~test
        folds[test] = number
        for mode in NGRAMS:
            scores[mode][test] = local_tfidf(
                mode, texts[train], target[train], texts[test]
            )
        for name, values in inputs.items():
            scores[name][test] = predict_logistic(
                values[train], target[train], values[test]
            )
    scores["ensemble"] = 0.5 * scores["fusion"] + 0.25 * (
        scores["word"] + scores["char"]
    )
    return folds, scores


def main():
    rows = holdout(arguments().root)
    saved = read("results/local_scores.csv", ("id", *BASE_MODELS))
    if not aligned(rows, saved, "results/local_scores.csv"):
        return
    prior = np.array([[float(row[name]) for name in BASE_MODELS] for row in saved])
    target = np.array([int(row["is_machine"]) for row in rows])
    result = cross_validate(rows, prior, target)
    if not result:
        return
    folds, scores = result
    results = list(evaluate("all", target, scores))
    for number in range(1, FOLDS + 1):
        results.extend(evaluate(number, target, scores, folds == number))
    ids = [row["id"] for row in rows]
    write(
        "results/cv_scores.csv",
        ["id", "fold", "target", *scores],
        zip(ids, folds, target, *scores.values()),
    )
    write("results/cv.csv", HEADER, results)
    save_intervals(
        "results/cv_intervals.csv", bootstrap(rows, target, scores), "ensemble", "model"
    )


if __name__ == "__main__":
    main()
