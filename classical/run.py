import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from analysis.evaluation import METRICS, metrics
from classical.features import NGRAMS
from corpus.dataset import arguments, training_sets, write


def train_models(train, texts):
    inputs = [row["Text"] for row in train]
    labels = [int(row["Class"] == "M") for row in train]
    scores = {"constant": np.ones(len(texts))}
    for name, span in NGRAMS.items():
        vectorizer = TfidfVectorizer(
            analyzer=name,
            ngram_range=span,
            min_df=5,
            max_features=80000,
            sublinear_tf=True,
        )
        model = LogisticRegression(C=4, solver="liblinear", random_state=42)
        model.fit(vectorizer.fit_transform(inputs), labels)
        scores[name] = model.predict_proba(vectorizer.transform(texts))[:, 1]
        joblib.dump((vectorizer, model), name + ".joblib")
        print(name, "done", flush=True)
    scores["mean"] = (scores["word"] + scores["char"]) / 2
    return scores


def summarize(texts, splits, groups, target, scores):
    lengths = np.array([len(text) for text in texts])
    usable = np.array([bool(text.strip()) for text in texts])
    summary = []
    details = []
    for subset in ("val", "ood"):
        mask = (splits == subset) & usable
        for name, probabilities in scores.items():
            values = metrics(target[mask], probabilities[mask])
            summary.append([subset, name, *np.round(values, 5)])
            correct = (probabilities >= 0.5) == target
            for label in sorted(set(groups[mask])):
                selected = mask & (groups == label)
                details.append(
                    [
                        subset,
                        name,
                        label,
                        selected.sum(),
                        correct[selected].sum(),
                        np.median(lengths[selected]),
                    ]
                )
    return summary, details


def run(root):
    data = training_sets(root)
    if not data:
        return
    train, validation, external = data
    texts = [row["Text"] for row in validation] + [row["text"] for row in external]
    target = np.array(
        [int(row["Class"] == "M") for row in validation]
        + [int(row["is_machine"]) for row in external]
    )
    groups = np.array(
        [row["Class"] for row in validation] + [row["task"] for row in external]
    )
    ids = [row["Id"] for row in validation] + [row["id"] for row in external]
    splits = np.array(["val"] * len(validation) + ["ood"] * len(external))
    scores = train_models(train, texts)
    summary, details = summarize(texts, splits, groups, target, scores)
    write(
        "results/predictions.csv",
        ["split", "id", "group", "target", *scores],
        zip(splits, ids, groups, target, *scores.values()),
    )
    write("results/metrics.csv", ["split", "model", *METRICS], summary)
    write(
        "results/groups.csv",
        ["split", "model", "group", "n", "correct", "median_chars"],
        details,
    )


if __name__ == "__main__":
    run(arguments().root)
