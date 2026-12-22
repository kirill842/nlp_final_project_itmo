import re

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

BASE_MODELS = ("word", "char", "bert")
NGRAMS = {"word": (1, 2), "char": (3, 4)}


def style_features(text):
    words = re.findall(r"\w+", text.lower())
    count = max(1, len(words))
    length = max(1, len(text))
    return [
        np.log1p(len(text)),
        len(set(words)) / count,
        sum(map(len, words)) / count,
        sum(c.isupper() for c in text) / length,
        sum(c.isdigit() for c in text) / length,
        text.count(",") / count,
        sum(c in "!?.…" for c in text) / count,
        sum(c in "«»—:;()" for c in text) / count,
        int(text.endswith(".")),
    ]


def predict_logistic(train, labels, test):
    model = make_pipeline(
        StandardScaler(), LogisticRegression(C=0.1, class_weight="balanced")
    )
    return model.fit(train, labels).predict_proba(test)[:, 1]
