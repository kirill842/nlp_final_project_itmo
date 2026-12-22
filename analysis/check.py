import sys
from collections import defaultdict

import numpy as np

from analysis.evaluation import METRICS, metrics
from corpus.dataset import aligned, groq, read


def verify_scores(rows, summary, models, tag):
    reported = [row for row in summary if row["split"] == tag]
    if len(reported) != len(models) or {row["model"] for row in reported} != set(
        models
    ):
        return f"{tag}: неверный список моделей"
    labels = [row["target"] for row in rows]
    if set(labels) != {"0", "1"}:
        return f"{tag}: нужны метки обоих классов"
    target = np.array(labels, dtype=int)
    for result in reported:
        name = result["model"]
        if "n" in result and result["n"] != str(len(rows)):
            return f"{tag}/{name}: неверный размер выборки"
        values = np.array([row[name] for row in rows], dtype=float)
        if not np.all((values >= 0) & (values <= 1)):
            return f"{tag}/{name}: вероятность вне диапазона [0, 1]"
        expected = [float(result[field]) for field in METRICS]
        if not np.allclose(metrics(target, values), expected, rtol=0, atol=0.0000051):
            return f"{tag}/{name}: метрики не совпадают"
    return None


def check_baselines():
    models = ("constant", "word", "char", "mean")
    predictions = read("results/predictions.csv", ("id", "target", "split", *models))
    summary = read("results/metrics.csv", ("split", "model", *METRICS))
    usable = {row["id"] for row in groq() if row["text"].strip()}
    for tag, size in [("val", 21511), ("ood", 199)]:
        rows = [
            row
            for row in predictions
            if row["split"] == tag and (tag == "val" or row["id"] in usable)
        ]
        if len(rows) != size:
            return f"{tag}: ожидалось {size} строк"
        if any(
            not np.isclose(
                float(row["mean"]), (float(row["word"]) + float(row["char"])) / 2
            )
            for row in rows
        ):
            return f"{tag}: неверное среднее двух моделей"
        error = verify_scores(rows, summary, models, tag)
        if error:
            return error
    return None


def check_groups(rows, local):
    if len(rows) != 438 or len({row["id"] for row in rows}) != 438:
        return "Ожидалось 438 разных идентификаторов"
    folds = defaultdict(list)
    for row in rows:
        source = local.get(row["id"])
        if not source or source["is_machine"] != row["target"]:
            return f"Проверьте идентификатор и метку {row['id']}"
        folds[source["source"]].append(row["fold"])
    if len(folds) != 146 or any(
        len(group) != 3 or len(set(group)) != 1 for group in folds.values()
    ):
        return "Нужны 146 троек без пересечений между разбиениями"
    if {row["fold"] for row in rows} != set("12345"):
        return "Ожидались разбиения от 1 до 5"
    return None


def check_local():
    local = {
        row["id"]: row
        for row in read("datasets/local.csv", ("id", "source", "is_machine"))
    }
    methods = (
        "length",
        "format",
        "style",
        "word",
        "char",
        "prior",
        "fusion",
        "ensemble",
    )
    cv = read("results/cv_scores.csv", ("id", "fold", "target", *methods))
    error = check_groups(cv, local)
    if error:
        return error
    summary = read("results/cv.csv", ("split", "model", "n", *METRICS))
    for tag in ("all", "1", "2", "3", "4", "5"):
        subset = [row for row in cv if tag == "all" or row["fold"] == tag]
        error = verify_scores(subset, summary, methods, tag)
        if error:
            return error
    models = ("word", "char", "bert", "mean", "blend", "style", "stack", "hybrid")
    transfer = read("results/local_scores.csv", ("id", "target", *models))
    if not aligned(cv, transfer, "results/local_scores.csv"):
        return "Ошибка идентификаторов"
    if any(row["target"] != local[row["id"]]["is_machine"] for row in transfer):
        return "local_scores.csv: метки не совпадают с local.csv"
    error = verify_scores(transfer, read("results/comparison.csv"), models, "local")
    if error:
        return error
    return check_llm(cv)


def check_llm(rows):
    answers = read("results/llm.csv", ("id", "mode", "answer"))
    summary = read("results/llm_metrics.csv", ("model", "auc_binary"))
    if len(answers) != 876:
        return "Ожидалось 876 ответов Llama"
    predictions = [{"target": row["target"]} for row in rows]
    for mode in ("zero", "few"):
        subset = [row for row in answers if row["mode"] == mode]
        if not aligned(rows, subset, "results/llm.csv"):
            return "Ошибка идентификаторов"
        for result, answer in zip(predictions, subset):
            if answer["answer"] not in ("0", "1"):
                return "llm.csv: нужна метка 0 или 1"
            result[mode] = answer["answer"]
    normalized = [dict(row, auc=row["auc_binary"]) for row in summary]
    return verify_scores(predictions, normalized, ("zero", "few"), "local")


def main():
    error = check_baselines() or check_local()
    if error:
        return print(error, file=sys.stderr)
    print("Проверены RuATD, Groq, 146 троек, пять разбиений и 876 ответов Llama")


if __name__ == "__main__":
    main()
