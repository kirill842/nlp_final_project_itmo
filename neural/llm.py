import csv
import sys
from pathlib import Path

import numpy as np

from analysis.evaluation import HEADER, evaluate
from corpus.dataset import arguments, groq, read, write
from corpus.ollama_client import LLAMA, request_text
from corpus.split import holdout

PREFIX = "Определи происхождение русского текста. 0 — человек, 1 — нейросеть. Верни только цифру.\n"


def demonstrations(rows):
    examples = []
    for task in ("human", "paraphrase", "human", "continue"):
        candidates = (
            row
            for row in rows
            if row["task"] == task
            and 45 <= len(row["text"]) <= 140
            and row not in examples
        )
        example = next(candidates, None)
        if not example:
            print(f"ood_set.csv: не хватает примеров для {task}", file=sys.stderr)
            return None
        examples.append(example)
    return "".join(
        f"Текст: {row['text']}\nОтвет: {row['is_machine']}\n" for row in examples
    )


def classify(prompt, text):
    options = {"num_predict": 4, "num_ctx": 1024, "temperature": 0, "seed": 42}
    answer = request_text(
        LLAMA,
        prompt + "Текст: " + text + "\nОтвет:",
        options,
        format={"type": "integer", "enum": [0, 1]},
    )
    if answer not in ("0", "1"):
        print("Ожидалась метка 0 или 1 от Llama", file=sys.stderr)
        return None
    return int(answer)


def predictions(rows, prompts, path):
    header = ("mode", "id", "answer")
    existing = path.exists() and path.stat().st_size > 0
    saved = read(path, header) if existing else []
    if existing and not saved:
        return None
    answers = {(row["mode"], row["id"]): row["answer"] for row in saved}
    if len(answers) != len(saved) or not set(answers.values()) <= {"0", "1"}:
        print(f"{path}: повтор ключа или неверная метка", file=sys.stderr)
        return None
    scores = {}
    with path.open("a", newline="") as file:
        writer = csv.writer(file)
        if not existing:
            writer.writerow(header)
        for mode, prompt in prompts.items():
            for row in rows:
                ident = (mode, row["id"])
                if ident not in answers:
                    answers[ident] = classify(prompt, row["text"])
                    if answers[ident] is None:
                        return None
                    writer.writerow([*ident, answers[ident]])
                    file.flush()
            scores[mode] = np.array([int(answers[mode, row["id"]]) for row in rows])
    return scores


def main():
    rows = holdout(arguments().root)
    examples = demonstrations(groq())
    if not rows or not examples:
        return
    prompts = {"zero": PREFIX, "few": PREFIX + examples}
    scores = predictions(rows, prompts, Path("results/llm.csv"))
    if not scores:
        return
    target = np.array([int(row["is_machine"]) for row in rows])
    write(
        "results/llm_metrics.csv",
        [*HEADER[:-1], "auc_binary"],
        evaluate("local", target, scores),
    )


if __name__ == "__main__":
    main()
