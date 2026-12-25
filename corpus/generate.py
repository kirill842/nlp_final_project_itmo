import csv
import random
import re
import subprocess
import sys
from pathlib import Path

from corpus.dataset import arguments, groq, key, read, ruatd
from corpus.ollama_client import LLAMA, QWEN, request_text
from corpus.split import excluded_texts

PROMPTS = {
    "paraphrase": "Перефразируй текст, сохранив смысл.",
    "continue": "Напиши одно следующее предложение, не повторяя исходный текст.",
}
HEADER = ("id", "source", "model", "task", "text", "is_machine")


def sample_sources(root):
    external = groq()
    training = ruatd(root, "train")
    validation = ruatd(root, "val")
    if not external or not training or not validation:
        return None
    seen = excluded_texts(validation, external)
    if seen is None:
        return None
    seen.update(key(row["Text"]) for row in training)
    pool = []
    for row in validation:
        text = row["Text"].strip()
        if row["Class"] != "H" or key(text) in seen:
            continue
        if (
            55 <= len(text) <= 145
            and text.endswith(".")
            and not re.search(r"@|http|\d{6}", text)
        ):
            pool.append((row["Id"], text))
            seen.add(key(text))
    if len(pool) < 150:
        print(f"Для выборки нужны 150 текстов, доступно {len(pool)}", file=sys.stderr)
        return None
    return random.Random(123).sample(pool, 150), seen


def generate_answer(model, task, text, index, seen):
    prompt = (
        PROMPTS[task]
        + " Верни только результат на русском языке без пояснений.\n\n"
        + text
    )
    for attempt in range(4):
        options = {
            "seed": 123 + index + attempt,
            "temperature": 0.7,
            "num_ctx": 1024,
            "num_predict": 96,
        }
        settings = {"think": False} if model == LLAMA else {}
        answer = request_text(model, prompt, options, **settings)
        if len(re.findall("[а-яА-Я]", answer)) >= 12 and key(answer) not in seen:
            return answer
    return ""


def main():
    sources = sample_sources(arguments().root)
    if not sources:
        return
    sample, seen = sources
    path = Path("datasets/local.csv")
    existing = path.exists() and path.stat().st_size > 0
    saved = read(path, HEADER) if existing else []
    if existing and not saved:
        return
    originals = [
        (row["source"], row["text"]) for row in saved if row["model"] == "human"
    ]
    if existing and (not originals or originals != sample[: len(originals)]):
        print(
            "Состав исходников изменился. Для нового сбора используйте отдельную копию проекта без datasets/local.csv.",
            file=sys.stderr,
        )
        return
    done = {row["id"] for row in saved}
    if len(done) != len(saved):
        print("datasets/local.csv: повторяющиеся идентификаторы", file=sys.stderr)
        return
    with path.open("a", encoding="utf8", newline="") as file:
        writer = csv.writer(file)
        if not existing:
            writer.writerow(HEADER)
        for model in ("human", LLAMA, QWEN):
            used = False
            for index, (source, text) in enumerate(sample):
                row_id = f"{model}_{source}"
                if row_id in done:
                    continue
                task, answer = "human", text
                if model != "human":
                    used = True
                    task = "paraphrase" if index % 2 == 0 else "continue"
                    answer = generate_answer(model, task, text, index, seen)
                    if not answer:
                        print("skipped", row_id)
                        continue
                writer.writerow(
                    [row_id, source, model, task, answer, int(model != "human")]
                )
                file.flush()
            if used:
                subprocess.run(["ollama", "stop", model], check=False)


if __name__ == "__main__":
    main()
