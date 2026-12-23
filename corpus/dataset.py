import argparse
import csv
import sys
from pathlib import Path


def arguments(*, cache=False, model=False):
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path, help="Каталог с train.csv и val.csv")
    if cache:
        parser.add_argument("--cached", action="store_true")
    if model:
        parser.add_argument("model", nargs="?", default="cointegrated/rubert-tiny2")
    args = parser.parse_args()
    return args


def read(path, columns=()):
    path = Path(path)
    if not path.is_file():
        print(f"Нет файла {path}", file=sys.stderr)
        return []
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        missing = set(columns).difference(reader.fieldnames or [])
        if missing:
            print(
                f"{path}: отсутствуют поля {', '.join(sorted(missing))}",
                file=sys.stderr,
            )
            return []
        rows = list(reader)
    if not rows:
        print(f"{path}: нет данных", file=sys.stderr)
        return []
    if any(None in row or None in row.values() for row in rows):
        print(f"{path}: неверное количество полей в записи", file=sys.stderr)
        return []
    return rows


def write(path, header, rows):
    with open(path, "w", encoding="utf8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(header)
        writer.writerows(rows)


def key(text):
    return " ".join(text.lower().split())


def ruatd(root, split):
    path = root / f"{split}.csv"
    rows = read(path, ("Id", "Text", "Class"))
    if any(row["Class"] not in {"H", "M"} or not row["Id"] for row in rows):
        print(f"{path}: нужны Id и метка H или M", file=sys.stderr)
        return []
    return rows


def groq():
    rows = read("datasets/ood_set.csv", ("id", "text", "task", "is_machine"))
    if any(row["is_machine"] not in {"0", "1"} for row in rows):
        print("ood_set.csv: ожидаются метки 0 или 1", file=sys.stderr)
        return []
    return rows


def training_sets(root):
    validation = ruatd(root, "val")
    external = groq()
    if not validation or not external:
        return None
    excluded = {key(row["Text"]) for row in validation}
    excluded.update(key(row["text"]) for row in external)
    train = [row for row in ruatd(root, "train") if key(row["Text"]) not in excluded]
    if len({row["Class"] for row in train}) != 2:
        print("train.csv: после фильтрации нужны оба класса", file=sys.stderr)
        return None
    return train, validation, external


def aligned(rows, predictions, filename):
    if (
        not rows
        or not predictions
        or [row["id"] for row in rows] != [row["id"] for row in predictions]
    ):
        print(
            f"{filename}: порядок или состав идентификаторов не совпадает с данными",
            file=sys.stderr,
        )
        return False
    return True
