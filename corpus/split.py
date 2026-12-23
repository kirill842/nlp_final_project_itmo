import sys
from collections import defaultdict

from corpus.dataset import groq, key, read, ruatd


def excluded_texts(validation, external):
    excluded = {key(row["text"]) for row in external}
    for row in external:
        position = row["id"].rsplit("_", 1)[-1]
        if not position.isdecimal() or int(position) >= len(validation):
            print(
                f"ood_set.csv: неизвестная позиция в val.csv для {row['id']}",
                file=sys.stderr,
            )
            return None
        excluded.add(key(validation[int(position)]["Text"]))
    return excluded


def complete_groups(rows, excluded):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["source"]].append(row)
    keep = set()
    for source, group in grouped.items():
        if len(group) != 3:
            continue
        labels = sorted(row["is_machine"] for row in group)
        if labels != ["0", "1", "1"] or len({row["model"] for row in group}) != 3:
            print(f"local.csv: неверный состав тройки {source}", file=sys.stderr)
            return []
        if not any(key(row["text"]) in excluded for row in group):
            keep.add(source)
    return [row for row in rows if row["source"] in keep]


def holdout(root):
    rows = read(
        "datasets/local.csv", ("id", "source", "model", "task", "text", "is_machine")
    )
    validation = ruatd(root, "val")
    external = groq()
    if not rows or not validation or not external:
        return []
    excluded = excluded_texts(validation, external)
    if excluded is None:
        return []
    result = complete_groups(rows, excluded)
    if not result or len({key(row["text"]) for row in result}) != len(result):
        print(
            "local.csv: нет полных троек или найдены повторяющиеся тексты",
            file=sys.stderr,
        )
        return []
    if len({row["id"] for row in result}) != len(result):
        print("local.csv: обнаружены дубли id", file=sys.stderr)
        return []
    return result
