import random
import sys

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from corpus.dataset import arguments, training_sets, write
from neural.predict import encode, predict

BATCH_SIZE = 64


def train_epoch(model, tokenizer, rows):
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-5)
    model.train()
    for start in range(0, len(rows), BATCH_SIZE):
        batch = rows[start : start + BATCH_SIZE]
        labels = torch.tensor(
            [int(row["Class"] == "M") for row in batch], device=model.device
        )
        tokens = encode(tokenizer, [row["Text"] for row in batch], model.device)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = model(**tokens, labels=labels).loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if start % 12800 == 0:
            print(start, loss.item(), flush=True)


def main():
    args = arguments(model=True)
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        print("Для обучения нужна видеокарта с CUDA и BF16", file=sys.stderr)
        return
    data = training_sets(args.root)
    if not data:
        return
    train, validation, external = data
    random.Random(42).shuffle(train)
    torch.manual_seed(42)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model, num_labels=2
    ).cuda()
    train_epoch(model, tokenizer, train)
    model.save_pretrained("checkpoint")
    tokenizer.save_pretrained("checkpoint")
    examples = [(row["Id"], row["Text"]) for row in validation]
    examples.extend((row["id"], row["text"]) for row in external)
    write(
        "results/bert.csv",
        ["id", "bert"],
        predict(model, tokenizer, examples, BATCH_SIZE),
    )


if __name__ == "__main__":
    main()
