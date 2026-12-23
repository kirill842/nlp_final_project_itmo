import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from corpus.dataset import arguments, write
from corpus.split import holdout


def encode(tokenizer, texts, device):
    tokens = tokenizer(
        texts, padding=True, truncation=True, max_length=96, return_tensors="pt"
    )
    return tokens.to(device)


@torch.no_grad()
def predict(model, tokenizer, examples, batch_size):
    model.eval()
    for start in range(0, len(examples), batch_size):
        batch = examples[start : start + batch_size]
        ids, texts = zip(*batch)
        tokens = encode(tokenizer, list(texts), model.device)
        probabilities = model(**tokens).logits.softmax(-1)[:, 1].tolist()
        yield from zip(ids, probabilities)


def main():
    rows = holdout(arguments().root)
    if not rows:
        return
    examples = [(row["id"], row["text"]) for row in rows]
    tokenizer = AutoTokenizer.from_pretrained("checkpoint")
    model = AutoModelForSequenceClassification.from_pretrained("checkpoint")
    write(
        "results/local_bert.csv",
        ["id", "bert"],
        predict(model, tokenizer, examples, 32),
    )


if __name__ == "__main__":
    main()
