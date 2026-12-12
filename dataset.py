"""Write cleaned dataset copies and an annotation audit to runs/data."""
import json
from pathlib import Path

from transformers import DistilBertTokenizerFast

from src.dataset import clean_partition, clean_training, load_data, spans, split_data
from src.utils import encode


def audit(output="runs/data"):
    tokenizer = DistilBertTokenizerFast.from_pretrained("distilbert-base-uncased")
    docs = load_data()
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    summary = {}
    for name, ids in zip(("train", "validation", "test"), split_data(docs)):
        prepare = clean_training if name == "train" else clean_partition
        clean, counts, review = prepare(docs, ids)
        summary[name] = counts
        with (output / f"{name}.jsonl").open("w", encoding="utf-8") as file:
            for i, doc in clean.items():
                _, offsets = encode(tokenizer, doc["content"])
                starts, ends = map(set, offsets.T)
                for s, e, label in sorted(spans(doc)):
                    if s not in starts or e not in ends:
                        review.append(dict(document=i, reason="partial_token", span=(s, e, label)))
                        counts["partial_tokens"] += 1
                print(json.dumps(dict(doc, source_index=i), ensure_ascii=False), file=file)
        (output / f"{name}_review.json").write_text(json.dumps(review, indent=2) + "\n")
    report = json.dumps(summary, indent=2) + "\n"
    (output / "audit.json").write_text(report)
    print(report)


if __name__ == "__main__":
    audit()
