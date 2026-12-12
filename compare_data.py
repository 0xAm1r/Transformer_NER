"""Score saved checkpoints on original and reconciled annotations separately."""
import argparse
import json
from pathlib import Path

from src.dataset import clean_partition, load_data, split_data
from infer import load_checkpoint
from src.utils import predict, score_predictions


def compare(checkpoints):
    docs = load_data()
    test = split_data(docs)[2]
    clean, _, _ = clean_partition(docs, test)
    if list(clean) != test:
        raise ValueError("The reconciled test set does not match the benchmark documents")
    reports = {}
    for path in checkpoints:
        model, tokenizer = load_checkpoint(path)
        predictions = predict(model, tokenizer, [docs[i]["content"] for i in test])
        cleaned = getattr(model.config, "cleaned_annotations", False)
        original = score_predictions(docs, test, predictions, legacy_profiles=cleaned)
        if not cleaned:
            # The original corpus used the email tag exclusively for profile links.
            predictions = [[(s, e, "Profile URL" if k == "Email Address" else k)
                            for s, e, k in entities] for entities in predictions]
        reconciled = score_predictions(clean, test, predictions)
        reports[str(path)] = dict(original=original, reconciled=reconciled)
        print(path, "original", original["full"], "reconciled", reconciled["full"])
    return reports


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoints", nargs="+")
    parser.add_argument("--output", type=Path, default=Path("runs/data/comparison.json"))
    args = parser.parse_args()
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(compare(args.checkpoints), indent=2) + "\n")
