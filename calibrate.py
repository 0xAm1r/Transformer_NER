"""Choose a checkpoint and BIO decoder using only training and validation data."""
import argparse
import json
from pathlib import Path

from boundaries import fit_boundaries
from dataset import training_view
from infer import load_checkpoint
from utils import (decode_documents, document_logits, encode, evaluate, load_data,
                   score_predictions, spans, split_data)


def select_decoder(model, tokenizer, docs, train, dev):
    cleaned = getattr(model.config, "cleaned_annotations", False)
    if cleaned:
        docs, train = training_view(docs, train)
    def training_examples():
        for i in train:
            text = docs[i]["content"]
            _, offsets = encode(tokenizer, text)
            real = offsets[:, 0] < offsets[:, 1]
            yield text, offsets[real], spans(docs[i], repair=True)

    examples = training_examples()
    labels = model.config.id2label
    weights = fit_boundaries(examples, [labels[i] for i in range(len(labels))])
    documents = list(document_logits(model, tokenizer, [docs[i]["content"] for i in dev]))
    candidates = [None]
    for scale, penalties in [(0, [0, 1]), (0.25, [2, 4]), (0.5, [4, 6, 8]), (0.75, [8, 10])]:
        for penalty in penalties:
            candidates.append(dict(weights=weights if scale else {}, scale=scale, penalty=penalty))

    trials = []
    for decoder in candidates:
        predictions = decode_documents(documents, labels, decoder)
        validation = score_predictions(docs, dev, predictions, legacy_profiles=cleaned)["full"]
        params = {k: v for k, v in (decoder or {}).items() if k != "weights"}
        trials.append(dict(parameters=params, validation=validation))
    best = max(range(len(trials)), key=lambda i: trials[i]["validation"]["f1"])
    return candidates[best], trials[best], trials


def calibrate(checkpoints, output="runs/best"):
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Choose an empty directory instead of {output}")
    docs = load_data()
    train, dev, test = split_data(docs)
    trials = {}
    best = -1
    for checkpoint in checkpoints:
        model, tokenizer = load_checkpoint(checkpoint)
        decoder, chosen, trials[str(checkpoint)] = select_decoder(model, tokenizer, docs, train, dev)
        print(checkpoint, chosen)
        if chosen["validation"]["f1"] > best:
            best = chosen["validation"]["f1"]
            winner = str(checkpoint)
            selected = decoder
    model, tokenizer = load_checkpoint(winner)
    model.config.boundary_decoder = selected
    model.save_pretrained(output, safe_serialization=False)
    tokenizer.save_pretrained(output)
    model, tokenizer = load_checkpoint(output)
    report = evaluate(model, tokenizer, docs, test)
    report.update(checkpoint=winner, validation_trials=trials, test_indices=test,
                  parameters={k: v for k, v in (selected or {}).items() if k != "weights"})
    (output / "scores.json").write_text(json.dumps(report, indent=2) + "\n")
    print("Test", report["full"])
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoints", nargs="+")
    parser.add_argument("--output", default="runs/best")
    args = parser.parse_args()
    calibrate(args.checkpoints, args.output)
