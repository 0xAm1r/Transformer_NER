"""Extract named entities from standard input with a saved checkpoint."""
import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")
from transformers import AutoTokenizer, TFAutoModelForTokenClassification

from utils import predict


def default_checkpoint():
    for path in ("runs/clean_best", "runs/best", "runs/clean"):
        if (Path(path) / "scores.json").is_file():
            return path
    return "runs/ner"


def load_checkpoint(path=None):
    if path is None:
        path = default_checkpoint()
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = TFAutoModelForTokenClassification.from_pretrained(path, local_files_only=True)
    return model, tokenizer


def extract(model, tokenizer, text):
    return [dict(text=text[s:e], start=s, end=e, label=kind)
            for s, e, kind in predict(model, tokenizer, [text])[0]]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=default_checkpoint())
    args = parser.parse_args()
    print(json.dumps(extract(*load_checkpoint(args.model), sys.stdin.read()),
                     ensure_ascii=False, indent=2))
