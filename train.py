"""Train and evaluate the résumé tagger."""
import argparse
import hashlib
import json
import os
import random
from pathlib import Path

os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")
import numpy as np
import tensorflow as tf
import tf_keras as keras
from transformers import AutoConfig, AutoTokenizer, TFAutoModel, TFAutoModelForTokenClassification

from dataset import training_view
from utils import evaluate, load_data, split_data, training_arrays


def transfer_encoder(base, labels):
    """Reuse a complete encoder and initialize a fresh résumé classifier."""
    encoder, info = TFAutoModel.from_pretrained(base, output_loading_info=True)
    if info.get("missing_keys") or info.get("mismatched_keys"):
        raise ValueError(f"Incomplete source encoder: {info}")
    config = encoder.config
    config.label2id = labels
    config.id2label = {v: k for k, v in labels.items()}
    model = TFAutoModelForTokenClassification.from_config(config)
    model(model.dummy_inputs, training=False)
    target = getattr(model, model.base_model_prefix)
    source = getattr(encoder, encoder.base_model_prefix)
    target.set_weights(source.get_weights())
    print("Transferred encoder tensors", len(source.weights))
    print("Initial classifier SHA256", hashlib.sha256(model.classifier.kernel.numpy()).hexdigest())
    return model


def train(base="distilbert-base-uncased", output="runs/ner", epochs=8,
          layout=False, learning_rate=4e-5, validation_only=False, clean=False, encoder_only=False):
    if epochs < 1:
        raise ValueError("Provide at least one training epoch")
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Choose an empty output directory to avoid overwriting {output}")
    random.seed(42)
    np.random.seed(42)
    tf.random.set_seed(42)
    docs = load_data()
    train_ids, dev, test = split_data(docs)
    if clean:
        docs, train_ids = training_view(docs, train_ids)
    print("Train, validation, test", len(train_ids), len(dev), len(test))
    architecture = AutoConfig.from_pretrained(base).model_type
    source = base
    if architecture == "distilbert" and not encoder_only and Path(base).is_dir():
        if not (Path(base) / "tokenizer_config.json").exists():
            source = "distilbert-base-uncased"
    tokenizer = AutoTokenizer.from_pretrained(source, use_fast=True)
    x, y, labels = training_arrays(tokenizer, docs, train_ids, layout)
    local_config = Path(base) / "config.json"
    if local_config.exists() and not encoder_only:
        config = json.loads(local_config.read_text())
        if config.get("label2id") != labels and any(
                arch.endswith("ForTokenClassification") for arch in config.get("architectures", [])):
            raise ValueError("The checkpoint BIO tag mapping differs from the training data")
    if encoder_only:
        model = transfer_encoder(base, labels)
    else:
        model = TFAutoModelForTokenClassification.from_pretrained(
            base, label2id=labels, id2label={v: k for k, v in labels.items()},
            use_safetensors=False)
    print("Model", architecture, "parameters", model.count_params())
    model.config.boundary_decoder = None
    model.config.cleaned_annotations = clean
    model.config.line_separators = layout
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=learning_rate, clipnorm=1.0),
                  loss=model.hf_compute_loss)
    best = -1
    history = []
    for epoch in range(1, epochs + 1):
        history_row = model.fit(x, y, batch_size=8, shuffle=True, verbose=2)
        score = evaluate(model, tokenizer, docs, dev)["full"]
        print("Epoch", epoch, "validation", score)
        history.append(dict(epoch=epoch, loss=history_row.history["loss"][0], validation=score))
        if score["f1"] > best:
            best, best_epoch = score["f1"], epoch
            model.save_pretrained(output, safe_serialization=False)
            tokenizer.save_pretrained(output)
        elif epoch - best_epoch >= 2:
            break
    report = dict(best_epoch=best_epoch, history=history)
    if not validation_only:
        model = TFAutoModelForTokenClassification.from_pretrained(output)
        report.update(evaluate(model, tokenizer, docs, test), test_indices=test)
        print("Test", report["full"])
    (output / "scores.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="distilbert-base-uncased")
    parser.add_argument("--output", default="runs/ner")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--layout", action="store_true")
    parser.add_argument("--learning-rate", type=float, default=4e-5)
    parser.add_argument("--validation-only", action="store_true")
    parser.add_argument("--clean", action="store_true")
    parser.add_argument("--encoder-only", action="store_true",
                        help="Load only the source encoder and reset the task head")
    train(**vars(parser.parse_args()))
