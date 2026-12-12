"""Token alignment, windowing, decoding and exact-span evaluation."""
import numpy as np

from .boundaries import best_path
from .dataset import spans, trim_offset

LENGTH = 256
OVERLAP = 48


def label_map(annotations):
    kinds = sorted({label for entities in annotations for _, _, label in entities})
    names = ["O"] + [prefix + kind for kind in kinds for prefix in ("B-", "I-")]
    return {name: i for i, name in enumerate(names)}


def align(offsets, entities, ids):
    """Prefer shorter, more specific annotations when spans overlap."""
    tags = np.zeros(len(offsets), dtype=np.int32)
    starts, ends = offsets.T
    for s, e, kind in sorted(entities, key=lambda x: (x[0] - x[1], *x)):
        positions = np.flatnonzero((starts < e) & (ends > s) & (starts < ends))
        if positions.size:
            tags[positions] = ids["I-" + kind]
            tags[positions[0]] = ids["B-" + kind]
    return tags


def encode(tokenizer, text, layout=False):
    encoding = tokenizer(text.replace("\n", " "), add_special_tokens=False,
                         return_offsets_mapping=True, verbose=False)
    ids = encoding["input_ids"]
    offsets = [trim_offset(text, s, e) for s, e in encoding["offset_mapping"]]
    if layout:
        # Keep a separator for each line boundary, without changing text offsets.
        rows = []
        last = 0
        for token, (start, end) in zip(ids, offsets):
            if rows and "\n" in text[last:start]:
                rows.append((tokenizer.sep_token_id, (start, start)))
            rows.append((token, (start, end)))
            last = end
        ids = [token for token, _ in rows]
        offsets = [span for _, span in rows]
    return ids, np.array(offsets, dtype=int).reshape(-1, 2)


def windows(tokenizer, tokens, length=LENGTH, overlap=OVERLAP):
    """Yield context windows and a disjoint slice owned by each window."""
    width = length - 2
    if not 0 <= overlap < width:
        raise ValueError("Invalid overlap")
    for start in range(0, len(tokens), width - overlap):
        end = min(start + width, len(tokens))
        left = overlap // 2 if start else 0
        right = end - start - (overlap - overlap // 2 if end < len(tokens) else 0)
        ids = [tokenizer.cls_token_id, *tokens[start:end], tokenizer.sep_token_id]
        yield ids, slice(start + left, start + right), slice(1 + left, 1 + right)
        if end == len(tokens):
            break


def training_arrays(tokenizer, docs, indices, layout=False):
    annotations = [spans(docs[i], repair=True) for i in indices]
    ids = label_map(annotations)
    rows, masks, targets = [], [], []
    for i, entities in zip(indices, annotations):
        tokens, offsets = encode(tokenizer, docs[i]["content"], layout)
        tags = align(offsets, entities, ids)
        tags[offsets[:, 0] == offsets[:, 1]] = -100
        for row, source, local in windows(tokenizer, tokens):
            target = np.full(LENGTH, -100, dtype=np.int32)
            target[local] = tags[source]
            targets.append(target)
            masks.append([1] * len(row) + [0] * (LENGTH - len(row)))
            rows.append(row + [tokenizer.pad_token_id] * (LENGTH - len(row)))
    features = {"input_ids": np.asarray(rows, dtype=np.int32),
                "attention_mask": np.asarray(masks, dtype=np.int32)}
    return features, np.stack(targets), ids


def decode(offsets, tags):
    result = []
    previous = None
    for (s, e), tag in zip(offsets, tags, strict=True):
        if tag == "O":
            previous = None
            continue
        kind = tag[2:]
        if tag.startswith("I-") and result and previous == kind:
            result[-1] = (result[-1][0], int(e), kind)
        else:
            result.append((int(s), int(e), kind))
        previous = kind
    return result


def document_logits(model, tokenizer, texts, batch_size=8):
    layout = getattr(model.config, "line_separators", False)
    encoded = [encode(tokenizer, text, layout) for text in texts]
    output = [np.zeros((len(tokens), model.config.num_labels), dtype=np.float32) for tokens, _ in encoded]
    work = [(i, *window) for i, (tokens, _) in enumerate(encoded)
            for window in windows(tokenizer, tokens)]
    for start in range(0, len(work), batch_size):
        batch = work[start:start + batch_size]
        features = tokenizer.pad([{"input_ids": row} for _, row, _, _ in batch],
                                 return_tensors="tf", verbose=False)
        logits = model(dict(features), training=False).logits.numpy()
        for scores, (i, _, source, local) in zip(logits, batch):
            output[i][source] = scores[local]
    for text, (_, offsets), scores in zip(texts, encoded, output, strict=True):
        real = offsets[:, 0] != offsets[:, 1]
        yield text, offsets[real], scores[real]


def decode_documents(documents, id2label, decoder=None):
    results = []
    for text, offsets, scores in documents:
        path = (best_path(text, offsets, scores, **decoder) if decoder
                else scores.argmax(axis=1))
        results.append(decode(offsets, [id2label[int(t)] for t in path]))
    return results


def predict(model, tokenizer, texts, batch_size=8):
    documents = document_logits(model, tokenizer, list(texts), batch_size)
    return decode_documents(documents, model.config.id2label,
                            getattr(model.config, "boundary_decoder", None))


def metrics(gold, predicted):
    tp = len(gold & predicted)
    return dict(correct=tp, predicted=len(predicted), gold=len(gold),
                precision=tp / max(1, len(predicted)), recall=tp / max(1, len(gold)),
                f1=2 * tp / max(1, len(gold) + len(predicted)))


def evaluate(model, tokenizer, docs, indices):
    predictions = predict(model, tokenizer, [docs[i]["content"] for i in indices])
    return score_predictions(docs, indices, predictions,
                             legacy_profiles=getattr(model.config, "cleaned_annotations", False))


def score_predictions(docs, indices, predictions, *, legacy_profiles=False):
    gold = {(i, *span) for i in indices for span in spans(docs[i])}
    # Legacy gold calls résumé profile URLs "Email Address". Use its vocabulary
    # only when benchmarking against those original annotations.
    found = {(i, s, e, "Email Address" if legacy_profiles and kind == "Profile URL" else kind)
             for i, entities in zip(indices, predictions, strict=True) for s, e, kind in entities}
    by_type = {kind: metrics({x for x in gold if x[-1] == kind},
                             {x for x in found if x[-1] == kind})
               for kind in sorted({x[-1] for x in gold | found})}
    return {"full": metrics(gold, found), "by_type": by_type}
