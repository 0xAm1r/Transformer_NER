"""Reconcile DataTurks offsets without changing the source text or test split."""
import html
import json
import re
from collections import Counter
from pathlib import Path

from utils import load_data, split_data

ESCAPE = re.compile(r"&(?:amp|lt|gt|quot|apos|#\d+|#x[0-9a-fA-F]+);")
PROFILE = re.compile(r"indeed\.com/r/[\w.\s-]+/\s*[a-f0-9]{16}$", re.I)


def decoded_view(text):
    """Return decoded text and a map from decoded boundaries to raw boundaries."""
    pieces, boundaries = [], [0]
    last = 0
    for match in ESCAPE.finditer(text):
        value = html.unescape(match.group())
        if len(value) != 1:
            continue
        pieces.extend((text[last:match.start()], value))
        boundaries.extend(range(last + 1, match.start() + 1))
        boundaries.append(match.end())
        last = match.end()
    pieces.append(text[last:])
    boundaries.extend(range(last + 1, len(text) + 1))
    return "".join(pieces), boundaries


def reconcile(doc, index, counts, review):
    text = doc["content"]
    decoded, boundaries = decoded_view(text)
    result = set()
    for j, ann in enumerate(doc["annotation"] or []):
        labels = ann["label"]
        if isinstance(labels, str):
            labels = [labels]
        for point in ann["points"]:
            counts["points"] += 1
            s, e = point["start"], point["end"] + 1
            value = point["text"]
            if not (0 <= s < e <= len(text) and text[s:e] == value):
                if 0 <= s < e <= len(decoded) and decoded[s:e] == value:
                    s, e = boundaries[s], boundaries[e]
                    counts["html_offsets_fixed"] += 1
                else:
                    review.append(dict(document=index, annotation=j, reason="unmatched_text"))
                    counts["unmatched_text"] += 1
                    continue
            while s < e and text[s].isspace():
                s += 1
            while e > s and text[e-1].isspace():
                e -= 1
            if s == e or not labels:
                review.append(dict(document=index, annotation=j, reason="empty_span_or_label"))
                counts["empty_span_or_label"] += 1
                continue
            for kind in labels:
                if not kind or kind == "UNKNOWN":
                    counts["unknown_label"] += 1
                    review.append(dict(document=index, annotation=j, reason="unknown_label"))
                    continue
                start = s
                if kind == "Email Address":
                    match = PROFILE.search(text[max(0, s-1):e])
                    if match:
                        start = max(0, s-1) + match.start()
                        kind = "Profile URL"
                        counts["profile_urls"] += 1
                        if start != s:
                            counts["url_boundary_fixed"] += 1
                span = (start, e, kind)
                if span in result:
                    counts["duplicate_spans"] += 1
                result.add(span)
    return result


def flatten(entities, index, counts, review):
    """Select whole spans for flat BIO training, recording every conflict."""
    chosen = []
    # Prefer specific fields over broad Skills blocks, then longer mentions.
    for span in sorted(entities, key=lambda x: (x[2] == "Skills", x[0]-x[1], *x)):
        s, e, kind = span
        conflicts = [item for item in chosen if item[0] < e and item[1] > s]
        if conflicts:
            counts["overlap_exclusions"] += 1
            review.append(dict(document=index, reason="overlap", excluded=span, kept=conflicts))
        else:
            chosen.append(span)
    return sorted(chosen)


def clean_partition(docs, indices, reviewed=False):
    counts, review, groups = Counter(), [], {}
    for i in indices:
        text = docs[i]["content"]
        spans = reconcile(docs[i], i, counts, review)
        if text in groups:
            first, previous = groups[text]
            counts["duplicate_documents"] += 1
            review.append(dict(document=i, reason="duplicate_document", merged_into=first,
                               disagreement=sorted(previous ^ spans)))
            previous.update(spans)
        else:
            groups[text] = i, spans
    clean = {}
    for text, (i, entities) in groups.items():
        annotations = []
        for s, e, kind in flatten(entities, i, counts, review):
            if reviewed:
                corrected = reviewed_span(text, i, (s, e, kind), counts, review)
                if corrected is None:
                    continue
                s, e, kind = corrected
            point = dict(start=s, end=e-1, text=text[s:e])
            annotations.append(dict(label=[kind], points=[point]))
        counts["clean_spans"] += len(annotations)
        clean[i] = dict(content=text, annotation=annotations)
    counts["documents"] = len(indices)
    counts["unique_documents"] = len(clean)
    return clean, counts, review


def shingles(text):
    words = re.findall(r"\w+", text.casefold())
    return set(zip(*(words[i:] for i in range(5))))


def deduplicate(docs, indices, clean, counts, review):
    """Keep held-out text out of training without consulting held-out labels."""
    fingerprints = [shingles(doc["content"]) for doc in docs]
    held = set(range(len(docs))) - set(indices)
    kept = set()
    for i in sorted(clean, key=lambda n: (-len(clean[n]["annotation"]), n)):
        a = fingerprints[i]
        for j in sorted(held) + sorted(kept):
            b = fingerprints[j]
            if min(len(a), len(b)) < 30:
                continue
            common = len(a & b)
            similarity = common / (len(a) + len(b) - common)
            if similarity >= 0.70:
                review.append(dict(document=i, reason="near_duplicate", matches=j,
                                   held_out=j in held, jaccard=round(similarity, 4)))
                counts["near_duplicate_exclusions"] += 1
                counts["clean_spans"] -= len(clean[i]["annotation"])
                del clean[i]
                break
        else:
            kept.add(i)
    counts["unique_documents"] = len(clean)


# Reviewed training errors. Pin each edit to a row, raw start and context so
# another dataset or a reordering cannot silently receive these corrections.
def reviewed_span(text, index, span, counts, review):
    s, e, kind = span
    starts = {(4, 973): "SEARCH", (24, 1894): "Programming", (156, 5328): "Bachelor"}
    ends = {(40, 126): "years", (46, 1794): "Applications", (152, 35): "months"}
    key = index, s
    if key in starts and text.startswith(starts[key], s-1):
        s -= 1
    elif key in ends and text[:e+1].endswith(ends[key]):
        e += 1
    elif index == 80 and kind == "Skills" and text[s:e] == "C" and (
            (s == 4068 and text.startswith("Core Java", s)) or
            (s == 3813 and text.startswith("Cart button", s))):
        counts["false_skill_removed"] += 1
        review.append(dict(document=index, reason="false_skill", excluded=span))
        return None
    else:
        return span
    counts["partial_word_fixed"] += 1
    review.append(dict(document=index, reason="partial_word", original=span, corrected=(s, e, kind)))
    return s, e, kind


def clean_training(docs, indices):
    clean, counts, review = clean_partition(docs, indices, reviewed=True)
    deduplicate(docs, indices, clean, counts, review)
    return clean, counts, review


def training_view(docs, indices):
    clean, _, _ = clean_training(docs, indices)
    result = docs.copy()
    for i, doc in clean.items():
        result[i] = doc
    return result, list(clean)


def audit(output="runs/data"):
    from transformers import DistilBertTokenizerFast
    from utils import encode, spans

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
