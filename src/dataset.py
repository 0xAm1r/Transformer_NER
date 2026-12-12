"""Reconcile DataTurks offsets without changing the source text or test split."""
import html
import json
import random
import re
from collections import Counter
from pathlib import Path

from .corrections import reviewed_span

ESCAPE = re.compile(r"&(?:amp|lt|gt|quot|apos|#\d+|#x[0-9a-fA-F]+);")
PROFILE = re.compile(r"indeed\.com/r/[\w.\s-]+/\s*[a-f0-9]{16}$", re.I)


def load_data(path="ner.json"):
    with Path(path).open(encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]


def split_data(docs, seed=42):
    """Split by text before windowing. Preserve the baseline's 20% test set."""
    texts = [d["content"].replace("\n", " ") for d in docs]
    groups = list(dict.fromkeys(texts))
    random.Random(seed).shuffle(groups)
    n = round(len(groups) * 0.2)
    m = n + round(len(groups) * 0.08)
    test, dev = set(groups[:n]), set(groups[n:m])
    parts = ([], [], [])
    for i, text in enumerate(texts):
        parts[2 if text in test else 1 if text in dev else 0].append(i)
    return parts


def trim_offset(text, start, end):
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end-1].isspace():
        end -= 1
    return start, end


def annotation_points(doc):
    """Yield DataTurks points with an exclusive end and a list of labels."""
    for index, ann in enumerate(doc["annotation"] or []):
        labels = ann["label"]
        if isinstance(labels, str):
            labels = [labels]
        for point in ann["points"]:
            yield index, labels, point["start"], point["end"] + 1, point.get("text")


def spans(doc, repair=False):
    """Read gold offsets as supplied. Legacy training accepts unique nearby matches."""
    text = doc["content"]
    result = set()
    for _, labels, start, end, value in annotation_points(doc):
        if not 0 <= start < end <= len(text):
            raise ValueError(f"Invalid annotation range {start}:{end}")
        if repair and value and text[start:end] != value:
            lo, hi = max(0, start - 128), min(len(text), end + 128)
            pos = text.find(value, lo, hi)
            if pos < 0 or text.find(value, pos + 1, hi) >= 0:
                continue
            start, end = pos, pos + len(value)
        start, end = trim_offset(text, start, end)
        if start < end:
            result.update((start, end, label) for label in labels)
    return result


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
    for j, labels, s, e, value in annotation_points(doc):
        counts["points"] += 1
        if not (0 <= s < e <= len(text) and text[s:e] == value):
            if 0 <= s < e <= len(decoded) and decoded[s:e] == value:
                s, e = boundaries[s], boundaries[e]
                counts["html_offsets_fixed"] += 1
            else:
                review.append(dict(document=index, annotation=j, reason="unmatched_text"))
                counts["unmatched_text"] += 1
                continue
        s, e = trim_offset(text, s, e)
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
        s, e, _ = span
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
        entities = reconcile(docs[i], i, counts, review)
        if text in groups:
            first, previous = groups[text]
            counts["duplicate_documents"] += 1
            review.append(dict(document=i, reason="duplicate_document", merged_into=first,
                               disagreement=sorted(previous ^ entities)))
            previous.update(entities)
        else:
            groups[text] = i, entities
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
