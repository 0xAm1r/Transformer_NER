import unittest

import numpy as np
from transformers import DistilBertTokenizerFast

from utils import (align, decode, encode, label_map, load_data, metrics, spans,
                   split_data, training_arrays, windows)


def document(text, start, value, label="Name"):
    point = dict(start=start, end=start + len(value) - 1, text=value)
    return dict(content=text, annotation=[dict(label=[label], points=[point])])


class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tokenizer = DistilBertTokenizerFast.from_pretrained("distilbert-base-uncased")

    def test_punctuation_and_subwords(self):
        text = "Hi,\nAlex (alex.smith@example.org), London."
        address = "alex.smith@example.org"
        entities = spans(document(text, text.index(address), address, "Email Address"))
        entities.add((text.index("London"), len(text) - 1, "Location"))
        _, offsets = encode(self.tokenizer, text)
        labels = label_map([entities])
        inverse = {i: name for name, i in labels.items()}
        tags = align(offsets, entities, labels)
        self.assertEqual(set(decode(offsets, [inverse[i] for i in tags])), entities)

    def test_repair_is_training_only(self):
        doc = document("x London.", 0, "London", "Location")
        self.assertEqual(spans(doc), {(0, 6, "Location")})
        self.assertEqual(spans(doc, repair=True), {(2, 8, "Location")})
        ambiguous = document("x London London", 0, "London")
        self.assertFalse(spans(ambiguous, repair=True))

    def test_sentencepiece_space_offsets(self):
        class Tokenizer:
            def __call__(self, text, **kwargs):
                return {"input_ids": [1, 2, 3], "offset_mapping": [(0, 3), (3, 5), (5, 9)]}

        _, offsets = encode(Tokenizer(), "Ada   Lee")
        self.assertEqual(offsets.tolist(), [[0, 3], [5, 5], [6, 9]])
        labels = {"B-Name": 1, "I-Name": 2}
        tags = align(offsets, {(0, 9, "Name")}, labels)
        self.assertEqual(tags.tolist(), [1, 0, 2])

    def test_windows_cover_each_token_once(self):
        for size in (0, 1, 254, 255, 460, 461, 1024):
            tokens = list(range(size))
            reconstructed = []
            for row, source, local in windows(self.tokenizer, tokens):
                self.assertEqual(row[local], tokens[source])
                reconstructed.extend(row[local])
            self.assertEqual(tokens, reconstructed)

    def test_loss_mask_and_long_document(self):
        text = "hello " * 600 + "Alex"
        doc = document(text, text.index("Alex"), "Alex")
        x, y, labels = training_arrays(self.tokenizer, [doc], [0])
        self.assertEqual((y != -100).sum(), 601)
        self.assertEqual((y == labels["B-Name"]).sum(), 1)
        self.assertTrue(np.all(y[x["attention_mask"] == 0] == -100))
        self.assertTrue(np.all(y[:, 0] == -100))

    def test_bio_boundaries_and_exact_scoring(self):
        offsets = [(0, 1), (2, 3), (4, 5), (6, 7)]
        tags = ["I-X", "I-X", "B-X", "O"]
        self.assertEqual(decode(offsets, tags), [(0, 3, "X"), (4, 5, "X")])
        self.assertEqual(metrics({(0, 3, "X")}, {(0, 2, "X")})["f1"], 0)
        self.assertEqual(metrics(set(), set())["f1"], 0)

    def test_line_separator_is_context_only(self):
        doc = document("John\nSmith", 0, "John\nSmith")
        x, y, labels = training_arrays(self.tokenizer, [doc], [0], layout=True)
        self.assertEqual(y[0, :5].tolist(),
                         [-100, labels["B-Name"], -100, labels["I-Name"], -100])
        self.assertEqual(x["input_ids"][0, 2], self.tokenizer.sep_token_id)
        self.assertEqual(x["attention_mask"][0, 2], 1)
        _, offsets = encode(self.tokenizer, doc["content"], layout=True)
        real = offsets[offsets[:, 0] != offsets[:, 1]]
        self.assertEqual(decode(real, ["B-Name", "I-Name"]), [(0, 10, "Name")])

    def test_constrained_path_matches_exhaustive_search(self):
        from itertools import product
        from boundaries import best_path

        scores = np.random.default_rng(42).normal(size=(4, 5))
        scores[0, 2] = 100  # impossible I-X at the start
        offsets = np.array([[0, 1], [2, 3], [4, 5], [6, 7]])
        path = best_path("a b c d", offsets, scores, {}, 0, 1)
        def value(tags):
            return sum(scores[i, tag] - (tag % 2) for i, tag in enumerate(tags))
        def legal(tags):
            return all(tag not in (2, 4) or (i and tags[i-1] in (tag-1, tag))
                       for i, tag in enumerate(tags))
        expected = max(filter(legal, product(range(5), repeat=4)), key=value)
        self.assertEqual(tuple(path), expected)

    def test_boundary_evidence_and_empty_input(self):
        from boundaries import best_path

        empty = best_path("", np.empty((0, 2), int), np.empty((0, 3)), {}, 0, 0)
        self.assertEqual(empty.size, 0)
        offsets = np.array([[0, 1], [2, 3]])
        scores = np.array([[1., 0, 0], [1., 0, 0]])
        # Reward a span starting at the first gap and ending after the last.
        weights = {"line_left_edge": [2, 0], "lower_edge": [0, 2]}
        self.assertEqual(best_path("a b", offsets, scores, weights, 1, 0.5).tolist(), [1, 2])

    def test_no_document_leakage(self):
        docs = load_data()
        parts = split_data(docs)
        self.assertEqual(parts, split_data(docs))
        self.assertEqual(sorted(sum(parts, [])), list(range(len(docs))))
        train, dev, test = [{docs[i]["content"].replace("\n", " ") for i in part}
                            for part in parts]
        self.assertFalse(train & dev or train & test or dev & test)


if __name__ == "__main__":
    unittest.main()
