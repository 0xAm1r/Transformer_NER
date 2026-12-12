import unittest

from transformers import DistilBertTokenizerFast

from src.dataset import clean_partition, clean_training, load_data, spans, split_data, training_view
from src.utils import align, decode, encode, label_map, score_predictions


def annotation(value, start, label):
    point = dict(text=value, start=start, end=start + len(value) - 1)
    return dict(points=[point], label=[label])


class DataTests(unittest.TestCase):
    def test_decoded_offsets_disambiguate_repeated_text(self):
        doc = dict(content="A &amp; B B", annotation=[
            annotation("A & B", 0, "Company"), annotation("B", 6, "Name")])
        clean, counts, _ = clean_partition([doc], [0])
        self.assertEqual(spans(clean[0]), {(0, 9, "Company"), (10, 11, "Name")})
        self.assertEqual(counts["html_offsets_fixed"], 2)

    def test_url_and_email_are_distinct(self):
        url = "indeed.com/r/person/0123456789abcdef"
        email = "a@example.org"
        doc = dict(content=url + " " + email, annotation=[
            annotation(url, 0, "Email Address"), annotation(email, len(url)+1, "Email Address")])
        clean, _, _ = clean_partition([doc], [0])
        self.assertEqual({k for _, _, k in spans(clean[0])}, {"Profile URL", "Email Address"})
        predictions = [sorted(spans(clean[0]))]
        self.assertEqual(score_predictions(clean, [0], predictions)["full"]["correct"], 2)
        self.assertEqual(score_predictions([doc], [0], predictions, legacy_profiles=True)
                         ["full"]["correct"], 2)

    def test_conflicts_are_logged_and_never_split(self):
        doc = dict(content="abc def ghi", annotation=[
            annotation("abc def ghi", 0, "Skills"), annotation("def", 4, "Company"),
            annotation("wrong", 0, "Name")])
        clean, _, review = clean_partition([doc], [0])
        self.assertEqual(spans(clean[0]), {(4, 7, "Company")})
        self.assertEqual({row["reason"] for row in review}, {"overlap", "unmatched_text"})

    def test_training_is_isolated_and_deduplicated(self):
        docs = load_data()
        train, dev, test = split_data(docs)
        updated, ids = training_view(docs, train)
        self.assertTrue(all(updated[i] is docs[i] for i in dev + test))
        self.assertEqual(len(ids), 154)
        self.assertFalse(set(ids) & {19, 86, 110, 138})
        self.assertEqual(docs, load_data())

    def test_entire_training_set_round_trips_through_bio(self):
        docs = load_data()
        clean, counts, _ = clean_training(docs, split_data(docs)[0])
        self.assertEqual(counts["html_offsets_fixed"], 168)
        self.assertEqual(counts["unmatched_text"], 0)
        tokenizer = DistilBertTokenizerFast.from_pretrained("distilbert-base-uncased")
        ids = label_map(spans(doc) for doc in clean.values())
        inverse = {n: tag for tag, n in ids.items()}
        for i, doc in clean.items():
            text = doc["content"]
            for ann in doc["annotation"]:
                point = ann["points"][0]
                self.assertEqual(text[point["start"]:point["end"]+1], point["text"])
            _, offsets = encode(tokenizer, text)
            gold = spans(doc)
            tags = align(offsets, gold, ids)
            self.assertEqual(set(decode(offsets, [inverse[n] for n in tags])), gold, i)
