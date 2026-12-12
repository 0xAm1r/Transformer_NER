"""Small offline checkpoint exercising transfer with different label spaces."""
import tempfile
import unittest

import numpy as np

from train import TFAutoModelForTokenClassification, transfer_encoder
from transformers import DistilBertConfig


class TransferTests(unittest.TestCase):
    def test_only_encoder_is_reused(self):
        config = DistilBertConfig(vocab_size=128, n_layers=1, n_heads=2,
                                  dim=16, hidden_dim=32, num_labels=3)
        source = TFAutoModelForTokenClassification.from_config(config)
        source(source.dummy_inputs, training=False)
        source.classifier.kernel.assign(np.ones_like(source.classifier.kernel))
        labels = {"O": 0, "B-Name": 1, "I-Name": 2, "B-Degree": 3, "I-Degree": 4}
        with tempfile.TemporaryDirectory() as path:
            source.save_pretrained(path, safe_serialization=False)
            result = transfer_encoder(path, labels)
        self.assertEqual(result.config.label2id, labels)
        self.assertEqual(result.classifier.kernel.shape[-1], len(labels))
        for a, b in zip(source.distilbert.weights, result.distilbert.weights, strict=True):
            np.testing.assert_array_equal(a.numpy(), b.numpy())
