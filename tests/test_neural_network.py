"""CPU unit tests: python -m unittest discover -s tests -v."""
import math
import unittest

import torch

from genesis.core.neural_network import GenesisConfig, GenesisNetwork, encode_text

EXPECTED_PARAMETERS = 5_178_240


class NeuralNetworkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(1234)
        torch.set_num_threads(1)
        cls.model = GenesisNetwork(GenesisConfig(context_bytes=8, width=16, heads=2, layers=1)).eval()

    def test_utf8_is_byte_level(self):
        self.assertEqual(encode_text('\u00e7'), [195, 167])
        self.assertEqual(encode_text('A\x00'), [65, 0])

    def test_default_parameter_count(self):
        self.assertEqual(GenesisNetwork().parameter_count(), EXPECTED_PARAMETERS)

    def test_bad_config(self):
        with self.assertRaises(ValueError):
            GenesisConfig(width=15, heads=2)

    @torch.inference_mode()
    def test_shape_and_finiteness(self):
        logits = self.model(torch.tensor([[65, 0], [195, 167]]))
        self.assertEqual(tuple(logits.shape), (2, 2, 256))
        self.assertTrue(bool(torch.isfinite(logits).all()))

    @torch.inference_mode()
    def test_suffix_cannot_change_prefix_logits(self):
        a, b = self.model(torch.tensor([[1, 2, 3, 4], [1, 2, 90, 99]])).unbind()
        torch.testing.assert_close(a[:2], b[:2], atol=1e-6, rtol=1e-5)
        self.assertFalse(torch.allclose(a[2:], b[2:]))

    def test_rejects_bad_inputs(self):
        for tensor in (torch.tensor([1]), torch.empty((1, 0), dtype=torch.long),
                       torch.zeros((1, 9), dtype=torch.long), torch.zeros((1, 1))):
            with self.subTest(shape=tensor.shape, dtype=tensor.dtype):
                with self.assertRaises(ValueError):
                    self.model(tensor)


class LearningBatchTests(unittest.TestCase):
    def test_training_multiple_examples_uses_a_valid_batch_loss(self):
        from genesis.learning.learning_engine import train_examples

        torch.manual_seed(1234)
        torch.set_num_threads(1)
        model = GenesisNetwork(
            GenesisConfig(context_bytes=8, width=16, heads=2, layers=1)
        ).train()
        metrics = train_examples(
            model,
            ["aZ17", "vZ18-long"],
            steps=3,
        )
        self.assertTrue(math.isfinite(metrics.loss_before))
        self.assertTrue(math.isfinite(metrics.loss_after))
        self.assertGreaterEqual(metrics.steps, 3)


if __name__ == '__main__':
    unittest.main()
