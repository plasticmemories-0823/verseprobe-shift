"""Small synthetic inputs. Nothing here opens the competition evaluation splits."""

from __future__ import annotations

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

try:
    import torch
    from torch import nn
except ModuleNotFoundError:
    torch = nn = None

from reader.windows import padded, view


class WindowTests(unittest.TestCase):
    def test_views(self):
        x = np.arange(4, 1205)
        z = view(x, 188, "thirds", 0.5)
        self.assertEqual(len(z), 188)
        self.assertEqual((z[0], z[-1], z[1], z[-2]), (0, 2, x[0], x[-1]))
        self.assertEqual(int(np.sum(z == 2)), 3)
        self.assertTrue(np.all(np.diff(z[z >= 4]) > 0))
        self.assertEqual(len(view(x, 256, "ends")), 256)
        self.assertEqual(view(x, 128, "start")[1], 4)
        self.assertEqual(view(x, 128, "finish")[-2], 1204)

    def test_short(self):
        a = view(np.array([4]), 112, "center")
        np.testing.assert_array_equal(a, [0, 4, 2])
        z = padded([a, view(np.arange(3, 125), 64, "thirds")])
        self.assertEqual(z.shape, (2, 64))
        self.assertTrue(np.all(z[0, 3:] == 1))
        for bad in [0, 10, 513]:
            with self.assertRaises(ValueError):
                view(a, bad, "span")
        with self.assertRaises(ValueError):
            view(a, 100, "magic")


@unittest.skipUnless(torch is not None, "optional CPU or CUDA reader environment")
class EncoderTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(4)

    @staticmethod
    def fake():
        from reader.encoder import Author

        class Trunk(nn.Module):
            def __init__(self):
                super().__init__()
                self.config = SimpleNamespace(hidden_size=8)
                self.embeddings = nn.Embedding(35, 8)
                self.encoder = nn.Module()
                self.encoder.layer = nn.ModuleList([nn.Linear(8, 8), nn.Linear(8, 8)])

            def forward(self, *, input_ids, attention_mask, return_dict):
                x = self.embeddings(input_ids)
                for layer in self.encoder.layer:
                    x = layer(x)
                return SimpleNamespace(last_hidden_state=x)

        return Author(Trunk(), 1)

    def test_relative_is_training_only(self):
        from reader.encoder import objective

        a = torch.eye(3) * 4
        good = objective(a)
        poor = objective(torch.flip(a, [0]))
        self.assertLess(float(good), float(poor))
        offset = torch.tensor([[2.0], [-1.1], [5.0]])
        torch.testing.assert_close(objective(a + offset), good)
        for n in [0, 2, 4]:
            with self.assertRaises(ValueError):
                objective(torch.ones(n, 3))

    def test_frozen_and_save(self):
        from reader.encoder import objective

        net = self.fake()
        x = torch.tensor([[0, 4, 2, 1], [0, 5, 6, 2], [0, 5, 7, 2]])
        objective(net(x)).backward()
        self.assertIsNone(net.backbone.embeddings.weight.grad)
        self.assertIsNone(net.backbone.encoder.layer[0].weight.grad)
        self.assertIsNotNone(net.backbone.encoder.layer[1].weight.grad)
        net.eval()
        with torch.no_grad(), TemporaryDirectory() as f:
            path = Path(f) / "weights.safetensors"
            a = net(x)
            net.snapshot(path)
            for p in net.trainable().values():
                p.zero_()
            net.restore(path)
            torch.testing.assert_close(a, net(x))
            torch.testing.assert_close(a[0], net(x[:1])[0])

    def test_score_contract(self):
        from reader.classify import Reader, combine, score_views

        x = np.arange(4, 1204)
        self.assertEqual(score_views(x, 256).shape, (3, 256))
        np.testing.assert_allclose(combine(np.full((3, 3), 2.5)), [2.5] * 3)
        for invalid in [np.eye(2), np.zeros((4, 3)), np.full((3, 3), np.nan)]:
            with self.assertRaises(ValueError):
                combine(invalid)
        r = Reader.__new__(Reader)
        r.net = self.fake().eval()
        r.device = torch.device("cpu")
        r.width = 128
        r.tokenize = lambda s: np.fromiter(
            (ord(ch) % 31 + 4 for ch in s), dtype=np.int32
        )
        a = r.scores("independent input")
        self.assertIs(type(r.predict("unrelated title")), int)
        np.testing.assert_array_equal(a, r.scores("independent input"))
        with self.assertRaises(TypeError):
            r.predict(["one", "two"])
        with self.assertRaises(TypeError):
            r.predict({"id": 1, "text": "one"})
