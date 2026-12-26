"""Synthetic unit tests, requiring no competition records."""
from __future__ import annotations

import random
import unittest
import numpy as np
import torch

from specialist import adjust, normalize, objective, views, training_views, WIDTH
from specialist_train import auc


class SpecialistChecks(unittest.TestCase):
    def test_normalization_idempotent(self):
        for original in [' «Hello»  \t \n world–here\u00ad', '“Test”\u200b', '不同　格式，排版', 'عربيّ\u200d']:
            self.assertEqual(normalize(original), normalize(normalize(original)))
        self.assertEqual(normalize("«a» \n b—c"), '"a" b-c')

    def test_passage_only(self):
        for invalid in [None, "", " \t", ["a", "b"], {"id":"a", "text":"passage"}]:
            with self.assertRaises(ValueError):
                normalize(invalid)

    def test_views_use_contiguous_windows(self):
        ids = np.arange(10,800,dtype=np.int32)
        cuts = views(ids)
        self.assertEqual(len(cuts),3)
        self.assertLess(cuts[0][1],cuts[1][1])
        self.assertGreater(cuts[2][1],cuts[1][1])
        for x in cuts:
            self.assertEqual(len(x),WIDTH)
            self.assertTrue(np.all(np.diff(x[1:-1]) == 1))
        self.assertTrue(all(np.array_equal(x,[0,7,2]) for x in views([7])))

    def test_pair_has_identical_sampling_for_both_members(self):
        class Fake:
            def read(self, row):
                if row%3==1:
                    raise AssertionError("The generated class is excluded from this loss")
                return np.arange(10,1000)
        rows = training_views(Fake(),list(range(40)), random.Random(123))
        self.assertTrue(np.array_equal(rows[::2],rows[1::2]))

    def test_ordered_loss_and_gradient(self):
        z = torch.tensor([[2.,-1.],[-1.,2.],[1.,0.],[0.,1.]],requires_grad=True)
        loss = objective(z)
        self.assertLess(loss.item(),objective(-z).item())
        self.assertAlmostEqual(loss.item(),objective(z+3).item(),places=6)
        loss.backward()
        self.assertTrue(torch.isfinite(z.grad).all())
        with self.assertRaises(ValueError):
            objective(z[:3])

    def test_generated_gate_is_invariant(self):
        for score in (-1000.,0.,1000.):
            self.assertEqual(adjust([.1,4.,.2],score,[1.,1.,0.]),1)
        self.assertEqual(adjust([5,1,3],10,[1,1,0]),2)
        self.assertEqual(adjust([5,1,3],0,[1,1,0]),0)

    def test_proper_auc_ties(self):
        self.assertEqual(auc([0.,0.,1.,1.]),.5)
        self.assertEqual(auc([0.,1.,0.,1.]),1)
        self.assertEqual(auc([1.,0.,1.,0.]),0)

if __name__=="__main__":
    unittest.main()
