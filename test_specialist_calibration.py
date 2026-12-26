"""Tests for the training-only protocol and a skipped admission path."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from reader.calibration import assignment
from reader.reliability import crossfit
from specialist_eval import evaluate
from specialist_fit import (
    CONDITIONS, cross_calibrate, decisions, estimate, fit_conditional, gate, summarize,
)


class CalibrationChecks(unittest.TestCase):
    def setUp(self):
        self.groups=np.repeat(np.asarray([f"example-{i}" for i in range(50)]),3)
        self.labels=np.tile(np.arange(3),50)
        rng=np.random.default_rng(41)
        self.x=rng.normal(size=(len(self.labels),2,3))+np.eye(3)[self.labels,None]*1.25
        self.z=rng.normal(size=len(self.labels))+(self.labels-1)*1.35
        self.impressions={k:(self.x.copy(),self.z.copy()) for k in CONDITIONS}

    def test_original_pair_decisions_change_only_on_allowed_labels(self):
        pred, fits = cross_calibrate(self.impressions,self.labels,self.groups)
        original=crossfit(self.x[:,0],self.x[:,1],self.labels,self.groups).argmax(1)
        self.assertEqual(len(fits),5)
        for p in pred.values():
            np.testing.assert_array_equal(p[:,0],original)
            np.testing.assert_array_equal(p[:,2]==1,original==1)
            np.testing.assert_array_equal(p[:,1]==1,original==1)
        for f in fits:
            self.assertEqual(f["control"][1],0.)
            self.assertTrue(0. <= f["candidate"][1] <= 4.)

    def test_label_changes_in_scored_fold_do_not_change_its_adjustment(self):
        a, ka=cross_calibrate(self.impressions,self.labels,self.groups)
        selected=np.asarray([assignment(str(g))==3 for g in self.groups])
        changed=self.labels.copy()
        changed[selected]=(self.labels[selected]+1)%3
        b,kb=cross_calibrate(self.impressions,changed,self.groups)
        self.assertEqual(ka[3],kb[3])
        for k in a:
            np.testing.assert_array_equal(a[k][selected],b[k][selected])

    def test_perturbed_views_cannot_affect_fit(self):
        a,ka=cross_calibrate(self.impressions,self.labels,self.groups)
        self.impressions["middle_only"]=(self.x*-2,self.z+43)
        b,kb=cross_calibrate(self.impressions,self.labels,self.groups)
        self.assertEqual(ka,kb)
        np.testing.assert_array_equal(a["as_deployed"],b["as_deployed"])
        self.assertFalse(np.array_equal(a["middle_only"],b["middle_only"]))

    def test_generated_rows_excluded_from_specialist_calibration(self):
        x=self.x[:,0]
        original=fit_conditional(x,self.z,self.labels)
        changed=self.z.copy()
        changed[self.labels==1]=10**5
        self.assertEqual(original,fit_conditional(x,changed,self.labels))

    def test_independent_scores_invariant_to_permutation(self):
        fit=estimate(self.x,self.z,self.labels)
        p=decisions(self.x,self.z,fit)
        order=np.random.default_rng(138).permutation(len(self.x))
        q=decisions(self.x[order],self.z[order],fit)
        np.testing.assert_array_equal(p[order],q)

    def test_rejected_development_cannot_open_history(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            stamp={"checkpoint":"abc","code":{},"weights":"dummy","frozen_fusion":"abc"}
            report={"gate":{"passed":False},"stage":"dev","stamp":stamp}
            with patch("specialist_eval.prepare") as prepare, \
                 patch("specialist_eval.checked_reader",return_value={"weights":"dummy"}), \
                 patch("specialist_eval.code",return_value={}), \
                 patch("specialist_eval.digest",return_value="abc"), \
                 patch("specialist_eval.read",return_value=report):
                with self.assertRaisesRegex(ValueError,"admission"):
                    evaluate(root,root,root,root,root,root,device="cpu",history=True)
                prepare.assert_not_called()
                self.assertFalse((root/"comparison-blind").exists())

    def test_a_small_or_inconsistent_gain_fails_admission(self):
        conditions={k:{
            "vs_frozen_pair":{"difference":0.002,"fixed_fit_interval_95":[0.001,0.003]},
            "vs_binary_control":{"difference":0.0001},
            "baseline":{"macro_f1":0.944},"candidate":{"macro_f1":0.946},
        } for k in CONDITIONS}
        self.assertTrue(gate(conditions)["passed"])
        self.assertTrue(gate(conditions,historical=True)["passed"])
        conditions["as_deployed"]["vs_binary_control"]["difference"]=0.
        self.assertFalse(gate(conditions)["passed"])
        conditions["as_deployed"]["vs_frozen_pair"]["fixed_fit_interval_95"][0]=0.
        self.assertFalse(gate(conditions,historical=True)["passed"])

    def test_full_components_in_length_slices(self):
        pred, _=cross_calibrate(self.impressions,self.labels,self.groups)
        lengths=np.asarray([400,512,960,1600,360]*10)
        summary=summarize(self.labels,self.groups,lengths,pred)
        for result in summary.values():
            by_len=result["by_source_length"]
            self.assertEqual([v["vs_frozen_pair"]["groups"] for v in by_len.values()],[20,10,20])
            self.assertEqual(sum(v["vs_binary_control"]["rows"] for v in by_len.values()),len(self.labels))


if __name__=="__main__":
    unittest.main()
