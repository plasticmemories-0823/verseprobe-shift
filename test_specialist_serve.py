"""Interface and rejection checks with synthetic scores only."""
from __future__ import annotations

import json
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from reader.reliability import Fusion
from reader.windows import REVISION, digest
from specialist import TERMS
from specialist_data import save
from specialist_eval import code
from specialist_fit import CONDITIONS
from specialist_predict import serialize
from specialist_serve import ConfirmedSpecialist, validate_specialist
from study.passage_cache import INPUT


class ServingTests(unittest.TestCase):
    @staticmethod
    def detector(pair, third):
        shell=object.__new__(ConfirmedSpecialist)
        shell.fusion=Fusion((0.7,0.3),(0.,0.,0.))
        shell.members=[SimpleNamespace(scores=lambda text:np.asarray(pair)) for _ in range(2)]
        shell.coef=[1.,1.,0.]
        shell.binary=SimpleNamespace(margin=third)
        return shell

    def test_same_passage_and_no_group_context(self):
        observed=[]
        def margin(text):
            observed.append(text)
            return 4.
        net=self.detector([1.,0.,0.],margin)
        self.assertEqual(net.predict("One passage"),2)
        self.assertEqual(observed,["One passage"])
        for bad in [None,"",["second"],{"id":2,"text":"x"}]:
            with self.assertRaises(TypeError):
                net.predict(bad)
        self.assertEqual(len(observed),1)

    def test_generated_abstains_before_touching_the_reader(self):
        def forbidden(text):
            self.fail("Binary route should not run on a generated decision")
        net=self.detector([0.,2.,-3.],forbidden)
        self.assertEqual(net.predict("A passage"),1)

    def test_state_does_not_accumulate_across_calls(self):
        net=self.detector([1.,0.,0.],lambda text: 2. if text=="z" else 0.)
        self.assertEqual([net.predict(s) for s in ["a","z","a","z","a"]],[0,2,0,2,0])

    def test_synthetic_serializer_keeps_identifiers_outside_the_predictor(self):
        with tempfile.TemporaryDirectory() as directory:
            base=Path(directory)
            inputs=[{"text":"synthetic paragraph","id":"toy-2"},{"text":"another paragraph","id":3}]
            src,dst=base/"generated.json",base/"decisions.json"
            src.write_text(json.dumps(inputs),encoding="utf8")
            observed=[]
            def classify(text):
                observed.append(text)
                return 0 if text.startswith("synthetic") else 2
            count,_=serialize(src,dst,classify,None)
            self.assertEqual(count,2)
            self.assertEqual(observed,[r["text"] for r in inputs])
            self.assertEqual(json.loads(dst.read_bytes()),[{"id":"toy-2","label":0},{"id":3,"label":2}])

    def test_rejects_additional_inputs_before_scoring(self):
        with tempfile.TemporaryDirectory() as directory:
            base=Path(directory)
            src,dst=base/"generated.json",base/"decisions.json"
            src.write_text('[{"text":"a","id":"toy","language":"x"}]',encoding="utf8")
            with self.assertRaises(ValueError):
                serialize(src,dst,lambda _:self.fail("no prediction allowed"),None)


class ArtifactTests(unittest.TestCase):
    """Stand-ins exercise the artifact checks without using any trained model."""
    def setUp(self):
        temp=tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.work=Path(temp.name)
        self.pair=Fusion((.75,.25),(.25,-.25,0.))
        self.proof=["a"*64,"b"*64]
        self.fit=self.work/"fusion.json"
        self.fit.write_bytes(b"synthetic fit")
        folder=self.work/"fit"
        folder.mkdir()
        params=folder/"reader.safetensors"
        params.write_bytes(b"synthetic parameters only")
        cfg={
            "smoke":False,"fit_groups":15564,"check_groups":830,"revision":REVISION,
            "training":TERMS,"source":code(),
        }
        checkpoint=folder/"checkpoint.json"
        save(checkpoint,{"epoch":3,"weights":digest(params),"config":cfg})
        self.stamp={
            "checkpoint":digest(checkpoint),"weights":digest(params),
            "frozen_fusion":digest(self.fit),"code":code(),
        }
        self.stage("dev")
        self.stage("blind")

    def stage(self, name, *, gain=.01, weight=.7):
        folder=self.work/("comparison-"+name)
        folder.mkdir(exist_ok=True)
        fixed={"pair":asdict(self.pair),"candidate":[.6,weight,-.1]}
        lock=folder/"lock.json"
        save(lock,{"stamp":self.stamp,"fixed":fixed})
        groups=830 if name=="dev" else 2806
        example={
            "baseline":{"macro_f1":.95},
            "candidate":{"macro_f1":.95+gain},
            "vs_frozen_pair":{"difference":gain,"fixed_fit_interval_95":[gain-.002,gain+.002]},
            "vs_binary_control":{"difference":gain},
        }
        save(folder/"report.json",{
            "stamp":self.stamp,"stage":name,"paired_checkpoints":self.proof,
            "source":INPUT[name],"official_training_only":True,
            "groups":groups,"rows":3*groups,"frozen":digest(lock),"fixed":fixed,
            "conditions":{key:example for key in CONDITIONS},"gate":{"passed":True},
        })

    def validate(self):
        return validate_specialist(self.work,self.fit,self.pair,self.proof)

    def test_accepts_only_matching_mock_artifacts(self):
        coef,proof=self.validate()
        self.assertEqual(coef,[.6,.7,-.1])
        self.assertEqual(proof["weights"],self.stamp["weights"])
        self.assertEqual(proof["confirmation"],digest(self.work/"comparison-blind/report.json"))

    def test_recomputes_gate_instead_of_trusting_a_true_flag(self):
        self.stage("blind",gain=.0002)
        with self.assertRaises(ValueError):
            self.validate()

    def test_rejects_post_hoc_adjustment_even_with_consistent_local_lock(self):
        self.stage("blind",weight=.55)
        with self.assertRaises(ValueError):
            self.validate()

    def test_rejects_substituted_parameters(self):
        (self.work/"fit/reader.safetensors").write_bytes(b"a different mock model")
        with self.assertRaises(ValueError):
            self.validate()

    def test_rejects_a_different_reference_fit(self):
        self.fit.write_bytes(b"alternate synthetic fusion")
        with self.assertRaises(ValueError):
            self.validate()


if __name__=="__main__":
    unittest.main()
